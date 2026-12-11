"""Integration tests for multi-species isolation, shadow trial, and changeover arbitration."""

from __future__ import annotations

import threading
import unittest
from dataclasses import replace

from extruder_gelat_accum.changeover_arbiter import ChangeoverArbiter
from extruder_gelat_accum.extrude_ver_ledger import (
    ExtrudeRuleVersion,
    ExtrudeVersionLedger,
    LedgerConflictError,
    build_default_rule_version,
)
from extruder_gelat_accum.gelat_parity_probe import (
    GelatParityProbe,
    generate_synthetic_extruder_lot,
)
from extruder_gelat_accum.pipeline import ExtruderGelatPipeline


def _mixed_lot(count: int = 32, seed: int = 9908, wm: int = 1_735_000_000_000):
    raw = generate_synthetic_extruder_lot(
        count=count, watermark_ts_ms=wm, seed=seed, include_noise=False
    )
    return [
        replace(row, species="AQUA" if idx % 2 == 0 else "LIVESTOCK")
        for idx, row in enumerate(raw)
    ]


class TestSpeciesChangeoverIntegration(unittest.TestCase):
    def test_mixed_species_lot_summary_exposes_per_species_alignments(self) -> None:
        wm = 1_735_000_000_000
        pipeline = ExtruderGelatPipeline(":memory:")
        try:
            summary = pipeline.process_lot("LOT-MIX-SP", _mixed_lot(wm=wm), wm)
            species_ids = {a.species_id for a in summary.species_alignments}
            self.assertEqual(species_ids, {"AQUA", "LIVESTOCK"})
            total = sum(a.active_count for a in summary.species_alignments)
            self.assertEqual(total, summary.active_count)
            # Per-species digests must differ: aqua and livestock don't collapse.
            digests = {a.digest for a in summary.species_alignments}
            self.assertEqual(len(digests), 2)
        finally:
            pipeline.close()

    def test_untagged_lot_still_matches_legacy_single_species_path(self) -> None:
        wm = 1_735_000_000_000
        pipeline = ExtruderGelatPipeline(":memory:")
        try:
            raw = generate_synthetic_extruder_lot(
                count=24, watermark_ts_ms=wm, seed=9908, include_noise=True
            )
            summary = pipeline.process_lot("LOT-UNTAGGED", raw, wm)
            self.assertEqual(len(summary.species_alignments), 1)
            self.assertEqual(summary.species_alignments[0].species_id, "UNSPECIFIED")
        finally:
            pipeline.close()

    def test_shadow_trial_does_not_move_production_step_count(self) -> None:
        wm = 1_735_000_000_000
        pipeline = ExtruderGelatPipeline(":memory:")
        try:
            pipeline.process_lot("LOT-PROD", _mixed_lot(wm=wm), wm)
            before = pipeline.accumulator.snapshot()
            trial = ExtrudeRuleVersion(
                "cond-trial-b", 2, 86.0, 27.0, 3.8, 2.2, 3.0, 0.9, 5.5, 0.90,
                notes="Trial",
            )
            result = pipeline.evaluate_shadow_recipe(
                trial, "LOT-TRIAL", _mixed_lot(wm=wm), wm
            )
            after = pipeline.accumulator.snapshot()
            self.assertEqual(before.step_count, after.step_count)
            self.assertEqual(before.cumulative_params, after.cumulative_params)
            self.assertTrue(result["evaluation"]["production_untouched"])
            self.assertEqual(
                pipeline.ledger.get_shadow_version_id(),
                result["evaluation"]["shadow_version_id"],
            )
        finally:
            pipeline.close()

    def test_changeover_ruling_persists_evidence_and_is_idempotently_queryable(self) -> None:
        pipeline = ExtruderGelatPipeline(":memory:")
        try:
            first = pipeline.arbitrate_changeover("CO-1")
            second = pipeline.arbitrate_changeover("CO-2")
            self.assertEqual(first["record"]["strategy"], "long_window")
            self.assertEqual(second["record"]["strategy"], "long_window")
            decisions = pipeline.ledger.list_changeover_decisions(limit=5)
            self.assertEqual(len(decisions), 2)
            for decision in decisions:
                self.assertIn("scores", decision.evidence)
                self.assertIn("disqualifications", decision.evidence)
        finally:
            pipeline.close()

    def test_concurrent_changeover_reproduces_single_winner_under_optimistic_lock(self) -> None:
        """Concurrent recipe changeover writers: exactly one wins; the rest conflict reproducibly."""
        ledger = ExtrudeVersionLedger(":memory:")
        try:
            base = ledger.get_active_version()
            outcomes: list[str] = []
            lock = threading.Lock()

            def attempt_upgrade(name: str) -> None:
                try:
                    ledger.register_and_activate_version(
                        build_default_rule_version(name, 2),
                        expected_version_seq=base.version_seq,
                    )
                    result = "ok"
                except LedgerConflictError:
                    result = "conflict"
                with lock:
                    outcomes.append(result)

            threads = [
                threading.Thread(target=attempt_upgrade, args=(f"cond-c-{idx}",))
                for idx in range(4)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=5)

            # Exactly one upgrade wins; every other stale writer gets a 409-equivalent.
            self.assertEqual(outcomes.count("ok"), 1)
            self.assertEqual(outcomes.count("conflict"), 3)
            self.assertEqual(len(ledger.list_versions()), 2)
        finally:
            ledger.close()

    def test_stale_rollback_after_upgrade_conflicts_reproducibly(self) -> None:
        """A rollback pinned to a pre-upgrade seq must conflict after a changeover upgrade."""
        ledger = ExtrudeVersionLedger(":memory:")
        try:
            v1 = ledger.get_active_version()
            ledger.register_and_activate_version(
                build_default_rule_version("cond-v2", 2), expected_version_seq=v1.version_seq
            )
            # Rollback pinned to the pre-upgrade seq 1 must be rejected reproducibly.
            for _ in range(3):
                with self.assertRaises(LedgerConflictError):
                    ledger.rollback_to_version("cond-v1", expected_version_seq=v1.version_seq)
            self.assertEqual(ledger.get_active_version().version_id, "cond-v2")
        finally:
            ledger.close()

    def test_changeover_digest_matches_between_arbiter_and_probe(self) -> None:
        direct = ChangeoverArbiter().arbitrate_default()
        probe_report = GelatParityProbe().run_fault_replay(seed=9908)
        self.assertEqual(direct.chosen_strategy, probe_report.changeover_strategy)
        self.assertTrue(probe_report.changeover_consistent)


if __name__ == "__main__":
    unittest.main()
