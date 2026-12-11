"""Unit tests for gelat_parity_probe six-mode alignment, fault replay, and benchmarks."""

from __future__ import annotations

import unittest

from extruder_gelat_accum.extrude_ver_ledger import ExtrudeRuleVersion
from extruder_gelat_accum.gelat_parity_probe import (
    GelatParityProbe,
    generate_synthetic_extruder_lot,
)


class TestGelatParityProbe(unittest.TestCase):
    def test_six_mode_parity_passes_within_strict_tolerance(self) -> None:
        wm = 1_735_000_000_000
        samples = generate_synthetic_extruder_lot(count=36, watermark_ts_ms=wm, seed=9908)
        probe = GelatParityProbe(tolerance=1e-12)
        report = probe.run_six_mode_parity(samples, watermark_ts_ms=wm, seed=9908)
        self.assertTrue(report.all_passed)
        self.assertEqual(len(report.modes), 6)
        self.assertLessEqual(report.max_overall_delta, 1e-12)

    def test_high_baseline_offset_preserves_six_mode_parity(self) -> None:
        wm = 1_735_000_000_000
        offset = 1e8
        rule = ExtrudeRuleVersion(
            version_id="cond-high-offset",
            version_seq=1,
            gelat_baseline=offset + 84.5,
            moisture_baseline=26.2,
            gelat_scale=4.0,
            moisture_scale=2.5,
            outlier_z_limit=3.2,
            softmax_temp=1.0,
            torque_clip_norm=6.0,
            decay_factor=0.92,
        )
        samples = generate_synthetic_extruder_lot(
            count=24,
            watermark_ts_ms=wm,
            seed=101,
            baseline_offset=offset,
        )
        probe = GelatParityProbe(rule=rule, tolerance=1e-10)
        report = probe.run_six_mode_parity(samples, watermark_ts_ms=wm, seed=101)
        self.assertTrue(report.all_passed)
        self.assertLessEqual(report.max_overall_delta, 1e-10)

    def test_fault_replay_passes_lock_rollback_and_retraction_checks(self) -> None:
        probe = GelatParityProbe(tolerance=1e-12)
        report = probe.run_fault_replay(seed=9908)
        self.assertTrue(report.parity_passed)
        self.assertTrue(report.conflict_caught)
        self.assertTrue(report.rollback_isolated)
        self.assertTrue(report.retraction_passed)
        self.assertTrue(report.all_passed)

    def test_streaming_benchmark_reports_bounded_linear_memory(self) -> None:
        probe = GelatParityProbe()
        bench = probe.run_streaming_benchmark(items=120, batches=8, seed=9908)
        self.assertEqual(bench.items, 120)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_batch_ms, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        self.assertLess(bench.memory_growth_ratio, 6.0)

    def test_synthetic_generator_is_deterministic_for_fixed_seed(self) -> None:
        a = generate_synthetic_extruder_lot(count=15, seed=77)
        b = generate_synthetic_extruder_lot(count=15, seed=77)
        self.assertEqual(a, b)

    def test_all_masked_lot_produces_zero_delta_across_all_modes(self) -> None:
        wm = 1_735_000_000_000
        raw = generate_synthetic_extruder_lot(count=6, watermark_ts_ms=wm, include_noise=False)
        masked_only = [
            type(r)(**{**r.__dict__, "op_mode": "PURGE"})
            for r in raw
        ]
        probe = GelatParityProbe()
        report = probe.run_six_mode_parity(masked_only, watermark_ts_ms=wm)
        self.assertTrue(report.all_passed)
        self.assertEqual(report.reference_delta, (0.0, 0.0, 0.0, 0.0))

    def test_report_serialization_contains_expected_diagnostic_keys(self) -> None:
        probe = GelatParityProbe()
        payload = probe.run_fault_replay(seed=13).to_dict()
        for key in (
            "parity_passed",
            "conflict_caught",
            "rollback_isolated",
            "retraction_passed",
            "all_passed",
            "species_isolation_passed",
            "shadow_isolated",
            "changeover_consistent",
        ):
            self.assertIn(key, payload)

    def test_species_isolation_parity_matches_whole_batch(self) -> None:
        from dataclasses import replace

        wm = 1_735_000_000_000
        raw = generate_synthetic_extruder_lot(count=40, watermark_ts_ms=wm, include_noise=False)
        mixed = [
            replace(row, species="AQUA" if idx % 2 == 0 else "LIVESTOCK")
            for idx, row in enumerate(raw)
        ]
        report = GelatParityProbe().run_species_isolation_parity(mixed, watermark_ts_ms=wm)
        self.assertTrue(report["all_passed"])
        self.assertLessEqual(report["max_species_delta"], 1e-12)
        self.assertEqual(len(report["species"]), 2)

    def test_fault_replay_reports_new_acceptance_items(self) -> None:
        report = GelatParityProbe().run_fault_replay(seed=9908)
        self.assertTrue(report.species_isolation_passed)
        self.assertTrue(report.shadow_isolated)
        self.assertTrue(report.changeover_consistent)
        self.assertEqual(report.changeover_strategy, "long_window")
        self.assertLessEqual(report.max_species_delta, 1e-12)


if __name__ == "__main__":
    unittest.main()
