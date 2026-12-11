"""Unit tests for extrude_ver_ledger SQLite WAL persistence, locking, and rollback."""

from __future__ import annotations

import os
import tempfile
import unittest

from extruder_gelat_accum.extrude_ver_ledger import (
    ExtrudeRuleVersion,
    ExtrudeVersionLedger,
    LedgerConflictError,
    LedgerNotFoundError,
    LotCommitRecord,
    build_default_rule_version,
)


def _lot(lot_key: str, version_id: str = "cond-v1") -> LotCommitRecord:
    return LotCommitRecord(
        lot_key=lot_key,
        version_id=version_id,
        watermark_ts_ms=1_735_000_000_000,
        active_count=12,
        masked_count=2,
        quarantined_count=1,
        future_rejected_count=1,
        weight_hi=9.6,
        weight_lo=1e-14,
        grad_pairs=((0.12, 0.0), (-0.08, 0.0), (0.05, 0.0), (0.03, 0.0)),
        digest="a1b2c3d4e5f60708",
    )


class TestExtrudeVerLedger(unittest.TestCase):
    def test_default_seed_version_created_and_active(self) -> None:
        ledger = ExtrudeVersionLedger(":memory:")
        try:
            active = ledger.get_active_version()
            self.assertEqual(active.version_id, "cond-v1")
            self.assertEqual(active.version_seq, 1)
            self.assertTrue(active.is_active)
        finally:
            ledger.close()

    def test_optimistic_lock_rejects_stale_version_upgrade_and_rollback(self) -> None:
        ledger = ExtrudeVersionLedger(":memory:")
        try:
            v1 = ledger.get_active_version()
            v2_spec = build_default_rule_version("cond-v2", 2, notes="Steam bump")
            v2 = ledger.register_and_activate_version(v2_spec, expected_version_seq=v1.version_seq)
            self.assertEqual(v2.version_seq, 2)

            v3_spec = build_default_rule_version("cond-v3", 3, notes="Stale writer")
            with self.assertRaises(LedgerConflictError):
                ledger.register_and_activate_version(v3_spec, expected_version_seq=1)
            with self.assertRaises(LedgerConflictError):
                ledger.rollback_to_version("cond-v1", expected_version_seq=1)
        finally:
            ledger.close()

    def test_rollback_restores_prior_rule_and_missing_version_raises(self) -> None:
        ledger = ExtrudeVersionLedger(":memory:")
        try:
            v1 = ledger.get_active_version()
            v2 = ledger.register_and_activate_version(
                build_default_rule_version("cond-v2", 2),
                expected_version_seq=v1.version_seq,
            )
            restored = ledger.rollback_to_version("cond-v1", expected_version_seq=v2.version_seq)
            self.assertEqual(restored.version_id, "cond-v1")
            self.assertTrue(restored.is_active)

            with self.assertRaises(LedgerNotFoundError):
                ledger.rollback_to_version("cond-v999", expected_version_seq=restored.version_seq)
        finally:
            ledger.close()

    def test_idempotent_lot_commit_deduplicates_duplicate_keys(self) -> None:
        ledger = ExtrudeVersionLedger(":memory:")
        try:
            v1 = ledger.get_active_version()
            first = ledger.commit_lot(_lot("LOT-IDEMP-1"), expected_version_seq=v1.version_seq)
            second = ledger.commit_lot(_lot("LOT-IDEMP-1"), expected_version_seq=v1.version_seq)
            self.assertFalse(first.already_committed)
            self.assertTrue(second.already_committed)
            self.assertEqual(first.record.digest, second.record.digest)
            audit = ledger.get_audit_snapshot()
            self.assertEqual(audit.committed_lots, 1)
        finally:
            ledger.close()

    def test_late_lot_retraction_is_atomic_and_idempotent(self) -> None:
        ledger = ExtrudeVersionLedger(":memory:")
        try:
            v1 = ledger.get_active_version()
            ledger.commit_lot(_lot("LOT-RET-1"), expected_version_seq=v1.version_seq)
            r1 = ledger.retract_lot("LOT-RET-1")
            r2 = ledger.retract_lot("LOT-RET-1")
            self.assertTrue(r1.retracted_now)
            self.assertEqual(r1.record.status, "RETRACTED")
            self.assertFalse(r2.retracted_now)
            audit = ledger.get_audit_snapshot()
            self.assertEqual(audit.committed_lots, 0)
            self.assertEqual(audit.retracted_lots, 1)
        finally:
            ledger.close()

    def test_file_backed_wal_mode_and_snapshot_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "extruder_wal.db")
            ledger = ExtrudeVersionLedger(db_path)
            try:
                v1 = ledger.get_active_version()
                ledger.commit_lot(_lot("LOT-WAL-1"), expected_version_seq=v1.version_seq)
                snap = ledger.record_snapshot(
                    version_id=v1.version_id,
                    step_count=1,
                    weight_hi=9.6,
                    weight_lo=0.0,
                    accum_grad=(0.1, -0.1, 0.2, 0.05),
                    applied_delta=(-0.008, 0.008, -0.016, -0.004),
                    watermark_ts_ms=1_735_000_000_000,
                    digest="snap0001",
                )
                self.assertGreater(snap.snapshot_id, 0)
            finally:
                ledger.close()

            reopened = ExtrudeVersionLedger(db_path)
            try:
                audit = reopened.get_audit_snapshot()
                self.assertEqual(audit.committed_lots, 1)
                self.assertIsNotNone(audit.latest_snapshot)
                assert audit.latest_snapshot is not None
                self.assertEqual(audit.latest_snapshot.digest, "snap0001")
            finally:
                reopened.close()

    def test_rule_validation_rejects_non_positive_scales_or_bad_decay(self) -> None:
        bad = ExtrudeRuleVersion(
            version_id="bad-v",
            version_seq=2,
            gelat_baseline=84.5,
            moisture_baseline=26.2,
            gelat_scale=0.0,
            moisture_scale=2.5,
            outlier_z_limit=3.0,
            softmax_temp=1.0,
            torque_clip_norm=5.0,
            decay_factor=0.9,
        )
        with self.assertRaises(ValueError):
            bad.validate()


class TestLedgerShadowAndChangeover(unittest.TestCase):
    def test_shadow_version_attach_and_clear(self) -> None:
        ledger = ExtrudeVersionLedger(":memory:")
        try:
            self.assertIsNone(ledger.get_shadow_version_id())
            ledger.set_shadow_version("cond-trial")
            self.assertEqual(ledger.get_shadow_version_id(), "cond-trial")
            audit = ledger.get_audit_snapshot()
            self.assertEqual(audit.shadow_version_id, "cond-trial")
            ledger.set_shadow_version(None)
            self.assertIsNone(ledger.get_shadow_version_id())
        finally:
            ledger.close()

    def test_changeover_decision_is_persisted_with_evidence_and_digest(self) -> None:
        ledger = ExtrudeVersionLedger(":memory:")
        try:
            v1 = ledger.get_active_version()
            rec = ledger.record_changeover_decision(
                lot_key="CO-1",
                version_id=v1.version_id,
                strategy="long_window",
                window_ms=180_000,
                waste_segments=0,
                changeover_ms=420_000.0,
                mix_risk=0.01,
                rationale="selected long_window",
                evidence={"scores": {"long_window": 0.305}, "disqualifications": {}},
                digest="abc123",
            )
            self.assertEqual(rec.digest, "abc123")
            self.assertEqual(rec.strategy, "long_window")
            stored = ledger.list_changeover_decisions(limit=5)
            self.assertEqual(len(stored), 1)
            self.assertEqual(stored[0].evidence["scores"]["long_window"], 0.305)
            audit = ledger.get_audit_snapshot()
            self.assertEqual(len(audit.recent_changeovers), 1)
        finally:
            ledger.close()

    def test_legacy_schema_is_migrated_in_place(self) -> None:
        import sqlite3

        legacy_sql = """
        CREATE TABLE extrude_versions (
            version_id TEXT PRIMARY KEY, version_seq INTEGER UNIQUE NOT NULL,
            gelat_baseline REAL NOT NULL, moisture_baseline REAL NOT NULL,
            gelat_scale REAL NOT NULL, moisture_scale REAL NOT NULL,
            outlier_z_limit REAL NOT NULL, softmax_temp REAL NOT NULL,
            torque_clip_norm REAL NOT NULL, decay_factor REAL NOT NULL,
            is_active INTEGER NOT NULL, created_ts_ms INTEGER NOT NULL, notes TEXT NOT NULL
        );
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "legacy.db")
            conn = sqlite3.connect(db_path)
            conn.executescript(legacy_sql)
            conn.execute(
                "INSERT INTO extrude_versions VALUES "
                "('cond-v1',1,84.5,26.2,4.0,2.5,3.2,1.0,6.0,0.92,1,1,'legacy')"
            )
            conn.commit()
            conn.close()

            ledger = ExtrudeVersionLedger(db_path)
            try:
                self.assertEqual(ledger.get_active_version().version_id, "cond-v1")
                self.assertIsNone(ledger.get_shadow_version_id())
                ledger.set_shadow_version("trial-legacy")
                self.assertEqual(ledger.get_shadow_version_id(), "trial-legacy")
                ledger.record_changeover_decision(
                    "k", "cond-v1", "long_window", 1, 0, 1.0, 0.0, "r", {}, "d"
                )
                self.assertEqual(len(ledger.get_audit_snapshot().recent_changeovers), 1)
            finally:
                ledger.close()

            reopened = ExtrudeVersionLedger(db_path)
            try:
                self.assertEqual(reopened.get_active_version().version_id, "cond-v1")
            finally:
                reopened.close()


if __name__ == "__main__":
    unittest.main()
