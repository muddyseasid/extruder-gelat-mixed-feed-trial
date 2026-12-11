"""SQLite WAL conditioning version ledger with optimistic locking and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from typing import Iterator

from extruder_gelat_accum.extrude_ver_ledger.schemas import (
    ChangeoverDecisionRecord,
    ExtrudeRuleVersion,
    LedgerAuditSnapshot,
    LedgerConflictError,
    LedgerNotFoundError,
    LotCommitReceipt,
    LotCommitRecord,
    RetractionReceipt,
    TorqueSnapshotRecord,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS extrude_versions (
    version_id TEXT PRIMARY KEY, version_seq INTEGER UNIQUE NOT NULL,
    gelat_baseline REAL NOT NULL, moisture_baseline REAL NOT NULL,
    gelat_scale REAL NOT NULL, moisture_scale REAL NOT NULL,
    outlier_z_limit REAL NOT NULL, softmax_temp REAL NOT NULL,
    torque_clip_norm REAL NOT NULL, decay_factor REAL NOT NULL,
    is_active INTEGER NOT NULL, created_ts_ms INTEGER NOT NULL, notes TEXT NOT NULL,
    shadow_version_id TEXT
);
CREATE TABLE IF NOT EXISTS lot_commits (
    lot_key TEXT PRIMARY KEY, version_id TEXT NOT NULL, watermark_ts_ms INTEGER NOT NULL,
    active_count INTEGER NOT NULL, masked_count INTEGER NOT NULL,
    quarantined_count INTEGER NOT NULL, future_rejected_count INTEGER NOT NULL,
    weight_hi REAL NOT NULL, weight_lo REAL NOT NULL, grad_json TEXT NOT NULL,
    digest TEXT NOT NULL, status TEXT NOT NULL, committed_ts_ms INTEGER NOT NULL,
    FOREIGN KEY (version_id) REFERENCES extrude_versions(version_id)
);
CREATE TABLE IF NOT EXISTS torque_snapshots (
    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT, version_id TEXT NOT NULL,
    step_count INTEGER NOT NULL, weight_hi REAL NOT NULL, weight_lo REAL NOT NULL,
    accum_grad_json TEXT NOT NULL, applied_delta_json TEXT NOT NULL,
    watermark_ts_ms INTEGER NOT NULL, digest TEXT NOT NULL, created_ts_ms INTEGER NOT NULL,
    FOREIGN KEY (version_id) REFERENCES extrude_versions(version_id)
);
CREATE TABLE IF NOT EXISTS changeover_decisions (
    decision_id INTEGER PRIMARY KEY AUTOINCREMENT, lot_key TEXT NOT NULL,
    version_id TEXT NOT NULL, strategy TEXT NOT NULL,
    window_ms INTEGER NOT NULL, waste_segments INTEGER NOT NULL,
    changeover_ms REAL NOT NULL, mix_risk REAL NOT NULL,
    rationale TEXT NOT NULL, evidence_json TEXT NOT NULL, digest TEXT NOT NULL,
    created_ts_ms INTEGER NOT NULL
);
"""


def build_default_rule_version(
    version_id: str = "cond-v1",
    version_seq: int = 1,
    notes: str = "Initial aquafeed conditioning baseline",
) -> ExtrudeRuleVersion:
    """Build a calibrated default extruder conditioning rule version."""
    return ExtrudeRuleVersion(
        version_id=version_id, version_seq=version_seq, gelat_baseline=84.5,
        moisture_baseline=26.2, gelat_scale=4.0, moisture_scale=2.5,
        outlier_z_limit=3.2, softmax_temp=1.0, torque_clip_norm=6.0,
        decay_factor=0.92, is_active=True, created_ts_ms=int(time.time() * 1000),
        notes=notes,
    )


class ExtrudeVersionLedger:
    """Thread-safe SQLite WAL ledger for rule versions, lot commits, and snapshots."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("PRAGMA busy_timeout = 5000;")
            if db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL;")
                self._conn.execute("PRAGMA synchronous = NORMAL;")
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_legacy_schema(self._conn)
        with self._write_tx() as cur:
            cnt = int(cur.execute("SELECT COUNT(*) FROM extrude_versions").fetchone()[0])
            if cnt == 0:
                self._insert_version_row(cur, build_default_rule_version())

    @staticmethod
    def _migrate_legacy_schema(conn: sqlite3.Connection) -> None:
        """Add columns introduced after the initial schema to pre-existing databases."""
        columns = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(extrude_versions)").fetchall()
        }
        if "shadow_version_id" not in columns:
            conn.execute("ALTER TABLE extrude_versions ADD COLUMN shadow_version_id TEXT")

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    @staticmethod
    def _insert_version_row(
        cur: sqlite3.Cursor,
        rule: ExtrudeRuleVersion,
        shadow_version_id: str | None = None,
    ) -> None:
        rule.validate()
        cur.execute(
            "INSERT INTO extrude_versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                rule.version_id, rule.version_seq, rule.gelat_baseline, rule.moisture_baseline,
                rule.gelat_scale, rule.moisture_scale, rule.outlier_z_limit, rule.softmax_temp,
                rule.torque_clip_norm, rule.decay_factor, 1 if rule.is_active else 0,
                rule.created_ts_ms or int(time.time() * 1000), rule.notes, shadow_version_id,
            ),
        )

    @staticmethod
    def _row_to_version(row: sqlite3.Row) -> ExtrudeRuleVersion:
        return ExtrudeRuleVersion(
            version_id=str(row["version_id"]), version_seq=int(row["version_seq"]),
            gelat_baseline=float(row["gelat_baseline"]), moisture_baseline=float(row["moisture_baseline"]),
            gelat_scale=float(row["gelat_scale"]), moisture_scale=float(row["moisture_scale"]),
            outlier_z_limit=float(row["outlier_z_limit"]), softmax_temp=float(row["softmax_temp"]),
            torque_clip_norm=float(row["torque_clip_norm"]), decay_factor=float(row["decay_factor"]),
            is_active=bool(row["is_active"]), created_ts_ms=int(row["created_ts_ms"]),
            notes=str(row["notes"]),
        )

    @staticmethod
    def _row_to_lot(row: sqlite3.Row) -> LotCommitRecord:
        pairs = tuple((float(p[0]), float(p[1])) for p in json.loads(str(row["grad_json"])))
        return LotCommitRecord(
            lot_key=str(row["lot_key"]), version_id=str(row["version_id"]),
            watermark_ts_ms=int(row["watermark_ts_ms"]), active_count=int(row["active_count"]),
            masked_count=int(row["masked_count"]), quarantined_count=int(row["quarantined_count"]),
            future_rejected_count=int(row["future_rejected_count"]),
            weight_hi=float(row["weight_hi"]), weight_lo=float(row["weight_lo"]),
            grad_pairs=pairs, digest=str(row["digest"]), status=str(row["status"]),
            committed_ts_ms=int(row["committed_ts_ms"]),
        )

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row) -> TorqueSnapshotRecord:
        return TorqueSnapshotRecord(
            snapshot_id=int(row["snapshot_id"]), version_id=str(row["version_id"]),
            step_count=int(row["step_count"]), weight_hi=float(row["weight_hi"]),
            weight_lo=float(row["weight_lo"]),
            accum_grad=tuple(float(v) for v in json.loads(str(row["accum_grad_json"]))),
            applied_delta=tuple(float(v) for v in json.loads(str(row["applied_delta_json"]))),
            watermark_ts_ms=int(row["watermark_ts_ms"]), digest=str(row["digest"]),
            created_ts_ms=int(row["created_ts_ms"]),
        )

    def _require_active_seq(self, cur: sqlite3.Cursor, expected_seq: int) -> sqlite3.Row:
        active_row = cur.execute(
            "SELECT * FROM extrude_versions WHERE is_active = 1 LIMIT 1"
        ).fetchone()
        if active_row is None:
            raise LedgerNotFoundError("No active version available")
        if int(active_row["version_seq"]) != expected_seq:
            raise LedgerConflictError(
                f"Optimistic lock conflict: expected seq={expected_seq}, "
                f"actual seq={int(active_row['version_seq'])}"
            )
        return active_row

    def get_active_version(self) -> ExtrudeRuleVersion:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM extrude_versions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if row is None:
                raise LedgerNotFoundError("No active conditioning rule version found")
            return self._row_to_version(row)

    def list_versions(self) -> list[ExtrudeRuleVersion]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM extrude_versions ORDER BY version_seq ASC"
            ).fetchall()
            return [self._row_to_version(row) for row in rows]

    def register_and_activate_version(
        self,
        rule: ExtrudeRuleVersion,
        expected_version_seq: int,
    ) -> ExtrudeRuleVersion:
        """Atomically register and activate a new rule version under optimistic lock."""
        rule.validate()
        with self._write_tx() as cur:
            self._require_active_seq(cur, expected_version_seq)
            next_seq = int(
                cur.execute("SELECT COALESCE(MAX(version_seq), 0) FROM extrude_versions").fetchone()[0]
            ) + 1
            created = replace(
                rule, version_seq=next_seq, is_active=True,
                created_ts_ms=rule.created_ts_ms or int(time.time() * 1000),
            )
            cur.execute("UPDATE extrude_versions SET is_active = 0 WHERE is_active = 1")
            self._insert_version_row(cur, created)
            return created

    def rollback_to_version(
        self,
        target_version_id: str,
        expected_version_seq: int,
    ) -> ExtrudeRuleVersion:
        """Roll back active rule pointer to a prior version with optimistic lock."""
        with self._write_tx() as cur:
            self._require_active_seq(cur, expected_version_seq)
            target = cur.execute(
                "SELECT * FROM extrude_versions WHERE version_id = ?", (target_version_id,)
            ).fetchone()
            if target is None:
                raise LedgerNotFoundError(f"Unknown version_id: {target_version_id}")
            cur.execute("UPDATE extrude_versions SET is_active = 0 WHERE is_active = 1")
            cur.execute("UPDATE extrude_versions SET is_active = 1 WHERE version_id = ?", (target_version_id,))
            refreshed = cur.execute(
                "SELECT * FROM extrude_versions WHERE version_id = ?", (target_version_id,)
            ).fetchone()
            return self._row_to_version(refreshed)

    def commit_lot(
        self,
        record: LotCommitRecord,
        expected_version_seq: int,
    ) -> LotCommitReceipt:
        """Persist a lot commit idempotently while enforcing active version sequence."""
        with self._write_tx() as cur:
            existing = cur.execute(
                "SELECT * FROM lot_commits WHERE lot_key = ?", (record.lot_key,)
            ).fetchone()
            if existing is not None:
                return LotCommitReceipt(record=self._row_to_lot(existing), already_committed=True)
            active_row = self._require_active_seq(cur, expected_version_seq)
            if str(active_row["version_id"]) != record.version_id:
                raise LedgerConflictError(
                    f"Lot bound to {record.version_id} but active is {active_row['version_id']}"
                )
            ts_ms = record.committed_ts_ms or int(time.time() * 1000)
            grad_json = json.dumps([[hi, lo] for hi, lo in record.grad_pairs])
            cur.execute(
                "INSERT INTO lot_commits VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    record.lot_key, record.version_id, record.watermark_ts_ms,
                    record.active_count, record.masked_count, record.quarantined_count,
                    record.future_rejected_count, record.weight_hi, record.weight_lo,
                    grad_json, record.digest, "COMMITTED", ts_ms,
                ),
            )
            row = cur.execute("SELECT * FROM lot_commits WHERE lot_key = ?", (record.lot_key,)).fetchone()
            return LotCommitReceipt(record=self._row_to_lot(row), already_committed=False)

    def retract_lot(self, lot_key: str) -> RetractionReceipt:
        """Mark a committed lot as RETRACTED so downstream accumulators subtract it."""
        with self._write_tx() as cur:
            row = cur.execute("SELECT * FROM lot_commits WHERE lot_key = ?", (lot_key,)).fetchone()
            if row is None:
                raise LedgerNotFoundError(f"Unknown lot_key: {lot_key}")
            if str(row["status"]) == "RETRACTED":
                return RetractionReceipt(record=self._row_to_lot(row), retracted_now=False)
            cur.execute("UPDATE lot_commits SET status = 'RETRACTED' WHERE lot_key = ?", (lot_key,))
            updated = cur.execute("SELECT * FROM lot_commits WHERE lot_key = ?", (lot_key,)).fetchone()
            return RetractionReceipt(record=self._row_to_lot(updated), retracted_now=True)

    def record_snapshot(
        self,
        version_id: str,
        step_count: int,
        weight_hi: float,
        weight_lo: float,
        accum_grad: tuple[float, ...],
        applied_delta: tuple[float, ...],
        watermark_ts_ms: int,
        digest: str,
    ) -> TorqueSnapshotRecord:
        """Append a checkpoint snapshot for the given conditioning rule version."""
        with self._write_tx() as cur:
            cur.execute(
                "INSERT INTO torque_snapshots (version_id, step_count, weight_hi, weight_lo, "
                "accum_grad_json, applied_delta_json, watermark_ts_ms, digest, created_ts_ms) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    version_id, step_count, weight_hi, weight_lo,
                    json.dumps(list(accum_grad)), json.dumps(list(applied_delta)),
                    watermark_ts_ms, digest, int(time.time() * 1000),
                ),
            )
            row = cur.execute(
                "SELECT * FROM torque_snapshots WHERE snapshot_id = ?", (cur.lastrowid,)
            ).fetchone()
            return self._row_to_snapshot(row)

    def get_audit_snapshot(self, recent_limit: int = 10) -> LedgerAuditSnapshot:
        """Read active version, lot counts, latest snapshot, shadow, and changeovers."""
        with self._lock:
            active = self.get_active_version()
            total_versions = int(self._conn.execute("SELECT COUNT(*) FROM extrude_versions").fetchone()[0])
            committed = int(
                self._conn.execute("SELECT COUNT(*) FROM lot_commits WHERE status = 'COMMITTED'").fetchone()[0]
            )
            retracted = int(
                self._conn.execute("SELECT COUNT(*) FROM lot_commits WHERE status = 'RETRACTED'").fetchone()[0]
            )
            snap_row = self._conn.execute(
                "SELECT * FROM torque_snapshots WHERE version_id = ? ORDER BY snapshot_id DESC LIMIT 1",
                (active.version_id,),
            ).fetchone()
            lot_rows = self._conn.execute(
                "SELECT * FROM lot_commits ORDER BY committed_ts_ms DESC, lot_key DESC LIMIT ?",
                (max(1, recent_limit),),
            ).fetchall()
            changeover_rows = self._conn.execute(
                "SELECT * FROM changeover_decisions ORDER BY decision_id DESC LIMIT ?",
                (max(1, recent_limit),),
            ).fetchall()
            shadow_row = self._conn.execute(
                "SELECT shadow_version_id FROM extrude_versions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            return LedgerAuditSnapshot(
                active_version=active,
                total_versions=total_versions,
                committed_lots=committed,
                retracted_lots=retracted,
                latest_snapshot=self._row_to_snapshot(snap_row) if snap_row else None,
                recent_lots=tuple(self._row_to_lot(r) for r in lot_rows),
                shadow_version_id=(
                    str(shadow_row["shadow_version_id"])
                    if shadow_row and shadow_row["shadow_version_id"] is not None
                    else None
                ),
                recent_changeovers=tuple(self._row_to_changeover(r) for r in changeover_rows),
            )

    def set_shadow_version(
        self,
        shadow_version_id: str | None,
        expected_version_seq: int | None = None,
    ) -> str | None:
        """Attach or clear a shadow (trial) rule version on the active production version."""
        with self._write_tx() as cur:
            if expected_version_seq is not None:
                self._require_active_seq(cur, expected_version_seq)
            active = cur.execute(
                "SELECT version_id FROM extrude_versions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if active is None:
                raise LedgerNotFoundError("No active version available")
            cur.execute(
                "UPDATE extrude_versions SET shadow_version_id = ? WHERE is_active = 1",
                (shadow_version_id,),
            )
            return shadow_version_id

    def get_shadow_version_id(self) -> str | None:
        """Return the currently attached shadow version id, if any."""
        with self._lock:
            row = self._conn.execute(
                "SELECT shadow_version_id FROM extrude_versions WHERE is_active = 1 LIMIT 1"
            ).fetchone()
            if row is None or row["shadow_version_id"] is None:
                return None
            return str(row["shadow_version_id"])

    @staticmethod
    def _row_to_changeover(row: sqlite3.Row) -> ChangeoverDecisionRecord:
        return ChangeoverDecisionRecord(
            decision_id=int(row["decision_id"]),
            lot_key=str(row["lot_key"]),
            version_id=str(row["version_id"]),
            strategy=str(row["strategy"]),
            window_ms=int(row["window_ms"]),
            waste_segments=int(row["waste_segments"]),
            changeover_ms=float(row["changeover_ms"]),
            mix_risk=float(row["mix_risk"]),
            rationale=str(row["rationale"]),
            evidence=json.loads(str(row["evidence_json"])) or {},
            digest=str(row["digest"]),
            created_ts_ms=int(row["created_ts_ms"]),
        )

    def record_changeover_decision(
        self,
        lot_key: str,
        version_id: str,
        strategy: str,
        window_ms: int,
        waste_segments: int,
        changeover_ms: float,
        mix_risk: float,
        rationale: str,
        evidence: dict[str, object],
        digest: str,
    ) -> ChangeoverDecisionRecord:
        """Persist a changeover arbitration decision and the evidence behind it."""
        with self._write_tx() as cur:
            cur.execute(
                "INSERT INTO changeover_decisions (lot_key, version_id, strategy, window_ms, "
                "waste_segments, changeover_ms, mix_risk, rationale, evidence_json, digest, "
                "created_ts_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    lot_key, version_id, strategy, window_ms, waste_segments, changeover_ms,
                    mix_risk, rationale, json.dumps(evidence, sort_keys=True), digest,
                    int(time.time() * 1000),
                ),
            )
            row = cur.execute(
                "SELECT * FROM changeover_decisions WHERE decision_id = ?", (cur.lastrowid,)
            ).fetchone()
            return self._row_to_changeover(row)

    def list_changeover_decisions(self, limit: int = 10) -> tuple[ChangeoverDecisionRecord, ...]:
        """List the most recent changeover arbitration decisions."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM changeover_decisions ORDER BY decision_id DESC LIMIT ?",
                (max(1, limit),),
            ).fetchall()
            return tuple(self._row_to_changeover(r) for r in rows)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
