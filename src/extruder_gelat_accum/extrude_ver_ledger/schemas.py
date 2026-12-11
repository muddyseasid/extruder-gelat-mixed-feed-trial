"""Data contracts and domain exceptions for the SQLite WAL extruder rule ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


class LedgerConflictError(RuntimeError):
    """Raised when optimistic locking detects a stale rule version sequence."""


class LedgerNotFoundError(KeyError):
    """Raised when a requested rule version or lot commit key does not exist."""


@dataclass(frozen=True)
class ExtrudeRuleVersion:
    """Versioned conditioning and gradient accumulation parameters."""

    version_id: str
    version_seq: int
    gelat_baseline: float
    moisture_baseline: float
    gelat_scale: float
    moisture_scale: float
    outlier_z_limit: float
    softmax_temp: float
    torque_clip_norm: float
    decay_factor: float
    is_active: bool = True
    created_ts_ms: int = 0
    notes: str = ""

    def validate(self) -> None:
        if not self.version_id.strip():
            raise ValueError("version_id must not be empty")
        if self.version_seq < 1:
            raise ValueError("version_seq must be >= 1")
        if min(self.gelat_scale, self.moisture_scale, self.outlier_z_limit,
               self.softmax_temp, self.torque_clip_norm) <= 0.0:
            raise ValueError("scales, limits, temperature, and clip norm must be > 0")
        if not (0.0 < self.decay_factor <= 1.0):
            raise ValueError("decay_factor must lie in (0, 1]")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LotCommitRecord:
    """Persistent idempotent commit payload for a single extruder lot."""

    lot_key: str
    version_id: str
    watermark_ts_ms: int
    active_count: int
    masked_count: int
    quarantined_count: int
    future_rejected_count: int
    weight_hi: float
    weight_lo: float
    grad_pairs: tuple[tuple[float, float], ...]
    digest: str
    status: str = "COMMITTED"
    committed_ts_ms: int = 0

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["grad_pairs"] = [[hi, lo] for hi, lo in self.grad_pairs]
        return data


@dataclass(frozen=True)
class LotCommitReceipt:
    """Result returned after committing or replaying an idempotent lot."""

    record: LotCommitRecord
    already_committed: bool


@dataclass(frozen=True)
class RetractionReceipt:
    """Result returned after retracting a previously committed late lot."""

    record: LotCommitRecord
    retracted_now: bool


@dataclass(frozen=True)
class TorqueSnapshotRecord:
    """Audit checkpoint of accumulated torque gradients for a rule version."""

    snapshot_id: int
    version_id: str
    step_count: int
    weight_hi: float
    weight_lo: float
    accum_grad: tuple[float, ...]
    applied_delta: tuple[float, ...]
    watermark_ts_ms: int
    digest: str
    created_ts_ms: int

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["accum_grad"] = list(self.accum_grad)
        data["applied_delta"] = list(self.applied_delta)
        return data


@dataclass(frozen=True)
class ChangeoverDecisionRecord:
    """Persisted arbitration outcome for a species/recipe changeover."""

    decision_id: int
    lot_key: str
    version_id: str
    strategy: str
    window_ms: int
    waste_segments: int
    changeover_ms: float
    mix_risk: float
    rationale: str
    evidence: dict[str, object]
    digest: str
    created_ts_ms: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class LedgerAuditSnapshot:
    """Consolidated ledger summary exposed via audit APIs and CLI diagnostics."""

    active_version: ExtrudeRuleVersion
    total_versions: int
    committed_lots: int
    retracted_lots: int
    latest_snapshot: TorqueSnapshotRecord | None = None
    recent_lots: tuple[LotCommitRecord, ...] = field(default_factory=tuple)
    shadow_version_id: str | None = None
    recent_changeovers: tuple[ChangeoverDecisionRecord, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "active_version": self.active_version.to_dict(),
            "total_versions": self.total_versions,
            "committed_lots": self.committed_lots,
            "retracted_lots": self.retracted_lots,
            "latest_snapshot": self.latest_snapshot.to_dict() if self.latest_snapshot else None,
            "recent_lots": [lot.to_dict() for lot in self.recent_lots],
            "shadow_version_id": self.shadow_version_id,
            "recent_changeovers": [c.to_dict() for c in self.recent_changeovers],
        }
