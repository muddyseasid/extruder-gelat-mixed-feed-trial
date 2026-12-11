"""Contracts for feed extruder barrel intake and causal watermark filtering."""

from __future__ import annotations

from dataclasses import dataclass, field


ACTIVE_OP_MODE = "ACTIVE"
INACTIVE_OP_MODES = frozenset({"IDLE", "PURGE", "PAD", "CALIBRATE", "MAINTENANCE"})
UNSPECIFIED_SPECIES = "UNSPECIFIED"
"""Species tag used when a sample does not declare an aqua/livestock feed type."""


@dataclass(frozen=True)
class IntakePolicy:
    """Watermark and sentinel-masking policy for barrel lot ingestion."""

    watermark_ts_ms: int
    max_lateness_ms: int = 300_000
    sentinel_floor: float = -900.0
    allow_negative_torque: bool = False

    def validate(self) -> None:
        if self.watermark_ts_ms < 0:
            raise ValueError("watermark_ts_ms must be non-negative")
        if self.max_lateness_ms < 0:
            raise ValueError("max_lateness_ms must be non-negative")


@dataclass(frozen=True)
class RawBarrelSample:
    """Unfiltered sensor reading from an extruder barrel segment and die hole."""

    sample_id: str
    lot_id: str
    barrel_zone: str
    die_zone: str
    hole_id: int
    event_ts_ms: int
    ingest_ts_ms: int
    gelatinization_pct: float
    steam_moisture_pct: float
    die_pressure_mpa: float
    screw_torque_nm: float
    screw_rpm: float
    op_mode: str = ACTIVE_OP_MODE
    is_valid: bool = True
    species: str = UNSPECIFIED_SPECIES

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "lot_id": self.lot_id,
            "barrel_zone": self.barrel_zone,
            "die_zone": self.die_zone,
            "hole_id": self.hole_id,
            "event_ts_ms": self.event_ts_ms,
            "ingest_ts_ms": self.ingest_ts_ms,
            "gelatinization_pct": self.gelatinization_pct,
            "steam_moisture_pct": self.steam_moisture_pct,
            "die_pressure_mpa": self.die_pressure_mpa,
            "screw_torque_nm": self.screw_torque_nm,
            "screw_rpm": self.screw_rpm,
            "op_mode": self.op_mode,
            "is_valid": self.is_valid,
            "species": self.species,
        }


@dataclass(frozen=True)
class CanonicalBarrelSample:
    """Validated, unmasked barrel sample assigned a deterministic canonical key."""

    canonical_key: str
    sample_id: str
    lot_id: str
    barrel_zone: str
    die_zone: str
    hole_id: int
    event_ts_ms: int
    gelatinization_pct: float
    steam_moisture_pct: float
    die_pressure_mpa: float
    screw_torque_nm: float
    screw_rpm: float
    is_late: bool = False
    species: str = UNSPECIFIED_SPECIES


@dataclass(frozen=True)
class IntakeBatchResult:
    """Structured output of causal watermark gating and mask isolation."""

    lot_id: str
    watermark_ts_ms: int
    active_samples: tuple[CanonicalBarrelSample, ...]
    masked_sample_ids: tuple[str, ...] = field(default_factory=tuple)
    future_rejected_ids: tuple[str, ...] = field(default_factory=tuple)
    late_flagged_ids: tuple[str, ...] = field(default_factory=tuple)
    duplicate_dropped_ids: tuple[str, ...] = field(default_factory=tuple)

    @property
    def active_count(self) -> int:
        return len(self.active_samples)

    @property
    def masked_count(self) -> int:
        return len(self.masked_sample_ids)

    @property
    def future_rejected_count(self) -> int:
        return len(self.future_rejected_ids)

    @property
    def late_flagged_count(self) -> int:
        return len(self.late_flagged_ids)

    def to_summary(self) -> dict[str, int | str]:
        return {
            "lot_id": self.lot_id,
            "watermark_ts_ms": self.watermark_ts_ms,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "future_rejected_count": self.future_rejected_count,
            "late_flagged_count": self.late_flagged_count,
            "duplicate_dropped_count": len(self.duplicate_dropped_ids),
        }
