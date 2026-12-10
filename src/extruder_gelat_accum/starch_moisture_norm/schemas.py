"""Data contracts for shifted-center starch gelatinization and moisture scaling."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ZoneMomentState:
    """Associative shifted-center second-moment state immune to large-offset cancellation."""

    zone_id: str
    count: int
    anchor: float
    sum_dx_hi: float
    sum_dx_lo: float
    sum_dx2_hi: float
    sum_dx2_lo: float

    @property
    def is_empty(self) -> bool:
        return self.count == 0

    @property
    def mean(self) -> float:
        if self.count == 0:
            return 0.0
        return self.anchor + (self.sum_dx_hi + self.sum_dx_lo) / float(self.count)

    @property
    def variance(self) -> float:
        if self.count <= 1:
            return 0.0
        n = float(self.count)
        sum_dx = self.sum_dx_hi + self.sum_dx_lo
        sum_dx2 = self.sum_dx2_hi + self.sum_dx2_lo
        centered = sum_dx2 - (sum_dx * sum_dx) / n
        return max(0.0, centered / n)

    @property
    def std(self) -> float:
        return self.variance ** 0.5

    def to_dict(self) -> dict[str, object]:
        return {
            "zone_id": self.zone_id,
            "count": self.count,
            "anchor": self.anchor,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "is_empty": self.is_empty,
        }


@dataclass(frozen=True)
class NormalizedDieSample:
    """Normalized die-hole telemetry bound to an active conditioning rule version."""

    canonical_key: str
    sample_id: str
    die_zone: str
    barrel_zone: str
    hole_id: int
    event_ts_ms: int
    version_id: str
    gelat_z: float
    moisture_z: float
    pressure_z: float
    torque_per_rpm: float
    raw_grad: tuple[float, float, float, float]


@dataclass(frozen=True)
class NormBatchOutput:
    """Normalized samples plus per-zone shifted-center moment states."""

    version_id: str
    samples: tuple[NormalizedDieSample, ...]
    gelat_moments: dict[str, ZoneMomentState] = field(default_factory=dict)
    moisture_moments: dict[str, ZoneMomentState] = field(default_factory=dict)
    empty_zones: tuple[str, ...] = field(default_factory=tuple)

    def to_summary(self) -> dict[str, object]:
        return {
            "version_id": self.version_id,
            "normalized_count": len(self.samples),
            "empty_zones": list(self.empty_zones),
            "gelat_zones": {k: v.to_dict() for k, v in sorted(self.gelat_moments.items())},
            "moisture_zones": {
                k: v.to_dict() for k, v in sorted(self.moisture_moments.items())
            },
        }
