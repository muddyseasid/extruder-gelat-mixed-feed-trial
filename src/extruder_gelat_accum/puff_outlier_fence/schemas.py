"""Data contracts for puffing anomaly detection and overflow-safe die weighting."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FencedDieSample:
    """Normalized die sample annotated with drift severity and reliability weight."""

    canonical_key: str
    sample_id: str
    die_zone: str
    hole_id: int
    version_id: str
    drift_score: float
    stability_logit: float
    reliability_weight: float
    is_quarantined: bool
    quarantine_reason: str
    raw_grad: tuple[float, float, float, float]


@dataclass(frozen=True)
class ShiftedPartitionState:
    """Associative shifted-max exponential partition state for distributed weighting."""

    count: int
    max_logit: float
    sum_exp: float

    @property
    def is_empty(self) -> bool:
        return self.count == 0

    def to_dict(self) -> dict[str, object]:
        return {
            "count": self.count,
            "max_logit": self.max_logit if self.count > 0 else None,
            "sum_exp": self.sum_exp,
        }


@dataclass(frozen=True)
class DieWeightDistribution:
    """Overflow/underflow-safe normalized attention weights over active die holes."""

    keys: tuple[str, ...]
    weights: tuple[float, ...]
    max_logit: float
    partition_sum: float

    @property
    def total_weight(self) -> float:
        return sum(self.weights)


@dataclass(frozen=True)
class OutlierFenceReport:
    """Fence output separating accepted die samples from isolated puff anomalies."""

    version_id: str
    accepted: tuple[FencedDieSample, ...]
    quarantined: tuple[FencedDieSample, ...]
    partition_state: ShiftedPartitionState
    weight_distribution: DieWeightDistribution
    quarantined_holes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def accepted_count(self) -> int:
        return len(self.accepted)

    @property
    def quarantined_count(self) -> int:
        return len(self.quarantined)

    def to_summary(self) -> dict[str, object]:
        return {
            "version_id": self.version_id,
            "accepted_count": self.accepted_count,
            "quarantined_count": self.quarantined_count,
            "quarantined_holes": list(self.quarantined_holes),
            "partition_state": self.partition_state.to_dict(),
            "weight_sum": self.weight_distribution.total_weight,
        }
