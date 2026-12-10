"""Contracts for error-free canonical binary-tree die-plate shard reduction."""

from __future__ import annotations

from dataclasses import dataclass, field


GRAD_DIM = 4


@dataclass(frozen=True)
class CompensationPair:
    """Error-free floating-point sum pair (hi, lo) carrying extended mantissa precision."""

    hi: float = 0.0
    lo: float = 0.0

    @property
    def value(self) -> float:
        return self.hi + self.lo

    def as_tuple(self) -> tuple[float, float]:
        return (self.hi, self.lo)


@dataclass(frozen=True)
class ShardGradientEnvelope:
    """Reduced gradient and weight state for one die-plate shard or micro-batch."""

    shard_id: str
    version_id: str
    active_count: int
    weight_pair: CompensationPair
    grad_pairs: tuple[CompensationPair, ...]
    min_canonical_key: str = ""
    max_canonical_key: str = ""

    @property
    def is_empty(self) -> bool:
        return self.active_count == 0 or self.weight_pair.value <= 0.0

    def mean_gradient(self) -> tuple[float, ...]:
        denom = self.weight_pair.value
        if self.active_count == 0 or denom <= 0.0:
            return tuple(0.0 for _ in range(len(self.grad_pairs)))
        return tuple(pair.value / denom for pair in self.grad_pairs)

    def to_dict(self) -> dict[str, object]:
        return {
            "shard_id": self.shard_id,
            "version_id": self.version_id,
            "active_count": self.active_count,
            "weight_hi": self.weight_pair.hi,
            "weight_lo": self.weight_pair.lo,
            "weight_total": self.weight_pair.value,
            "mean_gradient": list(self.mean_gradient()),
            "min_canonical_key": self.min_canonical_key,
            "max_canonical_key": self.max_canonical_key,
        }


@dataclass(frozen=True)
class DieplateReductionResult:
    """Full reduction outcome across all die-plate zone shards for a lot."""

    version_id: str
    merged_envelope: ShardGradientEnvelope
    shard_envelopes: dict[str, ShardGradientEnvelope] = field(default_factory=dict)
    digest: str = ""

    def to_summary(self) -> dict[str, object]:
        return {
            "version_id": self.version_id,
            "active_count": self.merged_envelope.active_count,
            "weight_total": self.merged_envelope.weight_pair.value,
            "mean_gradient": list(self.merged_envelope.mean_gradient()),
            "shard_count": len(self.shard_envelopes),
            "digest": self.digest,
        }
