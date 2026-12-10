"""Data contracts for screw torque micro-batch gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass


CONTROL_AXES = ("feed_rate", "steam_valve", "screw_rpm", "die_temp")


@dataclass(frozen=True)
class TorqueStepUpdate:
    """Clipped and decay-scheduled control update produced by finalizing a step."""

    version_id: str
    step_index: int
    active_samples: int
    total_weight: float
    raw_mean_grad: tuple[float, ...]
    clipped_grad: tuple[float, ...]
    applied_delta: tuple[float, ...]
    grad_norm_before_clip: float
    was_clipped: bool
    decay_multiplier: float
    digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "version_id": self.version_id,
            "step_index": self.step_index,
            "active_samples": self.active_samples,
            "total_weight": self.total_weight,
            "raw_mean_grad": list(self.raw_mean_grad),
            "clipped_grad": list(self.clipped_grad),
            "applied_delta": list(self.applied_delta),
            "grad_norm_before_clip": self.grad_norm_before_clip,
            "was_clipped": self.was_clipped,
            "decay_multiplier": self.decay_multiplier,
            "digest": self.digest,
        }


@dataclass(frozen=True)
class AccumulatorSnapshot:
    """Bounded O(1) diagnostic snapshot of the active screw torque accumulator."""

    version_id: str
    version_seq: int
    step_count: int
    staged_samples: int
    staged_weight_hi: float
    staged_weight_lo: float
    staged_mean_grad: tuple[float, ...]
    cumulative_params: tuple[float, ...]
    isolated_versions: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "version_id": self.version_id,
            "version_seq": self.version_seq,
            "step_count": self.step_count,
            "staged_samples": self.staged_samples,
            "staged_weight": self.staged_weight_hi + self.staged_weight_lo,
            "staged_mean_grad": list(self.staged_mean_grad),
            "cumulative_params": {
                axis: val for axis, val in zip(CONTROL_AXES, self.cumulative_params)
            },
            "isolated_versions": list(self.isolated_versions),
        }
