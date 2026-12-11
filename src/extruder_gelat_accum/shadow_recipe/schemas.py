"""Data contracts for shadow (trial) recipe evaluation against a production version."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ShadowEvaluation:
    """Outcome of evaluating a trial recipe in an isolated shadow accumulator."""

    production_version_id: str
    shadow_version_id: str
    shadow_step_index: int
    shadow_applied_delta: tuple[float, ...]
    production_step_count: int
    production_cumulative_params: tuple[float, ...]
    delta_divergence: float
    production_untouched: bool
    shadow_isolated: bool

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["shadow_applied_delta"] = list(self.shadow_applied_delta)
        data["production_cumulative_params"] = list(self.production_cumulative_params)
        return data
