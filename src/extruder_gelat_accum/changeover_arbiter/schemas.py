"""Data contracts for species/recipe changeover arbitration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


STRATEGY_LONG_WINDOW = "long_window"
"""Slow changeover: drains the barrel over a long window, minimal waste."""

STRATEGY_FAST_CUT = "fast_cut"
"""Fast changeover: short window, but adjacent species recipes can mix."""


@dataclass(frozen=True)
class ChangeoverCandidate:
    """One candidate changeover plan with its waste, timing, and mixing profile."""

    strategy: str
    window_ms: int
    waste_segments: int
    changeover_ms: float
    mix_risk: float

    def validate(self) -> None:
        if not self.strategy.strip():
            raise ValueError("strategy must not be empty")
        if self.window_ms < 0:
            raise ValueError("window_ms must be non-negative")
        if self.waste_segments < 0:
            raise ValueError("waste_segments must be non-negative")
        if self.changeover_ms < 0.0:
            raise ValueError("changeover_ms must be non-negative")
        if not (0.0 <= self.mix_risk <= 1.0):
            raise ValueError("mix_risk must lie in [0, 1]")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ChangeoverPolicy:
    """Weights and hard limits used to arbitrate between changeover strategies."""

    waste_weight: float = 1.0
    changeover_weight: float = 0.6
    mix_risk_weight: float = 2.5
    max_mix_risk: float = 0.35
    max_changeover_ms: float = 900_000.0
    min_waste_segments: int = 0

    def validate(self) -> None:
        if min(self.waste_weight, self.changeover_weight, self.mix_risk_weight) < 0.0:
            raise ValueError("changeover weights must be non-negative")
        if not (0.0 <= self.max_mix_risk <= 1.0):
            raise ValueError("max_mix_risk must lie in [0, 1]")
        if self.max_changeover_ms <= 0.0:
            raise ValueError("max_changeover_ms must be strictly positive")


@dataclass(frozen=True)
class ChangeoverDecision:
    """Chosen changeover strategy with the scored evidence behind the ruling."""

    chosen_strategy: str
    feasible: bool
    score: float
    rationale: str
    candidates: tuple[ChangeoverCandidate, ...] = field(default_factory=tuple)
    scores: dict[str, float] = field(default_factory=dict)
    disqualifications: dict[str, str] = field(default_factory=dict)
    digest: str = ""

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["candidates"] = [c.to_dict() for c in self.candidates]
        return data
