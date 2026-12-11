"""Species/recipe changeover arbitration between long-window and fast-cut plans."""

from __future__ import annotations

import hashlib
import json
from typing import Iterable, Sequence

from extruder_gelat_accum.changeover_arbiter.schemas import (
    STRATEGY_FAST_CUT,
    STRATEGY_LONG_WINDOW,
    ChangeoverCandidate,
    ChangeoverDecision,
    ChangeoverPolicy,
)


def _normalized_cost(value: float, ceiling: float) -> float:
    if ceiling <= 0.0:
        return 0.0
    return max(0.0, value) / ceiling


def score_candidate(candidate: ChangeoverCandidate, policy: ChangeoverPolicy) -> float:
    """Lower-is-better score combining waste, changeover duration, and mixing risk."""
    policy.validate()
    candidate.validate()
    waste_term = policy.waste_weight * float(candidate.waste_segments)
    change_term = policy.changeover_weight * _normalized_cost(
        candidate.changeover_ms, policy.max_changeover_ms
    )
    mix_term = policy.mix_risk_weight * candidate.mix_risk
    return waste_term + change_term + mix_term


def _decision_digest(
    selected: ChangeoverCandidate,
    scores: dict[str, float],
    rationale: str,
) -> str:
    payload = json.dumps(
        {
            "strategy": selected.strategy,
            "window_ms": selected.window_ms,
            "waste_segments": selected.waste_segments,
            "changeover_ms": selected.changeover_ms,
            "mix_risk": selected.mix_risk,
            "scores": scores,
            "rationale": rationale,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class ChangeoverArbiter:
    """Arbitrates the long-window vs fast-cut trade-off and records the ruling."""

    def __init__(self, policy: ChangeoverPolicy | None = None) -> None:
        self._policy = policy or ChangeoverPolicy()
        self._policy.validate()

    @property
    def policy(self) -> ChangeoverPolicy:
        return self._policy

    def arbitrate(self, candidates: Iterable[ChangeoverCandidate]) -> ChangeoverDecision:
        """Pick the lowest-scoring feasible plan, disqualifying unsafe fast cuts."""
        ordered = tuple(candidates)
        if not ordered:
            raise ValueError("at least one changeover candidate is required")
        for candidate in ordered:
            candidate.validate()

        scores: dict[str, float] = {}
        disqualifications: dict[str, str] = {}
        feasible: list[ChangeoverCandidate] = []
        for candidate in ordered:
            score = score_candidate(candidate, self._policy)
            scores[candidate.strategy] = score
            reason = ""
            if candidate.mix_risk > self._policy.max_mix_risk:
                reason = (
                    f"mix_risk {candidate.mix_risk:.3f} exceeds "
                    f"limit {self._policy.max_mix_risk:.3f}"
                )
            elif candidate.changeover_ms > self._policy.max_changeover_ms:
                reason = (
                    f"changeover_ms {candidate.changeover_ms:.1f} exceeds "
                    f"limit {self._policy.max_changeover_ms:.1f}"
                )
            elif candidate.waste_segments < self._policy.min_waste_segments:
                reason = (
                    f"waste_segments {candidate.waste_segments} below "
                    f"floor {self._policy.min_waste_segments}"
                )
            if reason:
                disqualifications[candidate.strategy] = reason
            else:
                feasible.append(candidate)

        if not feasible:
            # Nothing satisfies the hard limits: fall back to the least risky plan
            # so the line is never left without an explicit, recorded ruling.
            fallback = min(ordered, key=lambda c: (c.mix_risk, scores[c.strategy]))
            rationale = (
                "no candidate satisfied hard limits; choosing least mixing risk "
                f"{fallback.strategy}"
            )
            return ChangeoverDecision(
                chosen_strategy=fallback.strategy,
                feasible=False,
                score=scores[fallback.strategy],
                rationale=rationale,
                candidates=ordered,
                scores=scores,
                disqualifications=disqualifications,
                digest=_decision_digest(fallback, scores, rationale),
            )

        chosen = min(
            feasible,
            key=lambda c: (scores[c.strategy], c.mix_risk, c.changeover_ms),
        )
        others = [c for c in feasible if c.strategy != chosen.strategy]
        rationale = (
            f"selected {chosen.strategy}: waste={chosen.waste_segments}, "
            f"changeover_ms={chosen.changeover_ms:.1f}, mix_risk={chosen.mix_risk:.3f}, "
            f"score={scores[chosen.strategy]:.4f}"
        )
        if others:
            loser = min(others, key=lambda c: scores[c.strategy])
            rationale += (
                f"; beats {loser.strategy} (waste={loser.waste_segments}, "
                f"changeover_ms={loser.changeover_ms:.1f}, "
                f"mix_risk={loser.mix_risk:.3f}, score={scores[loser.strategy]:.4f})"
            )
        return ChangeoverDecision(
            chosen_strategy=chosen.strategy,
            feasible=True,
            score=scores[chosen.strategy],
            rationale=rationale,
            candidates=ordered,
            scores=scores,
            disqualifications=disqualifications,
            digest=_decision_digest(chosen, scores, rationale),
        )

    def arbitrate_default(self, lots: Sequence[object] | None = None) -> ChangeoverDecision:
        """Arbitrate the canonical long-window vs fast-cut trade-off.

        The long-window plan minimizes waste but stretches changeover time; the
        fast-cut plan is quick but risks mixing adjacent species recipes.
        """
        return self.arbitrate(
            (
                ChangeoverCandidate(
                    strategy=STRATEGY_LONG_WINDOW,
                    window_ms=180_000,
                    waste_segments=0,
                    changeover_ms=420_000.0,
                    mix_risk=0.01,
                ),
                ChangeoverCandidate(
                    strategy=STRATEGY_FAST_CUT,
                    window_ms=12_000,
                    waste_segments=5,
                    changeover_ms=18_000.0,
                    mix_risk=0.62,
                ),
            )
        )
