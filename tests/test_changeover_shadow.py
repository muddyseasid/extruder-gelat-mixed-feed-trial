"""Unit tests for changeover arbitration and shadow-recipe isolation."""

from __future__ import annotations

import unittest

from extruder_gelat_accum.changeover_arbiter import (
    STRATEGY_FAST_CUT,
    STRATEGY_LONG_WINDOW,
    ChangeoverArbiter,
    ChangeoverCandidate,
    ChangeoverPolicy,
    score_candidate,
)
from extruder_gelat_accum.dieplate_shard_sum import (
    CompensationPair,
    ShardGradientEnvelope,
)
from extruder_gelat_accum.extrude_ver_ledger import build_default_rule_version
from extruder_gelat_accum.screw_torque_accum import ScrewTorqueAccumulator
from extruder_gelat_accum.shadow_recipe import ShadowRecipeEvaluator, shadow_version_of


def _envelope(version_id: str, weight: float, grad: tuple[float, float, float, float]) -> ShardGradientEnvelope:
    return ShardGradientEnvelope(
        shard_id=f"SH-{version_id}",
        version_id=version_id,
        active_count=4,
        weight_pair=CompensationPair(weight, 0.0),
        grad_pairs=tuple(CompensationPair(weight * g, 0.0) for g in grad),
        min_canonical_key="k-1",
        max_canonical_key="k-4",
    )


class TestChangeoverArbiter(unittest.TestCase):
    def test_default_ruling_prefers_long_window_over_unsafe_fast_cut(self) -> None:
        decision = ChangeoverArbiter().arbitrate_default()
        self.assertTrue(decision.feasible)
        self.assertEqual(decision.chosen_strategy, STRATEGY_LONG_WINDOW)
        self.assertIn(STRATEGY_FAST_CUT, decision.disqualifications)
        self.assertLess(decision.scores[STRATEGY_LONG_WINDOW], decision.scores[STRATEGY_FAST_CUT])

    def test_fast_cut_wins_when_mixing_risk_is_within_limit(self) -> None:
        decision = ChangeoverArbiter().arbitrate(
            (
                ChangeoverCandidate(STRATEGY_LONG_WINDOW, 180_000, 0, 420_000.0, 0.01),
                ChangeoverCandidate(STRATEGY_FAST_CUT, 12_000, 0, 18_000.0, 0.05),
            )
        )
        self.assertTrue(decision.feasible)
        self.assertEqual(decision.chosen_strategy, STRATEGY_FAST_CUT)

    def test_long_window_wins_when_waste_penalty_dominates(self) -> None:
        policy = ChangeoverPolicy(waste_weight=10.0, mix_risk_weight=0.5)
        decision = ChangeoverArbiter(policy).arbitrate(
            (
                ChangeoverCandidate(STRATEGY_LONG_WINDOW, 180_000, 0, 420_000.0, 0.02),
                ChangeoverCandidate(STRATEGY_FAST_CUT, 12_000, 4, 18_000.0, 0.10),
            )
        )
        self.assertEqual(decision.chosen_strategy, STRATEGY_LONG_WINDOW)

    def test_disqualified_fast_cut_with_high_mix_risk_never_selected(self) -> None:
        decision = ChangeoverArbiter().arbitrate_default()
        self.assertFalse(decision.feasible is False)  # long window stays feasible
        self.assertNotEqual(decision.chosen_strategy, STRATEGY_FAST_CUT)

    def test_all_infeasible_falls_back_to_least_mix_risk(self) -> None:
        policy = ChangeoverPolicy(max_mix_risk=0.01)
        decision = ChangeoverArbiter(policy).arbitrate(
            (
                ChangeoverCandidate(STRATEGY_LONG_WINDOW, 180_000, 0, 420_000.0, 0.9),
                ChangeoverCandidate(STRATEGY_FAST_CUT, 12_000, 0, 18_000.0, 0.05),
            )
        )
        self.assertFalse(decision.feasible)
        self.assertEqual(decision.chosen_strategy, STRATEGY_FAST_CUT)

    def test_empty_candidates_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            ChangeoverArbiter().arbitrate(())

    def test_decision_digest_is_deterministic(self) -> None:
        a = ChangeoverArbiter().arbitrate_default()
        b = ChangeoverArbiter().arbitrate_default()
        self.assertEqual(a.digest, b.digest)
        self.assertEqual(a.digest, a.digest[:16])

    def test_score_candidate_is_monotonic_in_waste(self) -> None:
        lo = score_candidate(ChangeoverCandidate("lo", 1_000, 0, 10_000.0, 0.0), ChangeoverPolicy())
        hi = score_candidate(ChangeoverCandidate("hi", 1_000, 3, 10_000.0, 0.0), ChangeoverPolicy())
        self.assertLess(lo, hi)


class TestShadowRecipe(unittest.TestCase):
    def test_shadow_version_of_gets_distinct_id(self) -> None:
        prod = build_default_rule_version("cond-v1")
        trial = build_default_rule_version("cond-v1")  # same id on purpose
        shadow = shadow_version_of(prod, trial)
        self.assertNotEqual(shadow.version_id, prod.version_id)
        self.assertFalse(shadow.is_active)

    def test_shadow_evaluation_leaves_production_state_untouched(self) -> None:
        prod = ScrewTorqueAccumulator(build_default_rule_version("cond-v1"))
        before = prod.snapshot()
        trial = build_default_rule_version("cond-trial", 2)
        evaluator = ShadowRecipeEvaluator(prod)
        result = evaluator.evaluate(
            trial,
            (_envelope("cond-v1", 2.0, (0.4, -0.3, 0.2, 0.1)),),
        )
        after = prod.snapshot()
        self.assertTrue(result.production_untouched)
        self.assertEqual(before.step_count, after.step_count)
        self.assertEqual(before.cumulative_params, after.cumulative_params)
        self.assertTrue(result.shadow_isolated)
        self.assertNotIn(result.shadow_version_id, after.isolated_versions)

    def test_shadow_step_actually_accumulates(self) -> None:
        from extruder_gelat_accum.extrude_ver_ledger import ExtrudeRuleVersion

        prod = ScrewTorqueAccumulator(build_default_rule_version("cond-v1"))
        trial = ExtrudeRuleVersion(
            "cond-trial", 2, 86.0, 27.0, 3.8, 2.2, 3.0, 0.9, 5.5, 0.90,
            notes="Distinct trial recipe",
        )
        evaluator = ShadowRecipeEvaluator(prod)
        result = evaluator.evaluate(
            trial,
            (
                _envelope("cond-v1", 2.0, (0.5, -0.2, 0.3, 0.1)),
                _envelope("cond-v1", 3.0, (-0.1, 0.4, 0.1, 0.2)),
            ),
        )
        self.assertEqual(result.shadow_step_index, 1)
        self.assertTrue(all(v != 0.0 for v in result.shadow_applied_delta))
        self.assertTrue(result.production_untouched)

    def test_shadow_trial_clip_rule_changes_delta_vs_production_rule(self) -> None:
        from extruder_gelat_accum.extrude_ver_ledger import ExtrudeRuleVersion

        prod = ScrewTorqueAccumulator(build_default_rule_version("cond-v1"))
        # Large gradient norm so the trial's tighter clip norm (2.0 vs 6.0) bites.
        big = _envelope("cond-v1", 1.0, (12.0, 8.0, 9.0, 5.0))
        trial = ExtrudeRuleVersion(
            "cond-trial", 2, 86.0, 27.0, 3.8, 2.2, 3.0, 0.9, 2.0, 0.90,
            notes="Tight-clip trial recipe",
        )
        result = ShadowRecipeEvaluator(prod).evaluate(trial, (big,))
        self.assertGreater(result.delta_divergence, 0.0)

    def test_shadow_eval_production_step_count_zero_for_fresh_accumulator(self) -> None:
        prod = ScrewTorqueAccumulator(build_default_rule_version("cond-v1"))
        trial = build_default_rule_version("cond-trial", 2)
        result = ShadowRecipeEvaluator(prod).evaluate(
            trial, (_envelope("cond-v1", 1.0, (0.1, 0.1, 0.1, 0.1)),)
        )
        self.assertEqual(result.production_step_count, 0)


if __name__ == "__main__":
    unittest.main()
