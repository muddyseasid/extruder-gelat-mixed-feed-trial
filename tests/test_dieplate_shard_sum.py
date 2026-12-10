"""Unit tests for dieplate_shard_sum canonical binary-tree reduction and retraction."""

from __future__ import annotations

import random
import unittest

from extruder_gelat_accum.dieplate_shard_sum import (
    CompensationPair,
    DieplateShardReducer,
    canonical_tree_reduce_pairs,
    dd_add,
    dd_sub,
    merge_shard_envelopes,
    retract_shard_envelope,
)
from extruder_gelat_accum.extrude_ver_ledger import build_default_rule_version
from extruder_gelat_accum.puff_outlier_fence import FencedDieSample


def _fenced(
    idx: int,
    die_zone: str = "DZ-A",
    weight: float = 0.85,
    grad: tuple[float, float, float, float] = (0.1, -0.2, 0.3, -0.4),
    quarantined: bool = False,
    version_id: str = "cond-v1",
) -> FencedDieSample:
    return FencedDieSample(
        canonical_key=f"{10_000 + idx:016d}|{die_zone}|{idx % 8:04d}|S-{idx:04d}",
        sample_id=f"S-{idx:04d}",
        die_zone=die_zone,
        hole_id=idx % 8,
        version_id=version_id,
        drift_score=0.5,
        stability_logit=-0.5,
        reliability_weight=0.0 if quarantined else weight,
        is_quarantined=quarantined,
        quarantine_reason="blowout" if quarantined else "",
        raw_grad=grad,
    )


class TestDieplateShardSum(unittest.TestCase):
    def test_dd_add_preserves_small_terms_against_huge_magnitude(self) -> None:
        huge = CompensationPair(1e16, 0.0)
        tiny = CompensationPair(1.25, 0.0)
        res = dd_sub(dd_add(huge, tiny), huge)
        self.assertAlmostEqual(res.value, 1.25, places=12)

    def test_canonical_tree_reduce_is_order_invariant_across_permutations(self) -> None:
        leaves = [
            (f"k-{i:04d}", CompensationPair((1e8 if i == 0 else (-1e8 if i == 1 else 1e-4 * i)), 0.0))
            for i in range(32)
        ]
        ref = canonical_tree_reduce_pairs(leaves)
        rng = random.Random(42)
        shuffled = list(leaves)
        rng.shuffle(shuffled)
        cand = canonical_tree_reduce_pairs(shuffled)
        self.assertEqual(ref.hi, cand.hi)
        self.assertEqual(ref.lo, cand.lo)

    def test_multi_shard_merge_matches_single_shard_and_micro_batches(self) -> None:
        rule = build_default_rule_version()
        reducer = DieplateShardReducer(rule)
        zones = ("DZ-INNER", "DZ-MID", "DZ-OUTER")
        samples = [
            _fenced(
                i,
                die_zone=zones[i % 3],
                weight=0.6 + (i % 5) * 0.07,
                grad=(0.11 * i - 1.2, -0.07 * i + 0.4, 0.05 * i, -0.09 * i + 0.8),
            )
            for i in range(30)
        ]
        full_env = reducer.reduce_shard("ALL", samples)
        sharded = reducer.reduce_by_die_zone(samples).merged_envelope

        rng = random.Random(99)
        shuffled = list(samples)
        rng.shuffle(shuffled)
        micro_envs = [
            reducer.reduce_shard(f"M-{k}", shuffled[k : k + 4])
            for k in range(0, len(shuffled), 4)
        ]
        micro_merged = merge_shard_envelopes(micro_envs, version_id=rule.version_id)

        for a, b, c in zip(
            full_env.mean_gradient(),
            sharded.mean_gradient(),
            micro_merged.mean_gradient(),
        ):
            self.assertAlmostEqual(a, b, places=13)
            self.assertAlmostEqual(a, c, places=13)

    def test_quarantined_samples_have_strictly_zero_contribution(self) -> None:
        rule = build_default_rule_version()
        reducer = DieplateShardReducer(rule)
        clean = [_fenced(i, grad=(0.5, -0.2, 0.3, 0.1)) for i in range(8)]
        with_outliers = clean + [
            _fenced(99, grad=(9999.0, -9999.0, 9999.0, -9999.0), quarantined=True)
        ]
        r_clean = reducer.reduce_by_die_zone(clean)
        r_mixed = reducer.reduce_by_die_zone(with_outliers)
        self.assertEqual(r_clean.merged_envelope.active_count, r_mixed.merged_envelope.active_count)
        self.assertEqual(r_clean.digest, r_mixed.digest)

    def test_late_lot_retraction_restores_exact_remaining_envelope(self) -> None:
        rule = build_default_rule_version()
        reducer = DieplateShardReducer(rule)
        lot_a = [_fenced(i, grad=(0.2 * i, -0.1 * i, 0.3, 0.4)) for i in range(10)]
        lot_b = [_fenced(100 + i, grad=(-0.5 * i, 0.6, -0.2, 0.9)) for i in range(6)]
        env_a = reducer.reduce_shard("LOT-A", lot_a)
        env_b = reducer.reduce_shard("LOT-B", lot_b)
        combined = merge_shard_envelopes((env_a, env_b), version_id=rule.version_id)
        restored = retract_shard_envelope(combined, env_b)
        self.assertEqual(restored.active_count, env_a.active_count)
        for a, b in zip(restored.mean_gradient(), env_a.mean_gradient()):
            self.assertAlmostEqual(a, b, places=13)

    def test_retracting_all_samples_resets_to_zero_envelope(self) -> None:
        rule = build_default_rule_version()
        env = DieplateShardReducer(rule).reduce_shard("LOT-X", [_fenced(1)])
        zeroed = retract_shard_envelope(env, env)
        self.assertTrue(zeroed.is_empty)
        self.assertEqual(zeroed.mean_gradient(), (0.0, 0.0, 0.0, 0.0))

    def test_cross_version_merge_raises_value_error(self) -> None:
        env_v1 = DieplateShardReducer(build_default_rule_version("cond-v1")).reduce_shard(
            "S1", [_fenced(1, version_id="cond-v1")]
        )
        env_v2 = DieplateShardReducer(build_default_rule_version("cond-v2", 2)).reduce_shard(
            "S2", [_fenced(2, version_id="cond-v2")]
        )
        with self.assertRaises(ValueError):
            merge_shard_envelopes((env_v1, env_v2))


if __name__ == "__main__":
    unittest.main()
