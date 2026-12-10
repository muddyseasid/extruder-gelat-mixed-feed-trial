"""Unit tests for screw_torque_accum gradient accumulation, clipping, and version isolation."""

from __future__ import annotations

import math
import unittest

from extruder_gelat_accum.dieplate_shard_sum import (
    CompensationPair,
    ShardGradientEnvelope,
)
from extruder_gelat_accum.extrude_ver_ledger import build_default_rule_version
from extruder_gelat_accum.screw_torque_accum import (
    ScrewTorqueAccumulator,
    clip_gradient_l2,
)


def _envelope(
    shard_id: str,
    version_id: str,
    weight: float,
    grad: tuple[float, float, float, float],
    active_count: int = 4,
) -> ShardGradientEnvelope:
    return ShardGradientEnvelope(
        shard_id=shard_id,
        version_id=version_id,
        active_count=active_count,
        weight_pair=CompensationPair(weight, 0.0),
        grad_pairs=tuple(CompensationPair(weight * g, 0.0) for g in grad),
        min_canonical_key=f"{shard_id}-0001",
        max_canonical_key=f"{shard_id}-0004",
    )


class TestScrewTorqueAccum(unittest.TestCase):
    def test_l2_clipping_caps_large_gradients_and_preserves_direction(self) -> None:
        clipped, norm, was_clipped = clip_gradient_l2((3.0, 4.0, 0.0, 0.0), max_norm=2.5)
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(norm, 5.0, places=12)
        self.assertAlmostEqual(clipped[0], 1.5, places=12)
        self.assertAlmostEqual(clipped[1], 2.0, places=12)

        unclipped, norm2, was_clipped2 = clip_gradient_l2((0.3, 0.4, 0.0, 0.0), max_norm=2.5)
        self.assertFalse(was_clipped2)
        self.assertAlmostEqual(norm2, 0.5, places=12)
        self.assertEqual(unclipped, (0.3, 0.4, 0.0, 0.0))

    def test_micro_batch_accumulation_matches_full_batch_step(self) -> None:
        rule = build_default_rule_version()
        e1 = _envelope("LOT-1", rule.version_id, 2.0, (0.5, -0.4, 0.2, 0.1), 3)
        e2 = _envelope("LOT-2", rule.version_id, 3.0, (-0.2, 0.6, -0.1, 0.3), 5)

        acc_micro = ScrewTorqueAccumulator(rule, base_lr=0.1)
        acc_micro.accumulate_envelope(e1)
        acc_micro.accumulate_envelope(e2)
        step_micro = acc_micro.finalize_step()

        merged = _envelope(
            "ALL",
            rule.version_id,
            5.0,
            (
                (2.0 * 0.5 + 3.0 * -0.2) / 5.0,
                (2.0 * -0.4 + 3.0 * 0.6) / 5.0,
                (2.0 * 0.2 + 3.0 * -0.1) / 5.0,
                (2.0 * 0.1 + 3.0 * 0.3) / 5.0,
            ),
            8,
        )
        acc_full = ScrewTorqueAccumulator(rule, base_lr=0.1)
        acc_full.accumulate_envelope(merged)
        step_full = acc_full.finalize_step()

        for a, b in zip(step_micro.applied_delta, step_full.applied_delta):
            self.assertAlmostEqual(a, b, places=13)

    def test_decay_schedule_reduces_step_magnitude_monotonically(self) -> None:
        rule = build_default_rule_version()
        acc = ScrewTorqueAccumulator(rule, base_lr=0.1)
        env = _envelope("LOT-D", rule.version_id, 2.0, (1.0, 0.0, 0.0, 0.0), 4)
        acc.accumulate_envelope(env)
        s0 = acc.finalize_step()
        acc.accumulate_envelope(env)
        s1 = acc.finalize_step()
        self.assertAlmostEqual(s1.decay_multiplier, rule.decay_factor, places=12)
        self.assertAlmostEqual(
            abs(s1.applied_delta[0]),
            abs(s0.applied_delta[0]) * rule.decay_factor,
            places=13,
        )

    def test_version_switch_isolates_stale_staged_buffers_and_blocks_mismatch(self) -> None:
        v1 = build_default_rule_version("cond-v1", 1)
        v2 = build_default_rule_version("cond-v2", 2)
        acc = ScrewTorqueAccumulator(v1)
        acc.accumulate_envelope(_envelope("STALE-V1", "cond-v1", 2.0, (2.0, 2.0, 2.0, 2.0), 4))
        self.assertEqual(acc.snapshot().staged_samples, 4)

        acc.switch_rule(v2, reset_staged=True)
        self.assertEqual(acc.snapshot().version_id, "cond-v2")
        self.assertEqual(acc.snapshot().staged_samples, 0)

        with self.assertRaises(ValueError):
            acc.accumulate_envelope(_envelope("WRONG-VER", "cond-v1", 1.0, (1.0, 0.0, 0.0, 0.0), 2))

        acc.switch_rule(v1, reset_staged=True)
        self.assertEqual(acc.snapshot().staged_samples, 0)

    def test_retract_envelope_removes_late_lot_before_step_finalize(self) -> None:
        rule = build_default_rule_version()
        e_keep = _envelope("KEEP", rule.version_id, 2.0, (0.4, -0.3, 0.2, 0.1), 4)
        e_drop = _envelope("DROP", rule.version_id, 1.5, (4.0, 4.0, 4.0, 4.0), 3)

        acc = ScrewTorqueAccumulator(rule)
        acc.accumulate_envelope(e_keep)
        acc.accumulate_envelope(e_drop)
        acc.retract_envelope(e_drop)
        step = acc.finalize_step()

        ref = ScrewTorqueAccumulator(rule)
        ref.accumulate_envelope(e_keep)
        step_ref = ref.finalize_step()

        self.assertEqual(step.active_samples, step_ref.active_samples)
        for a, b in zip(step.applied_delta, step_ref.applied_delta):
            self.assertAlmostEqual(a, b, places=13)

    def test_empty_finalize_does_not_advance_step_count(self) -> None:
        rule = build_default_rule_version()
        acc = ScrewTorqueAccumulator(rule)
        step = acc.finalize_step()
        self.assertEqual(step.step_index, 0)
        self.assertEqual(step.applied_delta, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(acc.snapshot().step_count, 0)

    def test_invalid_clip_or_lr_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            clip_gradient_l2((1.0, 0.0), max_norm=0.0)
        with self.assertRaises(ValueError):
            ScrewTorqueAccumulator(build_default_rule_version(), base_lr=0.0)
        self.assertTrue(math.isfinite(clip_gradient_l2((0.0, 0.0, 0.0, 0.0), 1.0)[1]))


if __name__ == "__main__":
    unittest.main()
