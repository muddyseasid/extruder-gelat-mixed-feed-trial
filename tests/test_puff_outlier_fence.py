"""Unit tests for puff_outlier_fence blowout isolation and overflow-safe weighting."""

from __future__ import annotations

import math
import unittest

from extruder_gelat_accum.extrude_ver_ledger import build_default_rule_version
from extruder_gelat_accum.puff_outlier_fence import (
    PuffOutlierFence,
    ShiftedPartitionState,
    compute_shifted_weights,
    merge_partition_states,
    stable_logistic_weight,
)
from extruder_gelat_accum.starch_moisture_norm import NormalizedDieSample


def _norm_sample(
    sample_id: str,
    gelat_z: float = 0.2,
    moisture_z: float = -0.1,
    pressure_z: float = 0.1,
    hole_id: int = 1,
) -> NormalizedDieSample:
    return NormalizedDieSample(
        canonical_key=f"0000000000010000|DZ-A|{hole_id:04d}|{sample_id}",
        sample_id=sample_id,
        die_zone="DZ-A",
        barrel_zone="BZ-SHEAR",
        hole_id=hole_id,
        event_ts_ms=10_000,
        version_id="cond-v1",
        gelat_z=gelat_z,
        moisture_z=moisture_z,
        pressure_z=pressure_z,
        torque_per_rpm=1.45,
        raw_grad=(0.3, -0.2, 0.4, 0.1),
    )


class TestPuffOutlierFence(unittest.TestCase):
    def test_extreme_positive_and_negative_logits_never_overflow_or_underflow(self) -> None:
        dist_hi = compute_shifted_weights(
            keys=["k1", "k2", "k3"],
            logits=[1200.0, 1199.0, 1198.0],
        )
        self.assertAlmostEqual(dist_hi.total_weight, 1.0, places=12)
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in dist_hi.weights))

        dist_lo = compute_shifted_weights(
            keys=["k1", "k2", "k3"],
            logits=[-1500.0, -1501.0, -1502.0],
        )
        self.assertAlmostEqual(dist_lo.total_weight, 1.0, places=12)
        self.assertTrue(all(math.isfinite(w) and w > 0.0 for w in dist_lo.weights))

    def test_stable_logistic_weight_bounds_extreme_margins(self) -> None:
        self.assertEqual(stable_logistic_weight(5000.0), 1.0)
        self.assertEqual(stable_logistic_weight(-5000.0), 0.0)
        self.assertAlmostEqual(stable_logistic_weight(0.0), 0.5, places=12)
        self.assertEqual(stable_logistic_weight(math.nan), 0.0)

    def test_blowout_and_overpaste_die_holes_are_quarantined_with_zero_weight(self) -> None:
        fence = PuffOutlierFence(build_default_rule_version())
        samples = [
            _norm_sample("S-NORMAL", gelat_z=0.3, moisture_z=0.2, pressure_z=0.1, hole_id=1),
            _norm_sample("S-BLOW", gelat_z=1.0, moisture_z=0.5, pressure_z=6.0, hole_id=9),
            _norm_sample("S-PASTE", gelat_z=5.5, moisture_z=0.2, pressure_z=0.1, hole_id=4),
        ]
        report = fence.fence_batch(samples)
        self.assertEqual(report.accepted_count, 1)
        self.assertEqual(report.quarantined_count, 2)
        self.assertEqual(report.quarantined_holes, ("DZ-A#004", "DZ-A#009"))
        for q in report.quarantined:
            self.assertEqual(q.reliability_weight, 0.0)

    def test_empty_batch_returns_empty_distribution_cleanly(self) -> None:
        fence = PuffOutlierFence(build_default_rule_version())
        report = fence.fence_batch([])
        self.assertEqual(report.accepted_count, 0)
        self.assertEqual(report.weight_distribution.total_weight, 0.0)
        self.assertTrue(report.partition_state.is_empty)

    def test_shifted_partition_merge_is_associative_across_extreme_scales(self) -> None:
        logits = [900.0, 901.5, 899.2, 902.0, 898.5]
        full = compute_shifted_weights([f"k{i}" for i in range(len(logits))], logits)
        s1 = compute_shifted_weights(["k0", "k1"], logits[:2])
        s2 = compute_shifted_weights(["k2", "k3", "k4"], logits[2:])
        merged = merge_partition_states(
            ShiftedPartitionState(2, s1.max_logit, s1.partition_sum),
            ShiftedPartitionState(3, s2.max_logit, s2.partition_sum),
        )
        self.assertEqual(merged.count, 5)
        self.assertAlmostEqual(merged.max_logit, full.max_logit, places=12)
        self.assertAlmostEqual(merged.sum_exp, full.partition_sum, places=12)

    def test_temperature_scaling_sharpens_weight_distribution(self) -> None:
        soft = compute_shifted_weights(["a", "b"], [2.0, 1.0], temperature=2.0)
        sharp = compute_shifted_weights(["a", "b"], [2.0, 1.0], temperature=0.5)
        self.assertGreater(sharp.weights[0], soft.weights[0])

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compute_shifted_weights(["a"], [1.0, 2.0])
        with self.assertRaises(ValueError):
            compute_shifted_weights(["a"], [1.0], temperature=0.0)


if __name__ == "__main__":
    unittest.main()
