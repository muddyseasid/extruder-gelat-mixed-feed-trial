"""Unit tests for starch_moisture_norm shifted-center moments and edge guards."""

from __future__ import annotations

import math
import unittest

from extruder_gelat_accum.barrel_lot_intake import CanonicalBarrelSample
from extruder_gelat_accum.extrude_ver_ledger import build_default_rule_version
from extruder_gelat_accum.starch_moisture_norm import (
    StarchMoistureNormalizer,
    accumulate_zone_moments,
    merge_zone_moments,
)


def _canon(
    sample_id: str,
    die_zone: str = "DZ-A",
    gelat: float = 84.5,
    moisture: float = 26.2,
    pressure: float = 3.8,
    rpm: float = 280.0,
) -> CanonicalBarrelSample:
    return CanonicalBarrelSample(
        canonical_key=f"0000000000010000|{die_zone}|0001|{sample_id}",
        sample_id=sample_id,
        lot_id="LOT-N1",
        barrel_zone="BZ-COOK",
        die_zone=die_zone,
        hole_id=1,
        event_ts_ms=10_000,
        gelatinization_pct=gelat,
        steam_moisture_pct=moisture,
        die_pressure_mpa=pressure,
        screw_torque_nm=420.0,
        screw_rpm=rpm,
    )


class TestStarchMoistureNorm(unittest.TestCase):
    def test_large_baseline_offset_avoids_catastrophic_cancellation(self) -> None:
        base = 1e9
        deltas = [0.25, 0.50, 0.75, 1.00, 1.25]
        vals = [base + d for d in deltas]
        state = accumulate_zone_moments("DZ-HIGH", vals)
        expected_var = sum((d - 0.75) ** 2 for d in deltas) / len(deltas)
        self.assertAlmostEqual(state.mean, base + 0.75, places=9)
        self.assertAlmostEqual(state.variance, expected_var, places=12)

    def test_zero_variance_and_single_sample_produce_finite_zero_std(self) -> None:
        const_state = accumulate_zone_moments("DZ-CONST", [85.0, 85.0, 85.0, 85.0])
        self.assertEqual(const_state.variance, 0.0)
        self.assertEqual(const_state.std, 0.0)
        single_state = accumulate_zone_moments("DZ-ONE", [84.2])
        self.assertEqual(single_state.variance, 0.0)
        self.assertTrue(math.isfinite(single_state.mean))

    def test_empty_bucket_guard_returns_clean_empty_zone(self) -> None:
        empty = accumulate_zone_moments("DZ-EMPTY", [])
        self.assertTrue(empty.is_empty)
        self.assertEqual(empty.mean, 0.0)
        self.assertEqual(empty.variance, 0.0)

        norm = StarchMoistureNormalizer(build_default_rule_version())
        out = norm.normalize_batch([], expected_zones=("DZ-INNER", "DZ-OUTER"))
        self.assertEqual(out.empty_zones, ("DZ-INNER", "DZ-OUTER"))
        self.assertTrue(out.gelat_moments["DZ-INNER"].is_empty)

    def test_associative_moment_merge_matches_full_batch(self) -> None:
        base = 1e8
        vals = [base + 0.15 * i + (i % 3) * 0.04 for i in range(18)]
        full = accumulate_zone_moments("DZ-A", vals)
        left = accumulate_zone_moments("DZ-A", vals[:7], anchor=vals[0])
        mid = accumulate_zone_moments("DZ-A", vals[7:13], anchor=vals[7])
        right = accumulate_zone_moments("DZ-A", vals[13:], anchor=vals[13])
        merged = merge_zone_moments(merge_zone_moments(left, mid), right)
        self.assertEqual(merged.count, full.count)
        self.assertAlmostEqual(merged.mean, full.mean, places=10)
        self.assertAlmostEqual(merged.variance, full.variance, places=12)

    def test_merge_with_empty_state_is_identity(self) -> None:
        non_empty = accumulate_zone_moments("DZ-A", [82.0, 84.0, 86.0])
        empty = accumulate_zone_moments("DZ-A", [])
        self.assertEqual(merge_zone_moments(empty, non_empty).mean, non_empty.mean)
        self.assertEqual(merge_zone_moments(non_empty, empty).variance, non_empty.variance)

    def test_rule_version_parameters_propagate_into_normalized_output(self) -> None:
        r1 = build_default_rule_version(version_id="cond-v1")
        r2 = build_default_rule_version(version_id="cond-v2", version_seq=2)
        s = _canon("S-1", gelat=88.5, moisture=28.7)
        out1 = StarchMoistureNormalizer(r1).normalize_sample(s)
        out2 = StarchMoistureNormalizer(r2).normalize_sample(s)
        self.assertEqual(out1.version_id, "cond-v1")
        self.assertEqual(out2.version_id, "cond-v2")
        self.assertAlmostEqual(out1.gelat_z, 1.0, places=12)
        self.assertAlmostEqual(out1.moisture_z, 1.0, places=12)

    def test_zero_rpm_uses_safe_floor_without_division_error(self) -> None:
        norm = StarchMoistureNormalizer(build_default_rule_version())
        out = norm.normalize_sample(_canon("S-ZERO-RPM", rpm=0.0))
        self.assertTrue(math.isfinite(out.torque_per_rpm))
        self.assertTrue(all(math.isfinite(v) for v in out.raw_grad))


if __name__ == "__main__":
    unittest.main()
