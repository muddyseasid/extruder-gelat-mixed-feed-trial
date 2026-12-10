"""Unit tests for barrel_lot_intake causal watermark gating and mask isolation."""

from __future__ import annotations

import math
import unittest

from extruder_gelat_accum.barrel_lot_intake import (
    BarrelLotIntakeGate,
    IntakePolicy,
    RawBarrelSample,
    build_canonical_key,
    parse_raw_sample,
)


def _sample(
    sample_id: str,
    event_ts_ms: int = 10_000,
    die_zone: str = "DZ-A",
    hole_id: int = 1,
    gelat: float = 84.5,
    op_mode: str = "ACTIVE",
    is_valid: bool = True,
    torque: float = 410.0,
) -> RawBarrelSample:
    return RawBarrelSample(
        sample_id=sample_id,
        lot_id="LOT-T1",
        barrel_zone="BZ-COOK",
        die_zone=die_zone,
        hole_id=hole_id,
        event_ts_ms=event_ts_ms,
        ingest_ts_ms=event_ts_ms + 25,
        gelatinization_pct=gelat,
        steam_moisture_pct=26.2,
        die_pressure_mpa=3.8,
        screw_torque_nm=torque,
        screw_rpm=280.0,
        op_mode=op_mode,
        is_valid=is_valid,
    )


class TestBarrelLotIntake(unittest.TestCase):
    def test_causal_watermark_rejects_future_samples(self) -> None:
        gate = BarrelLotIntakeGate(IntakePolicy(watermark_ts_ms=10_000, max_lateness_ms=5_000))
        rows = [
            _sample("S-PAST", event_ts_ms=9_500),
            _sample("S-BOUNDARY", event_ts_ms=10_000),
            _sample("S-FUTURE", event_ts_ms=10_001),
        ]
        res = gate.ingest("LOT-W1", rows)
        self.assertEqual(res.active_count, 2)
        self.assertEqual(res.future_rejected_ids, ("S-FUTURE",))

    def test_idle_purge_pad_and_invalid_masks_isolated(self) -> None:
        gate = BarrelLotIntakeGate(IntakePolicy(watermark_ts_ms=10_000))
        rows = [
            _sample("S-OK", op_mode="ACTIVE"),
            _sample("S-IDLE", op_mode="IDLE"),
            _sample("S-PURGE", op_mode="PURGE"),
            _sample("S-PAD", op_mode="PAD"),
            _sample("S-INV", is_valid=False),
        ]
        res = gate.ingest("LOT-M1", rows)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.active_samples[0].sample_id, "S-OK")
        self.assertEqual(res.masked_count, 4)

    def test_sentinel_nan_inf_and_negative_torque_masked(self) -> None:
        gate = BarrelLotIntakeGate(IntakePolicy(watermark_ts_ms=10_000, sentinel_floor=-900.0))
        rows = [
            _sample("S-NAN", gelat=math.nan),
            _sample("S-INF", gelat=math.inf),
            _sample("S-SENT", gelat=-999.0),
            _sample("S-NEG-T", torque=-12.0),
            _sample("S-GOOD", gelat=85.1),
        ]
        res = gate.ingest("LOT-S1", rows)
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.masked_count, 4)

    def test_canonical_ordering_is_permutation_invariant(self) -> None:
        gate = BarrelLotIntakeGate(IntakePolicy(watermark_ts_ms=20_000))
        rows = [
            _sample("S-3", event_ts_ms=12_000, die_zone="DZ-B", hole_id=3),
            _sample("S-1", event_ts_ms=11_000, die_zone="DZ-A", hole_id=2),
            _sample("S-2", event_ts_ms=11_000, die_zone="DZ-A", hole_id=1),
        ]
        r_fwd = gate.ingest("LOT-P", rows)
        r_rev = gate.ingest("LOT-P", list(reversed(rows)))
        self.assertEqual(
            [s.canonical_key for s in r_fwd.active_samples],
            [s.canonical_key for s in r_rev.active_samples],
        )
        self.assertEqual([s.sample_id for s in r_fwd.active_samples], ["S-2", "S-1", "S-3"])

    def test_late_samples_flagged_and_duplicates_dropped(self) -> None:
        gate = BarrelLotIntakeGate(IntakePolicy(watermark_ts_ms=20_000, max_lateness_ms=2_000))
        rows = [
            _sample("S-LATE", event_ts_ms=15_000),
            _sample("S-LATE", event_ts_ms=15_000),
            _sample("S-ONTIME", event_ts_ms=19_500),
        ]
        res = gate.ingest("LOT-L", rows)
        self.assertEqual(res.active_count, 2)
        self.assertEqual(res.late_flagged_ids, ("S-LATE",))
        self.assertEqual(res.duplicate_dropped_ids, ("S-LATE",))

    def test_parse_raw_sample_and_canonical_key_format(self) -> None:
        parsed = parse_raw_sample(
            {
                "sample_id": "X-1",
                "event_ts_ms": 500,
                "gelatinization_pct": 85.0,
                "steam_moisture_pct": 26.0,
                "die_zone": "dz-inner",
                "hole_id": 7,
            },
            default_lot_id="LOT-JSON",
        )
        self.assertEqual(parsed.lot_id, "LOT-JSON")
        key = build_canonical_key(500, "dz-inner", 7, "X-1")
        self.assertEqual(key, "0000000000000500|DZ-INNER|0007|X-1")

    def test_invalid_policy_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            BarrelLotIntakeGate(IntakePolicy(watermark_ts_ms=-1))
        with self.assertRaises(ValueError):
            BarrelLotIntakeGate(IntakePolicy(watermark_ts_ms=100, max_lateness_ms=-5))


if __name__ == "__main__":
    unittest.main()
