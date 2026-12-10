"""Shifted-center normalization and associative moment reduction for extruder zones."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from extruder_gelat_accum.barrel_lot_intake.schemas import CanonicalBarrelSample
from extruder_gelat_accum.extrude_ver_ledger.schemas import ExtrudeRuleVersion
from extruder_gelat_accum.starch_moisture_norm.schemas import (
    NormalizedDieSample,
    NormBatchOutput,
    ZoneMomentState,
)

_VARIANCE_EPS = 1e-12
_RPM_FLOOR = 1.0
_PRESSURE_REF_MPA = 3.8
_PRESSURE_SCALE_MPA = 0.85


def _two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _dd_add(a_hi: float, a_lo: float, b_hi: float, b_lo: float) -> tuple[float, float]:
    s, e = _two_sum(a_hi, b_hi)
    e += a_lo + b_lo
    hi, lo = _two_sum(s, e)
    return hi, lo


def _dd_mul_scalar(a_hi: float, a_lo: float, scalar: float) -> tuple[float, float]:
    p_hi = a_hi * scalar
    p_lo = a_lo * scalar
    return _two_sum(p_hi, p_lo)


def accumulate_zone_moments(
    zone_id: str,
    values: Sequence[float],
    anchor: float | None = None,
) -> ZoneMomentState:
    """Compute shifted-center sum_dx and sum_dx2 without large-offset cancellation."""
    if not values:
        return ZoneMomentState(
            zone_id=zone_id,
            count=0,
            anchor=0.0 if anchor is None else anchor,
            sum_dx_hi=0.0,
            sum_dx_lo=0.0,
            sum_dx2_hi=0.0,
            sum_dx2_lo=0.0,
        )
    ref = float(values[0]) if anchor is None else float(anchor)
    sx_hi, sx_lo = 0.0, 0.0
    sx2_hi, sx2_lo = 0.0, 0.0
    for val in values:
        dx = float(val) - ref
        sx_hi, sx_lo = _dd_add(sx_hi, sx_lo, dx, 0.0)
        sx2_hi, sx2_lo = _dd_add(sx2_hi, sx2_lo, dx * dx, 0.0)
    return ZoneMomentState(
        zone_id=zone_id,
        count=len(values),
        anchor=ref,
        sum_dx_hi=sx_hi,
        sum_dx_lo=sx_lo,
        sum_dx2_hi=sx2_hi,
        sum_dx2_lo=sx2_lo,
    )


def merge_zone_moments(
    left: ZoneMomentState,
    right: ZoneMomentState,
) -> ZoneMomentState:
    """Associatively merge two shifted-center moment states onto a shared anchor."""
    if left.is_empty:
        return right
    if right.is_empty:
        return left
    anchor = left.anchor
    shift = right.anchor - anchor
    # Re-center right moments from right.anchor to left.anchor:
    # sum(x - a) = sum(x - b) + n_r * (b - a)
    # sum((x - a)^2) = sum((x - b)^2) + 2*(b - a)*sum(x - b) + n_r*(b - a)^2
    n_r = float(right.count)
    shift_term_hi, shift_term_lo = _two_sum(n_r * shift, 0.0)
    r_dx_hi, r_dx_lo = _dd_add(right.sum_dx_hi, right.sum_dx_lo, shift_term_hi, shift_term_lo)

    cross_hi, cross_lo = _dd_mul_scalar(right.sum_dx_hi, right.sum_dx_lo, 2.0 * shift)
    quad_hi, quad_lo = _two_sum(n_r * shift * shift, 0.0)
    r_dx2_hi, r_dx2_lo = _dd_add(right.sum_dx2_hi, right.sum_dx2_lo, cross_hi, cross_lo)
    r_dx2_hi, r_dx2_lo = _dd_add(r_dx2_hi, r_dx2_lo, quad_hi, quad_lo)

    sx_hi, sx_lo = _dd_add(left.sum_dx_hi, left.sum_dx_lo, r_dx_hi, r_dx_lo)
    sx2_hi, sx2_lo = _dd_add(left.sum_dx2_hi, left.sum_dx2_lo, r_dx2_hi, r_dx2_lo)
    return ZoneMomentState(
        zone_id=left.zone_id,
        count=left.count + right.count,
        anchor=anchor,
        sum_dx_hi=sx_hi,
        sum_dx_lo=sx_lo,
        sum_dx2_hi=sx2_hi,
        sum_dx2_lo=sx2_lo,
    )


def safe_standardize(value: float, center: float, scale: float, eps: float = _VARIANCE_EPS) -> float:
    """Standardize a measurement with zero-variance and non-finite guards."""
    if not math.isfinite(value) or not math.isfinite(center) or not math.isfinite(scale):
        return 0.0
    if abs(scale) <= eps:
        return 0.0
    return (value - center) / scale


class StarchMoistureNormalizer:
    """Normalizes canonical barrel readings under the active conditioning rule version."""

    def __init__(self, rule: ExtrudeRuleVersion) -> None:
        rule.validate()
        self._rule = rule

    @property
    def rule(self) -> ExtrudeRuleVersion:
        return self._rule

    def normalize_sample(self, sample: CanonicalBarrelSample) -> NormalizedDieSample:
        """Compute rule-anchored z-scores and per-sample screw-torque gradient vector."""
        gelat_z = safe_standardize(
            sample.gelatinization_pct,
            self._rule.gelat_baseline,
            self._rule.gelat_scale,
        )
        moisture_z = safe_standardize(
            sample.steam_moisture_pct,
            self._rule.moisture_baseline,
            self._rule.moisture_scale,
        )
        pressure_z = safe_standardize(
            sample.die_pressure_mpa,
            _PRESSURE_REF_MPA,
            _PRESSURE_SCALE_MPA,
        )
        effective_rpm = max(_RPM_FLOOR, sample.screw_rpm)
        torque_per_rpm = sample.screw_torque_nm / effective_rpm

        # 4D screw/conditioning control gradient:
        # [feed_rate_grad, steam_valve_grad, screw_rpm_grad, die_temp_grad]
        g_feed = 0.45 * gelat_z - 0.25 * pressure_z + 0.12 * torque_per_rpm
        g_steam = 0.55 * moisture_z + 0.30 * gelat_z
        g_rpm = 0.35 * torque_per_rpm + 0.20 * pressure_z - 0.15 * moisture_z
        g_temp = 0.50 * gelat_z - 0.35 * moisture_z + 0.18 * pressure_z

        return NormalizedDieSample(
            canonical_key=sample.canonical_key,
            sample_id=sample.sample_id,
            die_zone=sample.die_zone,
            barrel_zone=sample.barrel_zone,
            hole_id=sample.hole_id,
            event_ts_ms=sample.event_ts_ms,
            version_id=self._rule.version_id,
            gelat_z=gelat_z,
            moisture_z=moisture_z,
            pressure_z=pressure_z,
            torque_per_rpm=torque_per_rpm,
            raw_grad=(g_feed, g_steam, g_rpm, g_temp),
        )

    def normalize_batch(
        self,
        samples: Iterable[CanonicalBarrelSample],
        expected_zones: Sequence[str] = (),
    ) -> NormBatchOutput:
        """Normalize a batch of canonical samples and build per-zone moment states."""
        sample_list = list(samples)
        normalized = tuple(self.normalize_sample(s) for s in sample_list)

        gelat_by_zone: dict[str, list[float]] = {}
        moist_by_zone: dict[str, list[float]] = {}
        for s in sample_list:
            gelat_by_zone.setdefault(s.die_zone, []).append(s.gelatinization_pct)
            moist_by_zone.setdefault(s.die_zone, []).append(s.steam_moisture_pct)

        all_zones = sorted(set(gelat_by_zone.keys()) | set(z.upper() for z in expected_zones))
        gelat_moments: dict[str, ZoneMomentState] = {}
        moisture_moments: dict[str, ZoneMomentState] = {}
        empty_zones: list[str] = []

        for zone in all_zones:
            g_vals = gelat_by_zone.get(zone, [])
            m_vals = moist_by_zone.get(zone, [])
            gelat_moments[zone] = accumulate_zone_moments(
                zone, g_vals, anchor=self._rule.gelat_baseline
            )
            moisture_moments[zone] = accumulate_zone_moments(
                zone, m_vals, anchor=self._rule.moisture_baseline
            )
            if not g_vals:
                empty_zones.append(zone)

        return NormBatchOutput(
            version_id=self._rule.version_id,
            samples=normalized,
            gelat_moments=gelat_moments,
            moisture_moments=moisture_moments,
            empty_zones=tuple(empty_zones),
        )
