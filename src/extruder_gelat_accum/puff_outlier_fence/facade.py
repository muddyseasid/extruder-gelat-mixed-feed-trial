"""Puffing blowout/clogged die isolation and overflow-safe shifted-max weighting."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from extruder_gelat_accum.extrude_ver_ledger.schemas import ExtrudeRuleVersion
from extruder_gelat_accum.puff_outlier_fence.schemas import (
    DieWeightDistribution,
    FencedDieSample,
    OutlierFenceReport,
    ShiftedPartitionState,
)
from extruder_gelat_accum.starch_moisture_norm.schemas import NormalizedDieSample

_EXP_UNDERFLOW_FLOOR = -700.0


def stable_logistic_weight(margin: float) -> float:
    """Compute 1 / (1 + exp(-margin)) without overflow for arbitrarily large margins."""
    if not math.isfinite(margin):
        return 0.0
    if margin >= 0.0:
        if margin > 700.0:
            return 1.0
        z = math.exp(-margin)
        return 1.0 / (1.0 + z)
    if margin < -700.0:
        return 0.0
    z = math.exp(margin)
    return z / (1.0 + z)


def compute_shifted_weights(
    keys: Sequence[str],
    logits: Sequence[float],
    temperature: float = 1.0,
) -> DieWeightDistribution:
    """Compute normalized exponential weights safely across extreme logit magnitudes."""
    if len(keys) != len(logits):
        raise ValueError("keys and logits must have equal length")
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")
    if not keys:
        return DieWeightDistribution(
            keys=(),
            weights=(),
            max_logit=0.0,
            partition_sum=0.0,
        )
    scaled = [float(val) / temperature for val in logits]
    max_logit = max(scaled)
    shifted_exps: list[float] = []
    for val in scaled:
        diff = val - max_logit
        if diff < _EXP_UNDERFLOW_FLOOR:
            shifted_exps.append(0.0)
        else:
            shifted_exps.append(math.exp(diff))
    denom = math.fsum(shifted_exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / float(len(keys))
        weights = tuple(uniform for _ in keys)
        return DieWeightDistribution(
            keys=tuple(keys),
            weights=weights,
            max_logit=max_logit,
            partition_sum=1.0,
        )
    weights = tuple(e / denom for e in shifted_exps)
    return DieWeightDistribution(
        keys=tuple(keys),
        weights=weights,
        max_logit=max_logit,
        partition_sum=denom,
    )


def merge_partition_states(
    left: ShiftedPartitionState,
    right: ShiftedPartitionState,
) -> ShiftedPartitionState:
    """Associatively merge two shifted-max exponential partition states."""
    if left.is_empty:
        return right
    if right.is_empty:
        return left
    peak = max(left.max_logit, right.max_logit)
    l_diff = left.max_logit - peak
    r_diff = right.max_logit - peak
    scale_l = 0.0 if l_diff < _EXP_UNDERFLOW_FLOOR else math.exp(l_diff)
    scale_r = 0.0 if r_diff < _EXP_UNDERFLOW_FLOOR else math.exp(r_diff)
    return ShiftedPartitionState(
        count=left.count + right.count,
        max_logit=peak,
        sum_exp=left.sum_exp * scale_l + right.sum_exp * scale_r,
    )


class PuffOutlierFence:
    """Detects die-hole puffing blowouts and assigns bounded per-sample reliability."""

    def __init__(self, rule: ExtrudeRuleVersion) -> None:
        rule.validate()
        self._rule = rule

    @property
    def rule(self) -> ExtrudeRuleVersion:
        return self._rule

    def evaluate_sample(self, sample: NormalizedDieSample) -> FencedDieSample:
        """Score a normalized die reading for blowout/clog drift under the active rule."""
        drift = math.hypot(sample.gelat_z, sample.moisture_z, 0.8 * sample.pressure_z)
        limit = self._rule.outlier_z_limit
        is_quarantined = (not math.isfinite(drift)) or (drift > limit)

        reason = ""
        if is_quarantined:
            if abs(sample.pressure_z) >= abs(sample.gelat_z):
                reason = "die_pressure_blowout"
            elif sample.gelat_z > 0.0:
                reason = "over_gelatinized_paste"
            else:
                reason = "under_puffed_starch"

        # Stability logit is higher when drift is well below the limit.
        margin = (limit - drift) / self._rule.softmax_temp
        weight = 0.0 if is_quarantined else stable_logistic_weight(margin)

        return FencedDieSample(
            canonical_key=sample.canonical_key,
            sample_id=sample.sample_id,
            die_zone=sample.die_zone,
            hole_id=sample.hole_id,
            version_id=self._rule.version_id,
            drift_score=drift,
            stability_logit=-drift,
            reliability_weight=weight,
            is_quarantined=is_quarantined,
            quarantine_reason=reason,
            raw_grad=sample.raw_grad,
        )

    def fence_batch(self, samples: Iterable[NormalizedDieSample]) -> OutlierFenceReport:
        """Partition normalized readings into accepted and quarantined sets."""
        accepted: list[FencedDieSample] = []
        quarantined: list[FencedDieSample] = []
        quarantined_holes: set[str] = set()

        for sample in samples:
            fenced = self.evaluate_sample(sample)
            if fenced.is_quarantined:
                quarantined.append(fenced)
                quarantined_holes.add(f"{fenced.die_zone}#{fenced.hole_id:03d}")
            else:
                accepted.append(fenced)

        keys = [s.canonical_key for s in accepted]
        logits = [s.stability_logit for s in accepted]
        dist = compute_shifted_weights(
            keys=keys,
            logits=logits,
            temperature=self._rule.softmax_temp,
        )
        partition = ShiftedPartitionState(
            count=len(accepted),
            max_logit=dist.max_logit if accepted else 0.0,
            sum_exp=dist.partition_sum,
        )
        return OutlierFenceReport(
            version_id=self._rule.version_id,
            accepted=tuple(accepted),
            quarantined=tuple(quarantined),
            partition_state=partition,
            weight_distribution=dist,
            quarantined_holes=tuple(sorted(quarantined_holes)),
        )
