"""Puffing blowout outlier isolation and overflow-safe shifted-max die weighting."""

from extruder_gelat_accum.puff_outlier_fence.facade import (
    PuffOutlierFence,
    compute_shifted_weights,
    merge_partition_states,
    stable_logistic_weight,
)
from extruder_gelat_accum.puff_outlier_fence.schemas import (
    DieWeightDistribution,
    FencedDieSample,
    OutlierFenceReport,
    ShiftedPartitionState,
)

__all__ = [
    "DieWeightDistribution",
    "FencedDieSample",
    "OutlierFenceReport",
    "PuffOutlierFence",
    "ShiftedPartitionState",
    "compute_shifted_weights",
    "merge_partition_states",
    "stable_logistic_weight",
]
