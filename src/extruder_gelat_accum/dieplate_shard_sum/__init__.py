"""Canonical-key binary-tree shard reduction with error-free pair compensation."""

from extruder_gelat_accum.dieplate_shard_sum.facade import (
    DieplateShardReducer,
    canonical_tree_reduce_pairs,
    dd_add,
    dd_sub,
    envelope_digest,
    merge_shard_envelopes,
    retract_shard_envelope,
)
from extruder_gelat_accum.dieplate_shard_sum.schemas import (
    CompensationPair,
    DieplateReductionResult,
    ShardGradientEnvelope,
)

__all__ = [
    "CompensationPair",
    "DieplateReductionResult",
    "DieplateShardReducer",
    "ShardGradientEnvelope",
    "canonical_tree_reduce_pairs",
    "dd_add",
    "dd_sub",
    "envelope_digest",
    "merge_shard_envelopes",
    "retract_shard_envelope",
]
