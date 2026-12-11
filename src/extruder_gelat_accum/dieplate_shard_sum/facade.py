"""Canonical-key binary-tree reduction and invertible late-lot retraction."""

from __future__ import annotations

import hashlib
from typing import Iterable, Sequence

from extruder_gelat_accum.dieplate_shard_sum.schemas import (
    GRAD_DIM,
    CompensationPair,
    DieplateReductionResult,
    ShardGradientEnvelope,
)
from extruder_gelat_accum.extrude_ver_ledger.schemas import ExtrudeRuleVersion
from extruder_gelat_accum.puff_outlier_fence.schemas import FencedDieSample


def _two_sum(a: float, b: float) -> tuple[float, float]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def dd_add(left: CompensationPair, right: CompensationPair) -> CompensationPair:
    """Add two error-free floating-point pairs preserving low-order rounding carry."""
    s, e = _two_sum(left.hi, right.hi)
    t, f = _two_sum(left.lo, right.lo)
    e += t
    s, e = _two_sum(s, e)
    e += f
    hi, lo = _two_sum(s, e)
    return CompensationPair(hi=hi, lo=lo)


def dd_sub(left: CompensationPair, right: CompensationPair) -> CompensationPair:
    """Subtract right pair from left pair for invertible late-lot retraction."""
    return dd_add(left, CompensationPair(hi=-right.hi, lo=-right.lo))


def _zero_grad_pairs(dim: int = GRAD_DIM) -> tuple[CompensationPair, ...]:
    return tuple(CompensationPair(0.0, 0.0) for _ in range(dim))


def canonical_tree_reduce_pairs(
    keyed_pairs: Sequence[tuple[str, CompensationPair]],
) -> CompensationPair:
    """Sort leaves by canonical key and fold via a balanced binary reduction tree."""
    if not keyed_pairs:
        return CompensationPair(0.0, 0.0)
    ordered = [pair for _, pair in sorted(keyed_pairs, key=lambda item: item[0])]
    level = ordered
    while len(level) > 1:
        next_level: list[CompensationPair] = []
        idx = 0
        total = len(level)
        while idx < total:
            if idx + 1 < total:
                next_level.append(dd_add(level[idx], level[idx + 1]))
            else:
                next_level.append(level[idx])
            idx += 2
        level = next_level
    return level[0]


def merge_shard_envelopes(
    envelopes: Iterable[ShardGradientEnvelope],
    target_shard_id: str = "MERGED",
    version_id: str = "",
) -> ShardGradientEnvelope:
    """Associatively merge shard gradient envelopes using binary-tree pair reduction."""
    non_empty = [env for env in envelopes if env.active_count > 0]
    if not non_empty:
        return ShardGradientEnvelope(
            shard_id=target_shard_id,
            version_id=version_id,
            active_count=0,
            weight_pair=CompensationPair(0.0, 0.0),
            grad_pairs=_zero_grad_pairs(GRAD_DIM),
        )
    resolved_ver = version_id or non_empty[0].version_id
    for env in non_empty:
        if env.version_id != resolved_ver:
            raise ValueError(
                f"Cannot merge envelopes across rule versions: "
                f"{env.version_id} != {resolved_ver}"
            )
    ordered = sorted(
        non_empty,
        key=lambda env: (env.min_canonical_key, env.shard_id),
    )
    weight_leaves = [
        (f"{idx:08d}|{env.min_canonical_key}|{env.shard_id}", env.weight_pair)
        for idx, env in enumerate(ordered)
    ]
    total_weight = canonical_tree_reduce_pairs(weight_leaves)
    dim = len(ordered[0].grad_pairs)
    merged_grads = tuple(
        canonical_tree_reduce_pairs(
            [
                (f"{idx:08d}|{env.min_canonical_key}|{env.shard_id}", env.grad_pairs[k])
                for idx, env in enumerate(ordered)
            ]
        )
        for k in range(dim)
    )
    total_active = sum(env.active_count for env in ordered)
    min_key = min(env.min_canonical_key for env in ordered if env.min_canonical_key)
    max_key = max(env.max_canonical_key for env in ordered if env.max_canonical_key)
    return ShardGradientEnvelope(
        shard_id=target_shard_id,
        version_id=resolved_ver,
        active_count=total_active,
        weight_pair=total_weight,
        grad_pairs=merged_grads,
        min_canonical_key=min_key,
        max_canonical_key=max_key,
    )


def retract_shard_envelope(
    base: ShardGradientEnvelope,
    retracted: ShardGradientEnvelope,
) -> ShardGradientEnvelope:
    """Subtract a retracted late lot envelope cleanly from an accumulated envelope."""
    if base.version_id and retracted.version_id and base.version_id != retracted.version_id:
        raise ValueError(
            f"Retraction version mismatch: {base.version_id} != {retracted.version_id}"
        )
    new_count = max(0, base.active_count - retracted.active_count)
    new_weight = dd_sub(base.weight_pair, retracted.weight_pair)
    if new_count == 0 or new_weight.value <= 1e-15:
        return ShardGradientEnvelope(
            shard_id=base.shard_id,
            version_id=base.version_id,
            active_count=0,
            weight_pair=CompensationPair(0.0, 0.0),
            grad_pairs=_zero_grad_pairs(len(base.grad_pairs)),
        )
    new_grads = tuple(
        dd_sub(b_pair, r_pair)
        for b_pair, r_pair in zip(base.grad_pairs, retracted.grad_pairs)
    )
    return ShardGradientEnvelope(
        shard_id=base.shard_id,
        version_id=base.version_id,
        active_count=new_count,
        weight_pair=new_weight,
        grad_pairs=new_grads,
        min_canonical_key=base.min_canonical_key,
        max_canonical_key=base.max_canonical_key,
    )


def envelope_digest(env: ShardGradientEnvelope) -> str:
    """Stable 16-hex-char digest of an envelope's weights and mean gradient."""
    payload = "|".join(
        [
            env.version_id,
            str(env.active_count),
            f"{env.weight_pair.value:.12f}",
            *(f"{val:.12f}" for val in env.mean_gradient()),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _envelope_digest(env: ShardGradientEnvelope) -> str:
    return envelope_digest(env)


class DieplateShardReducer:
    """Reduces fenced die-plate samples by zone shard with canonical binary trees."""

    def __init__(self, rule: ExtrudeRuleVersion) -> None:
        rule.validate()
        self._rule = rule

    def reduce_shard(
        self,
        shard_id: str,
        samples: Iterable[FencedDieSample],
    ) -> ShardGradientEnvelope:
        """Reduce all accepted, positive-weight samples in one shard."""
        active = [
            s for s in samples
            if (not s.is_quarantined) and s.reliability_weight > 0.0
        ]
        if not active:
            return ShardGradientEnvelope(
                shard_id=shard_id,
                version_id=self._rule.version_id,
                active_count=0,
                weight_pair=CompensationPair(0.0, 0.0),
                grad_pairs=_zero_grad_pairs(GRAD_DIM),
            )
        active.sort(key=lambda item: item.canonical_key)
        weight_leaves = [
            (s.canonical_key, CompensationPair(s.reliability_weight, 0.0))
            for s in active
        ]
        total_weight = canonical_tree_reduce_pairs(weight_leaves)
        grad_pairs = tuple(
            canonical_tree_reduce_pairs(
                [
                    (
                        s.canonical_key,
                        CompensationPair(s.reliability_weight * s.raw_grad[k], 0.0),
                    )
                    for s in active
                ]
            )
            for k in range(GRAD_DIM)
        )
        return ShardGradientEnvelope(
            shard_id=shard_id,
            version_id=self._rule.version_id,
            active_count=len(active),
            weight_pair=total_weight,
            grad_pairs=grad_pairs,
            min_canonical_key=active[0].canonical_key,
            max_canonical_key=active[-1].canonical_key,
        )

    def reduce_by_die_zone(
        self,
        samples: Iterable[FencedDieSample],
    ) -> DieplateReductionResult:
        """Partition samples by die zone, reduce each shard, and merge deterministically."""
        grouped: dict[str, list[FencedDieSample]] = {}
        for sample in samples:
            if sample.is_quarantined or sample.reliability_weight <= 0.0:
                continue
            grouped.setdefault(sample.die_zone, []).append(sample)

        shard_envelopes = {
            zone: self.reduce_shard(zone, grouped[zone])
            for zone in sorted(grouped.keys())
        }
        merged = merge_shard_envelopes(
            shard_envelopes.values(),
            target_shard_id="DIEPLATE-ALL",
            version_id=self._rule.version_id,
        )
        return DieplateReductionResult(
            version_id=self._rule.version_id,
            merged_envelope=merged,
            shard_envelopes=shard_envelopes,
            digest=_envelope_digest(merged),
        )
