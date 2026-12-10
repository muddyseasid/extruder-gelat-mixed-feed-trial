"""Bounded-memory screw torque gradient accumulator with norm clipping and version isolation."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Sequence

from extruder_gelat_accum.dieplate_shard_sum.facade import (
    merge_shard_envelopes,
    retract_shard_envelope,
)
from extruder_gelat_accum.dieplate_shard_sum.schemas import (
    GRAD_DIM,
    CompensationPair,
    ShardGradientEnvelope,
)
from extruder_gelat_accum.extrude_ver_ledger.schemas import ExtrudeRuleVersion
from extruder_gelat_accum.screw_torque_accum.schemas import (
    AccumulatorSnapshot,
    TorqueStepUpdate,
)


def clip_gradient_l2(
    grad: Sequence[float],
    max_norm: float,
) -> tuple[tuple[float, ...], float, bool]:
    """Clip a gradient vector to an L2 norm ceiling without modifying direction."""
    if max_norm <= 0.0:
        raise ValueError("max_norm must be strictly positive")
    sq_sum = math.fsum(float(v) * float(v) for v in grad)
    norm = math.sqrt(max(0.0, sq_sum))
    if not math.isfinite(norm) or norm == 0.0:
        return tuple(0.0 for _ in grad), 0.0, False
    if norm <= max_norm:
        return tuple(float(v) for v in grad), norm, False
    scale = max_norm / norm
    return tuple(float(v) * scale for v in grad), norm, True


@dataclass
class _VersionSlot:
    """Isolated per-version staging and parameter state (bounded O(1) memory)."""

    rule: ExtrudeRuleVersion
    step_count: int
    staged: ShardGradientEnvelope
    params: list[float]


def _empty_envelope(version_id: str) -> ShardGradientEnvelope:
    return ShardGradientEnvelope(
        shard_id=f"ACCUM-{version_id}",
        version_id=version_id,
        active_count=0,
        weight_pair=CompensationPair(0.0, 0.0),
        grad_pairs=tuple(CompensationPair(0.0, 0.0) for _ in range(GRAD_DIM)),
    )


def _step_digest(
    version_id: str,
    step_index: int,
    active_samples: int,
    applied_delta: Sequence[float],
) -> str:
    body = "|".join(
        [
            version_id,
            str(step_index),
            str(active_samples),
            *(f"{val:.12f}" for val in applied_delta),
        ]
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


class ScrewTorqueAccumulator:
    """Accumulates micro-batch shard envelopes and isolates state across rule versions."""

    def __init__(
        self,
        rule: ExtrudeRuleVersion,
        base_lr: float = 0.08,
    ) -> None:
        rule.validate()
        if base_lr <= 0.0:
            raise ValueError("base_lr must be strictly positive")
        self._base_lr = float(base_lr)
        self._slots: dict[str, _VersionSlot] = {}
        self._active_version_id: str = rule.version_id
        self._slots[rule.version_id] = _VersionSlot(
            rule=rule,
            step_count=0,
            staged=_empty_envelope(rule.version_id),
            params=[0.0] * GRAD_DIM,
        )

    @property
    def active_rule(self) -> ExtrudeRuleVersion:
        return self._slots[self._active_version_id].rule

    def switch_rule(self, rule: ExtrudeRuleVersion, reset_staged: bool = True) -> None:
        """Activate a rule version while isolating any prior version's staged buffers."""
        rule.validate()
        prev_slot = self._slots[self._active_version_id]
        if reset_staged:
            # Clear pending micro-batch buffer on the outgoing version so stale
            # partial lots never bleed across a rollback or rule upgrade.
            prev_slot.staged = _empty_envelope(prev_slot.rule.version_id)
        if rule.version_id not in self._slots:
            self._slots[rule.version_id] = _VersionSlot(
                rule=rule,
                step_count=0,
                staged=_empty_envelope(rule.version_id),
                params=[0.0] * GRAD_DIM,
            )
        else:
            slot = self._slots[rule.version_id]
            slot.rule = rule
            if reset_staged:
                slot.staged = _empty_envelope(rule.version_id)
        self._active_version_id = rule.version_id

    def accumulate_envelope(self, envelope: ShardGradientEnvelope) -> ShardGradientEnvelope:
        """Merge a micro-batch shard envelope into the active version's staged buffer."""
        slot = self._slots[self._active_version_id]
        if envelope.version_id != slot.rule.version_id:
            raise ValueError(
                f"Version isolation violation: envelope={envelope.version_id}, "
                f"active={slot.rule.version_id}"
            )
        if envelope.is_empty:
            return slot.staged
        slot.staged = merge_shard_envelopes(
            (slot.staged, envelope),
            target_shard_id=f"ACCUM-{slot.rule.version_id}",
            version_id=slot.rule.version_id,
        )
        return slot.staged

    def retract_envelope(self, envelope: ShardGradientEnvelope) -> ShardGradientEnvelope:
        """Subtract a retracted late-lot envelope from its owning version's staged buffer."""
        slot = self._slots.get(envelope.version_id)
        if slot is None:
            raise KeyError(f"Unknown rule version slot: {envelope.version_id}")
        slot.staged = retract_shard_envelope(slot.staged, envelope)
        return slot.staged

    def finalize_step(self, clear_staged: bool = True) -> TorqueStepUpdate:
        """Compute clipped, decay-scheduled control delta from staged micro-batches."""
        slot = self._slots[self._active_version_id]
        staged = slot.staged
        raw_mean = staged.mean_gradient()
        clipped, norm_before, was_clipped = clip_gradient_l2(
            raw_mean,
            max_norm=slot.rule.torque_clip_norm,
        )
        decay_mult = slot.rule.decay_factor ** slot.step_count
        effective_lr = self._base_lr * decay_mult

        if staged.is_empty:
            applied = tuple(0.0 for _ in range(GRAD_DIM))
        else:
            applied = tuple(-effective_lr * val for val in clipped)
            for idx in range(GRAD_DIM):
                slot.params[idx] += applied[idx]
            slot.step_count += 1

        digest = _step_digest(
            version_id=slot.rule.version_id,
            step_index=slot.step_count,
            active_samples=staged.active_count,
            applied_delta=applied,
        )
        update = TorqueStepUpdate(
            version_id=slot.rule.version_id,
            step_index=slot.step_count,
            active_samples=staged.active_count,
            total_weight=staged.weight_pair.value,
            raw_mean_grad=raw_mean,
            clipped_grad=clipped,
            applied_delta=applied,
            grad_norm_before_clip=norm_before,
            was_clipped=was_clipped,
            decay_multiplier=decay_mult,
            digest=digest,
        )
        if clear_staged:
            slot.staged = _empty_envelope(slot.rule.version_id)
        return update

    def snapshot(self) -> AccumulatorSnapshot:
        """Return bounded O(1) diagnostic state for the active rule version."""
        slot = self._slots[self._active_version_id]
        return AccumulatorSnapshot(
            version_id=slot.rule.version_id,
            version_seq=slot.rule.version_seq,
            step_count=slot.step_count,
            staged_samples=slot.staged.active_count,
            staged_weight_hi=slot.staged.weight_pair.hi,
            staged_weight_lo=slot.staged.weight_pair.lo,
            staged_mean_grad=slot.staged.mean_gradient(),
            cumulative_params=tuple(slot.params),
            isolated_versions=tuple(sorted(self._slots.keys())),
        )
