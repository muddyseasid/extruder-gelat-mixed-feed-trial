"""End-to-end orchestration pipeline for extruder starch gelatinization micro-batch alignment."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from extruder_gelat_accum.barrel_lot_intake import (
    BarrelLotIntakeGate,
    CanonicalBarrelSample,
    IntakePolicy,
    RawBarrelSample,
    parse_raw_sample,
)
from extruder_gelat_accum.dieplate_shard_sum import (
    CompensationPair,
    DieplateShardReducer,
    ShardGradientEnvelope,
    envelope_digest,
    merge_shard_envelopes,
)
from extruder_gelat_accum.extrude_ver_ledger import (
    ExtrudeRuleVersion,
    ExtrudeVersionLedger,
    LotCommitRecord,
)
from extruder_gelat_accum.feed_species import SpeciesCalibrator
from extruder_gelat_accum.changeover_arbiter import (
    ChangeoverArbiter,
    ChangeoverCandidate,
    ChangeoverDecision,
)
from extruder_gelat_accum.gelat_parity_probe import (
    GelatParityProbe,
    generate_synthetic_extruder_lot,
)
from extruder_gelat_accum.puff_outlier_fence import PuffOutlierFence
from extruder_gelat_accum.screw_torque_accum import ScrewTorqueAccumulator
from extruder_gelat_accum.shadow_recipe import ShadowEvaluation, ShadowRecipeEvaluator


@dataclass(frozen=True)
class SpeciesAlignment:
    """Per-species alignment result isolated from other species in the same lot."""

    species_id: str
    active_count: int
    quarantined_count: int
    weight_hi: float
    weight_lo: float
    mean_gradient: tuple[float, ...]
    digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "species_id": self.species_id,
            "active_count": self.active_count,
            "quarantined_count": self.quarantined_count,
            "weight_total": self.weight_hi + self.weight_lo,
            "mean_gradient": list(self.mean_gradient),
            "digest": self.digest,
        }


@dataclass(frozen=True)
class LotProcessSummary:
    """Structured result of ingesting, aligning, and committing one extruder lot."""

    lot_key: str
    version_id: str
    version_seq: int
    already_committed: bool
    watermark_ts_ms: int
    active_count: int
    masked_count: int
    quarantined_count: int
    future_rejected_count: int
    applied_delta: tuple[float, ...]
    digest: str
    snapshot_id: int | None
    species_alignments: tuple[SpeciesAlignment, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "lot_key": self.lot_key,
            "version_id": self.version_id,
            "version_seq": self.version_seq,
            "already_committed": self.already_committed,
            "watermark_ts_ms": self.watermark_ts_ms,
            "active_count": self.active_count,
            "masked_count": self.masked_count,
            "quarantined_count": self.quarantined_count,
            "future_rejected_count": self.future_rejected_count,
            "applied_delta": list(self.applied_delta),
            "digest": self.digest,
            "snapshot_id": self.snapshot_id,
            "species_alignments": [a.to_dict() for a in self.species_alignments],
        }


def _chosen_candidate(decision: ChangeoverDecision) -> ChangeoverCandidate:
    for candidate in decision.candidates:
        if candidate.strategy == decision.chosen_strategy:
            return candidate
    raise ValueError(f"chosen strategy {decision.chosen_strategy} not among candidates")


def _chosen_window_ms(decision: ChangeoverDecision) -> int:
    return _chosen_candidate(decision).window_ms


def _chosen_waste_segments(decision: ChangeoverDecision) -> int:
    return _chosen_candidate(decision).waste_segments


def _chosen_changeover_ms(decision: ChangeoverDecision) -> float:
    return _chosen_candidate(decision).changeover_ms


def _chosen_mix_risk(decision: ChangeoverDecision) -> float:
    return _chosen_candidate(decision).mix_risk


class ExtruderGelatPipeline:
    """Coordinates intake, normalization, outlier fencing, reduction, accumulation, and ledger."""

    def __init__(self, db_path: str = ":memory:", base_lr: float = 0.08) -> None:
        self._ledger = ExtrudeVersionLedger(db_path=db_path)
        active_rule = self._ledger.get_active_version()
        self._accum = ScrewTorqueAccumulator(active_rule, base_lr=base_lr)
        self._last_watermark_ts_ms = 0

    @property
    def ledger(self) -> ExtrudeVersionLedger:
        return self._ledger

    @property
    def accumulator(self) -> ScrewTorqueAccumulator:
        return self._accum

    def active_version(self) -> ExtrudeRuleVersion:
        return self._ledger.get_active_version()

    def _align_species(
        self,
        rule: ExtrudeRuleVersion,
        samples: Sequence[CanonicalBarrelSample],
    ) -> tuple[ShardGradientEnvelope, tuple[SpeciesAlignment, ...]]:
        """Align each species partition independently, then fold species envelopes.

        Each species is normalized, fenced, and reduced under its own resolved
        calibration, so gelatinization/moisture cross-talk between high-starch
        aquafeed and high-fiber livestock feed is structurally impossible. The
        resulting per-species envelopes carry a species-scoped shard id and are
        merged with the canonical-key binary tree only at the very end.
        """
        calibrator = SpeciesCalibrator(rule)
        partitions = calibrator.partition(samples)
        species_envelopes: list[ShardGradientEnvelope] = []
        alignments: list[SpeciesAlignment] = []

        for species_id, partition in partitions.items():
            norm_out = calibrator.normalize_species(species_id, partition.samples)
            fence = PuffOutlierFence(rule)
            fenced = fence.fence_batch(norm_out.samples)
            reducer = DieplateShardReducer(rule)
            merged = reducer.reduce_by_die_zone(fenced.accepted).merged_envelope
            # Re-tag the shard id with its species so cross-species merges never
            # collide on an identical canonical-key range.
            species_env = replace(
                merged,
                shard_id=f"SPECIES-{species_id}",
            )
            species_envelopes.append(species_env)
            alignments.append(
                SpeciesAlignment(
                    species_id=species_id,
                    active_count=species_env.active_count,
                    quarantined_count=fenced.quarantined_count,
                    weight_hi=species_env.weight_pair.hi,
                    weight_lo=species_env.weight_pair.lo,
                    mean_gradient=species_env.mean_gradient(),
                    digest=envelope_digest(species_env),
                )
            )

        if not species_envelopes:
            empty = DieplateShardReducer(rule).reduce_by_die_zone(())
            return empty.merged_envelope, ()
        if len(species_envelopes) == 1:
            return species_envelopes[0], tuple(alignments)
        combined = merge_shard_envelopes(
            species_envelopes,
            target_shard_id="LOT-SPECIES-MERGED",
            version_id=rule.version_id,
        )
        return combined, tuple(alignments)

    def process_lot(
        self,
        lot_key: str,
        samples: Sequence[RawBarrelSample],
        watermark_ts_ms: int,
        finalize: bool = True,
        expected_version_seq: int | None = None,
    ) -> LotProcessSummary:
        """Run the full 7-stage alignment pipeline and commit idempotently to SQLite WAL."""
        rule = self._ledger.get_active_version()
        seq_guard = rule.version_seq if expected_version_seq is None else expected_version_seq
        if self._accum.active_rule.version_id != rule.version_id:
            self._accum.switch_rule(rule, reset_staged=True)

        gate = BarrelLotIntakeGate(IntakePolicy(watermark_ts_ms=watermark_ts_ms))
        intake = gate.ingest(lot_id=lot_key, samples=samples)

        merged, species_alignments = self._align_species(rule, intake.active_samples)
        quarantined_count = sum(a.quarantined_count for a in species_alignments)

        commit_record = LotCommitRecord(
            lot_key=lot_key,
            version_id=rule.version_id,
            watermark_ts_ms=watermark_ts_ms,
            active_count=merged.active_count,
            masked_count=intake.masked_count,
            quarantined_count=quarantined_count,
            future_rejected_count=intake.future_rejected_count,
            weight_hi=merged.weight_pair.hi,
            weight_lo=merged.weight_pair.lo,
            grad_pairs=tuple(p.as_tuple() for p in merged.grad_pairs),
            digest=envelope_digest(merged),
        )
        receipt = self._ledger.commit_lot(commit_record, expected_version_seq=seq_guard)
        self._last_watermark_ts_ms = max(self._last_watermark_ts_ms, watermark_ts_ms)

        if receipt.already_committed:
            snap = self._accum.snapshot()
            return LotProcessSummary(
                lot_key=receipt.record.lot_key,
                version_id=receipt.record.version_id,
                version_seq=rule.version_seq,
                already_committed=True,
                watermark_ts_ms=receipt.record.watermark_ts_ms,
                active_count=receipt.record.active_count,
                masked_count=receipt.record.masked_count,
                quarantined_count=receipt.record.quarantined_count,
                future_rejected_count=receipt.record.future_rejected_count,
                applied_delta=snap.staged_mean_grad,
                digest=receipt.record.digest,
                snapshot_id=None,
                species_alignments=(),
            )

        self._accum.accumulate_envelope(merged)
        snapshot_id: int | None = None
        if finalize:
            step = self._accum.finalize_step(clear_staged=True)
            snap_rec = self._ledger.record_snapshot(
                version_id=rule.version_id,
                step_count=step.step_index,
                weight_hi=merged.weight_pair.hi,
                weight_lo=merged.weight_pair.lo,
                accum_grad=step.clipped_grad,
                applied_delta=step.applied_delta,
                watermark_ts_ms=watermark_ts_ms,
                digest=step.digest,
            )
            snapshot_id = snap_rec.snapshot_id
            applied_delta = step.applied_delta
            out_digest = step.digest
        else:
            applied_delta = self._accum.snapshot().staged_mean_grad
            out_digest = envelope_digest(merged)

        return LotProcessSummary(
            lot_key=lot_key,
            version_id=rule.version_id,
            version_seq=rule.version_seq,
            already_committed=False,
            watermark_ts_ms=watermark_ts_ms,
            active_count=merged.active_count,
            masked_count=intake.masked_count,
            quarantined_count=quarantined_count,
            future_rejected_count=intake.future_rejected_count,
            applied_delta=applied_delta,
            digest=out_digest,
            snapshot_id=snapshot_id,
            species_alignments=species_alignments,
        )

    def process_lot_payload(self, payload: Mapping[str, object]) -> LotProcessSummary:
        """Parse an HTTP/JSON lot submission payload and run alignment."""
        lot_key = str(payload["lot_key"])
        watermark_ts_ms = int(payload["watermark_ts_ms"])
        finalize = bool(payload.get("finalize", True))
        raw_list = payload.get("samples", [])
        if not isinstance(raw_list, list):
            raise ValueError("samples must be a JSON array")
        samples = [parse_raw_sample(item, default_lot_id=lot_key) for item in raw_list]
        exp_seq_raw = payload.get("expected_version_seq")
        exp_seq = int(exp_seq_raw) if exp_seq_raw is not None else None
        return self.process_lot(
            lot_key=lot_key,
            samples=samples,
            watermark_ts_ms=watermark_ts_ms,
            finalize=finalize,
            expected_version_seq=exp_seq,
        )

    def retract_lot(self, lot_key: str) -> dict[str, object]:
        """Retract a previously committed lot and subtract its exact pair state."""
        receipt = self._ledger.retract_lot(lot_key)
        if receipt.retracted_now:
            rec = receipt.record
            env = ShardGradientEnvelope(
                shard_id=f"RETRACT-{rec.lot_key}",
                version_id=rec.version_id,
                active_count=rec.active_count,
                weight_pair=CompensationPair(rec.weight_hi, rec.weight_lo),
                grad_pairs=tuple(CompensationPair(hi, lo) for hi, lo in rec.grad_pairs),
            )
            if rec.version_id in self._accum.snapshot().isolated_versions:
                self._accum.retract_envelope(env)
        return {
            "lot_key": receipt.record.lot_key,
            "retracted_now": receipt.retracted_now,
            "status": receipt.record.status,
            "version_id": receipt.record.version_id,
        }

    def upgrade_version(
        self,
        rule: ExtrudeRuleVersion,
        expected_version_seq: int | None = None,
    ) -> ExtrudeRuleVersion:
        """Activate a new conditioning rule version and isolate stale staged buffers."""
        active = self._ledger.get_active_version()
        seq = active.version_seq if expected_version_seq is None else expected_version_seq
        created = self._ledger.register_and_activate_version(rule, expected_version_seq=seq)
        self._accum.switch_rule(created, reset_staged=True)
        return created

    def rollback_version(
        self,
        target_version_id: str,
        expected_version_seq: int | None = None,
    ) -> dict[str, object]:
        """Roll back to a prior conditioning rule version and isolate stale buffers."""
        active = self._ledger.get_active_version()
        seq = active.version_seq if expected_version_seq is None else expected_version_seq
        restored = self._ledger.rollback_to_version(
            target_version_id=target_version_id,
            expected_version_seq=seq,
        )
        self._accum.switch_rule(restored, reset_staged=True)
        return {
            "previous_version_id": active.version_id,
            "active_version": restored.to_dict(),
            "accumulator": self._accum.snapshot().to_dict(),
        }

    def ledger_state(self) -> dict[str, object]:
        """Return active rule version, version catalog, and accumulator snapshot."""
        return {
            "active_version": self._ledger.get_active_version().to_dict(),
            "versions": [v.to_dict() for v in self._ledger.list_versions()],
            "accumulator": self._accum.snapshot().to_dict(),
            "last_watermark_ts_ms": self._last_watermark_ts_ms,
            "shadow_version_id": self._ledger.get_shadow_version_id(),
        }

    def evaluate_shadow_recipe(
        self,
        trial_rule: ExtrudeRuleVersion,
        lot_key: str,
        samples: Sequence[RawBarrelSample],
        watermark_ts_ms: int,
    ) -> dict[str, object]:
        """Trial a recipe in an isolated shadow slot without touching production torque."""
        rule = self._ledger.get_active_version()
        gate = BarrelLotIntakeGate(IntakePolicy(watermark_ts_ms=watermark_ts_ms))
        intake = gate.ingest(lot_id=lot_key, samples=samples)

        calibrator = SpeciesCalibrator(trial_rule)
        envelopes: list[ShardGradientEnvelope] = []
        for species_id, partition in calibrator.partition(intake.active_samples).items():
            norm_out = calibrator.normalize_species(species_id, partition.samples)
            fenced = PuffOutlierFence(trial_rule).fence_batch(norm_out.samples)
            merged = DieplateShardReducer(trial_rule).reduce_by_die_zone(
                fenced.accepted
            ).merged_envelope
            envelopes.append(replace(merged, shard_id=f"SPECIES-{species_id}"))

        evaluator = ShadowRecipeEvaluator(self._accum)
        evaluation: ShadowEvaluation = evaluator.evaluate(trial_rule, tuple(envelopes))
        self._ledger.set_shadow_version(evaluation.shadow_version_id)
        return {
            "lot_key": lot_key,
            "watermark_ts_ms": watermark_ts_ms,
            "production_version_id": rule.version_id,
            "evaluation": evaluation.to_dict(),
            "production_step_count_after": self._accum.snapshot().step_count,
        }

    def arbitrate_changeover(
        self,
        lot_key: str,
        candidates: Sequence[ChangeoverCandidate] | None = None,
    ) -> dict[str, object]:
        """Arbitrate the changeover strategy, persist the ruling, and return it."""
        rule = self._ledger.get_active_version()
        arbiter = ChangeoverArbiter()
        ruling = (
            arbiter.arbitrate(candidates)
            if candidates is not None
            else arbiter.arbitrate_default()
        )
        record = self._ledger.record_changeover_decision(
            lot_key=lot_key,
            version_id=rule.version_id,
            strategy=ruling.chosen_strategy,
            window_ms=_chosen_window_ms(ruling),
            waste_segments=_chosen_waste_segments(ruling),
            changeover_ms=_chosen_changeover_ms(ruling),
            mix_risk=_chosen_mix_risk(ruling),
            rationale=ruling.rationale,
            evidence={
                "feasible": ruling.feasible,
                "scores": ruling.scores,
                "disqualifications": ruling.disqualifications,
                "candidates": [c.to_dict() for c in ruling.candidates],
            },
            digest=ruling.digest,
        )
        return {"decision": ruling.to_dict(), "record": record.to_dict()}

    def audit_report(self, recent_limit: int = 10) -> dict[str, object]:
        """Return full audit snapshot from the SQLite WAL ledger and accumulator."""
        return {
            "ledger": self._ledger.get_audit_snapshot(recent_limit=recent_limit).to_dict(),
            "accumulator": self._accum.snapshot().to_dict(),
        }

    def run_demo(self, count: int = 48, seed: int = 9908) -> dict[str, object]:
        """Execute an end-to-end synthetic aquafeed extruder lot demo + parity check."""
        wm = 1_735_000_000_000
        samples = generate_synthetic_extruder_lot(
            count=count,
            watermark_ts_ms=wm,
            seed=seed,
            include_noise=True,
            lot_id="LOT-DEMO-01",
        )
        summary = self.process_lot(
            lot_key="LOT-DEMO-01",
            samples=samples,
            watermark_ts_ms=wm,
            finalize=True,
        )
        probe = GelatParityProbe(rule=self.active_version())
        parity = probe.run_six_mode_parity(samples=samples, watermark_ts_ms=wm, seed=seed)
        return {
            "lot_summary": summary.to_dict(),
            "parity_max_delta": parity.max_overall_delta,
            "parity_all_passed": parity.all_passed,
            "active_version": self.active_version().version_id,
            "watermark_ts_ms": wm,
            "checkpoint_digest": summary.digest,
            "modes_checked": len(parity.modes),
        }

    def close(self) -> None:
        self._ledger.close()
