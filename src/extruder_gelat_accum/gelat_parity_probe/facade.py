"""Multi-topology parity verification, fault replay, and O(N) streaming benchmarks."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from dataclasses import replace
from typing import Sequence

from extruder_gelat_accum.barrel_lot_intake import (
    BarrelLotIntakeGate,
    IntakePolicy,
    RawBarrelSample,
    normalize_species,
)
from extruder_gelat_accum.dieplate_shard_sum import (
    DieplateShardReducer,
    merge_shard_envelopes,
)
from extruder_gelat_accum.extrude_ver_ledger import (
    ExtrudeRuleVersion,
    ExtrudeVersionLedger,
    LedgerConflictError,
    build_default_rule_version,
)
from extruder_gelat_accum.gelat_parity_probe.schemas import (
    FaultReplayReport,
    ModeParityRecord,
    ParityProbeReport,
    StreamingBenchReport,
)
from extruder_gelat_accum.puff_outlier_fence import PuffOutlierFence
from extruder_gelat_accum.screw_torque_accum import ScrewTorqueAccumulator
from extruder_gelat_accum.starch_moisture_norm import (
    StarchMoistureNormalizer,
    ZoneMomentState,
    merge_zone_moments,
)


def generate_synthetic_extruder_lot(
    count: int = 48,
    watermark_ts_ms: int = 1_735_000_000_000,
    seed: int = 9908,
    include_noise: bool = True,
    lot_id: str = "LOT-FEED-01",
    baseline_offset: float = 0.0,
) -> list[RawBarrelSample]:
    """Generate deterministic feed extruder samples with optional purge/future/outlier rows."""
    rng = random.Random(seed)
    die_zones = ("DZ-INNER", "DZ-MID", "DZ-OUTER")
    barrel_zones = ("BZ-FEED", "BZ-COOK", "BZ-SHEAR")
    rows: list[RawBarrelSample] = []

    for idx in range(count):
        ev_ts = watermark_ts_ms - (count - idx) * 250
        rows.append(
            RawBarrelSample(
                sample_id=f"SMP-{idx:05d}", lot_id=lot_id,
                barrel_zone=barrel_zones[idx % 3], die_zone=die_zones[idx % 3],
                hole_id=(idx % 12) + 1, event_ts_ms=ev_ts, ingest_ts_ms=ev_ts + 40,
                gelatinization_pct=baseline_offset + 84.5 + rng.uniform(-3.6, 3.6),
                steam_moisture_pct=26.2 + rng.uniform(-1.9, 1.9),
                die_pressure_mpa=3.8 + rng.uniform(-0.45, 0.45),
                screw_torque_nm=415.0 + rng.uniform(-35.0, 45.0),
                screw_rpm=285.0 + rng.uniform(-18.0, 18.0),
            )
        )

    if include_noise:
        wm = watermark_ts_ms
        rows.extend([
            RawBarrelSample("SMP-BLOWOUT-01", lot_id, "BZ-SHEAR", "DZ-OUTER", 9,
                            wm - 500, wm - 450, baseline_offset + 109.0, 41.5, 8.9, 680.0, 260.0),
            RawBarrelSample("SMP-PURGE-01", lot_id, "BZ-FEED", "DZ-INNER", 2,
                            wm - 300, wm - 250, baseline_offset + 12.0, 60.0, 0.4, 90.0, 80.0, "PURGE"),
            RawBarrelSample("SMP-FUTURE-01", lot_id, "BZ-COOK", "DZ-MID", 4,
                            wm + 9_000, wm + 9_050, baseline_offset + 85.0, 26.5, 3.9, 430.0, 280.0),
            RawBarrelSample("SMP-SENTINEL-01", lot_id, "BZ-COOK", "DZ-MID", 5,
                            wm - 700, wm - 650, -999.0, 26.0, 3.8, 410.0, 280.0),
        ])
    return rows


def _max_vec_diff(left: Sequence[float], right: Sequence[float]) -> float:
    return max((abs(a - b) for a, b in zip(left, right)), default=0.0)


def _chosen(decision: object) -> object:
    for candidate in decision.candidates:  # type: ignore[attr-defined]
        if candidate.strategy == decision.chosen_strategy:  # type: ignore[attr-defined]
            return candidate
    raise ValueError("chosen strategy not among candidates")


def _ruling_window(decision: object) -> int:
    return int(_chosen(decision).window_ms)  # type: ignore[attr-defined]


def _ruling_waste(decision: object) -> int:
    return int(_chosen(decision).waste_segments)  # type: ignore[attr-defined]


def _ruling_changeover(decision: object) -> float:
    return float(_chosen(decision).changeover_ms)  # type: ignore[attr-defined]


def _ruling_mix(decision: object) -> float:
    return float(_chosen(decision).mix_risk)  # type: ignore[attr-defined]


def _max_moment_diff(
    ref_moments: dict[str, ZoneMomentState],
    cand_moments: dict[str, ZoneMomentState],
) -> float:
    worst = 0.0
    for key in set(ref_moments.keys()) | set(cand_moments.keys()):
        r, c = ref_moments.get(key), cand_moments.get(key)
        if r is None or c is None:
            return float("inf")
        worst = max(worst, abs(r.mean - c.mean), abs(r.variance - c.variance))
    return worst


class GelatParityProbe:
    """Runs six-mode batch alignment verification, fault replay, and memory benchmarks."""

    def __init__(self, rule: ExtrudeRuleVersion | None = None, tolerance: float = 1e-12) -> None:
        self._rule = rule or build_default_rule_version()
        self._rule.validate()
        self._tolerance = tolerance

    def _run_chunks(
        self,
        chunks: Sequence[Sequence[RawBarrelSample]],
        watermark_ts_ms: int,
    ) -> tuple[tuple[float, ...], float, int, dict[str, ZoneMomentState]]:
        gate = BarrelLotIntakeGate(IntakePolicy(watermark_ts_ms=watermark_ts_ms))
        norm = StarchMoistureNormalizer(self._rule)
        fence = PuffOutlierFence(self._rule)
        reducer = DieplateShardReducer(self._rule)
        accum = ScrewTorqueAccumulator(self._rule)

        merged_moments: dict[str, ZoneMomentState] = {}
        for idx, chunk in enumerate(chunks):
            intake = gate.ingest(lot_id=f"chunk-{idx}", samples=chunk)
            norm_out = norm.normalize_batch(intake.active_samples)
            for zone, state in norm_out.gelat_moments.items():
                prev = merged_moments.get(zone)
                merged_moments[zone] = merge_zone_moments(prev, state) if prev else state
            fenced = fence.fence_batch(norm_out.samples)
            reduced = reducer.reduce_by_die_zone(fenced.accepted)
            accum.accumulate_envelope(reduced.merged_envelope)

        step = accum.finalize_step()
        return step.applied_delta, step.total_weight, step.active_samples, merged_moments

    def run_six_mode_parity(
        self,
        samples: Sequence[RawBarrelSample],
        watermark_ts_ms: int,
        seed: int = 9908,
    ) -> ParityProbeReport:
        """Compare full, single, micro-batch, shuffled, sharded, and padded execution."""
        ref_delta, ref_w, ref_n, ref_moments = self._run_chunks([samples], watermark_ts_ms)
        shuffled = list(samples)
        random.Random(seed + 17).shuffle(shuffled)

        micro_chunks: list[list[RawBarrelSample]] = []
        cursor, sizes, step_i = 0, (3, 5, 7, 4, 6), 0
        while cursor < len(shuffled):
            sz = sizes[step_i % len(sizes)]
            micro_chunks.append(shuffled[cursor : cursor + sz])
            cursor += sz
            step_i += 1

        shard_map: dict[str, list[RawBarrelSample]] = {}
        for row in shuffled:
            shard_map.setdefault(row.die_zone, []).append(row)

        padded: list[RawBarrelSample] = []
        for idx, row in enumerate(samples):
            padded.append(row)
            if idx % 4 == 0:
                padded.append(
                    RawBarrelSample(
                        f"PAD-{idx:05d}", row.lot_id, row.barrel_zone, row.die_zone,
                        row.hole_id, row.event_ts_ms, row.ingest_ts_ms,
                        math.nan if idx % 8 == 0 else -999.0, 0.0, 0.0, 0.0, 0.0, "PAD", False,
                    )
                )

        topologies = [
            ("full_batch", [samples]),
            ("single_record", [[row] for row in samples]),
            ("micro_batch", micro_chunks),
            ("shuffled_order", [shuffled]),
            ("multi_shard", [shard_map[k] for k in sorted(shard_map.keys())]),
            ("padded_masked", [padded]),
        ]

        records: list[ModeParityRecord] = []
        worst_delta = 0.0
        for name, chunks in topologies:
            delta, weight, active_n, moments = self._run_chunks(chunks, watermark_ts_ms)
            g_diff = _max_vec_diff(ref_delta, delta)
            m_diff = _max_moment_diff(ref_moments, moments)
            passed = (
                active_n == ref_n
                and abs(weight - ref_w) <= self._tolerance
                and g_diff <= self._tolerance
                and m_diff <= self._tolerance
            )
            worst_delta = max(worst_delta, g_diff, m_diff)
            records.append(ModeParityRecord(name, active_n, weight, delta, g_diff, m_diff, passed))

        return ParityProbeReport(
            version_id=self._rule.version_id, tolerance=self._tolerance,
            reference_delta=ref_delta, max_overall_delta=worst_delta,
            all_passed=all(r.passed for r in records), modes=tuple(records),
        )

    def _reduce_for_rule(self, rule: ExtrudeRuleVersion, intake_samples: Sequence[object]) -> object:
        from extruder_gelat_accum.feed_species import SpeciesCalibrator

        calibrator = SpeciesCalibrator(rule)
        envelope_by_species = []
        for species_id, partition in calibrator.partition(intake_samples).items():  # type: ignore[arg-type]
            norm_out = calibrator.normalize_species(species_id, partition.samples)
            fenced = PuffOutlierFence(rule).fence_batch(norm_out.samples)
            env = DieplateShardReducer(rule).reduce_by_die_zone(fenced.accepted).merged_envelope
            envelope_by_species.append(
                replace(env, shard_id=f"SPECIES-{species_id}")
            )
        if len(envelope_by_species) == 1:
            return envelope_by_species[0]
        if not envelope_by_species:
            return DieplateShardReducer(rule).reduce_by_die_zone(()).merged_envelope
        return merge_shard_envelopes(
            envelope_by_species,
            target_shard_id="LOT-SPECIES-MERGED",
            version_id=rule.version_id,
        )

    def run_species_isolation_parity(
        self,
        samples: Sequence[RawBarrelSample],
        watermark_ts_ms: int,
    ) -> dict[str, object]:
        """Verify a mixed-species lot equals each species processed as its own whole batch."""
        gate = BarrelLotIntakeGate(IntakePolicy(watermark_ts_ms=watermark_ts_ms))
        from extruder_gelat_accum.feed_species import SpeciesCalibrator

        intake_mixed = gate.ingest("MIXED", samples)
        calibrator = SpeciesCalibrator(self._rule)

        per_species_mixed: dict[str, tuple[float, ...]] = {}
        for species_id, partition in calibrator.partition(intake_mixed.active_samples).items():
            norm_out = calibrator.normalize_species(species_id, partition.samples)
            fenced = PuffOutlierFence(self._rule).fence_batch(norm_out.samples)
            env = DieplateShardReducer(self._rule).reduce_by_die_zone(
                fenced.accepted
            ).merged_envelope
            per_species_mixed[species_id] = env.mean_gradient()

        worst = 0.0
        records = []
        for species_id, mixed_grad in per_species_mixed.items():
            rows = [
                row for row in samples
                if normalize_species(row.species) == species_id
            ]
            intake_whole = gate.ingest(f"WHOLE-{species_id}", rows)
            norm_out = calibrator.normalize_species(species_id, intake_whole.active_samples)
            fenced = PuffOutlierFence(self._rule).fence_batch(norm_out.samples)
            whole_env = DieplateShardReducer(self._rule).reduce_by_die_zone(
                fenced.accepted
            ).merged_envelope
            diff = _max_vec_diff(mixed_grad, whole_env.mean_gradient())
            worst = max(worst, diff)
            records.append(
                {
                    "species_id": species_id,
                    "mixed_active": len(
                        [r for r in intake_mixed.active_samples
                         if normalize_species(r.species) == species_id]
                    ),
                    "whole_active": whole_env.active_count,
                    "max_gradient_delta": diff,
                    "matched": diff <= self._tolerance,
                }
            )
        return {
            "watermark_ts_ms": watermark_ts_ms,
            "max_species_delta": worst,
            "all_passed": worst <= self._tolerance,
            "species": records,
        }

    def run_fault_replay(self, seed: int = 9908) -> FaultReplayReport:
        """Verify 6-mode parity, optimistic lock rejection, rollback isolation, and retraction."""
        wm = 1_735_000_000_000
        samples = generate_synthetic_extruder_lot(count=42, watermark_ts_ms=wm, seed=seed)
        parity = self.run_six_mode_parity(samples, watermark_ts_ms=wm, seed=seed)

        ledger = ExtrudeVersionLedger(":memory:")
        try:
            v1 = ledger.get_active_version()
            v2_spec = ExtrudeRuleVersion(
                "cond-v2", 2, 86.0, 27.0, 3.8, 2.2, 3.0, 0.9, 5.5, 0.90,
                notes="High-starch steam recipe upgrade",
            )
            v2 = ledger.register_and_activate_version(v2_spec, expected_version_seq=v1.version_seq)

            conflict_caught = False
            try:
                ledger.rollback_to_version(v1.version_id, expected_version_seq=v1.version_seq)
            except LedgerConflictError:
                conflict_caught = True

            gate = BarrelLotIntakeGate(IntakePolicy(watermark_ts_ms=wm))
            intake_a = gate.ingest("LOT-A", samples[:20])
            intake_b = gate.ingest("LOT-B", samples[20:])

            accum = ScrewTorqueAccumulator(v2)
            accum.accumulate_envelope(self._reduce_for_rule(v2, intake_a.active_samples))  # type: ignore[arg-type]

            rolled = ledger.rollback_to_version(v1.version_id, expected_version_seq=v2.version_seq)
            accum.switch_rule(rolled, reset_staged=True)
            rollback_isolated = accum.snapshot().staged_samples == 0

            env_a = self._reduce_for_rule(rolled, intake_a.active_samples)
            env_b = self._reduce_for_rule(rolled, intake_b.active_samples)
            accum.accumulate_envelope(env_a)  # type: ignore[arg-type]
            accum.accumulate_envelope(env_b)  # type: ignore[arg-type]
            accum.retract_envelope(env_b)  # type: ignore[arg-type]
            step_after = accum.finalize_step()

            ref_accum = ScrewTorqueAccumulator(rolled)
            ref_accum.accumulate_envelope(env_a)  # type: ignore[arg-type]
            step_ref = ref_accum.finalize_step()
            retract_diff = _max_vec_diff(step_after.applied_delta, step_ref.applied_delta)
            retract_ok = retract_diff <= self._tolerance

            # Species-isolation: a mixed aqua/livestock lot must equal each species
            # processed as its own independent whole batch.
            mixed = [
                replace(row, species="AQUA" if idx % 2 == 0 else "LIVESTOCK")
                for idx, row in enumerate(samples)
            ]
            species_report = self.run_species_isolation_parity(
                mixed, watermark_ts_ms=wm
            )
            species_ok = bool(species_report["all_passed"])

            # Shadow recipe: trial accumulates isolated, production untouched.
            from extruder_gelat_accum.shadow_recipe import ShadowRecipeEvaluator

            prod_accum = ScrewTorqueAccumulator(rolled)
            evaluator = ShadowRecipeEvaluator(prod_accum)
            trial_rule = ExtrudeRuleVersion(
                "cond-trial-shadow", 3, 85.2, 26.8, 4.2, 2.6, 3.4, 1.1, 6.2, 0.93,
                notes="Trial high-fiber recipe",
            )
            shadow_eval = evaluator.evaluate(
                trial_rule,
                (
                    self._reduce_for_rule(  # type: ignore[arg-type]
                        rolled, intake_a.active_samples
                    ),
                ),
            )
            shadow_ok = shadow_eval.production_untouched and shadow_eval.shadow_isolated

            # Changeover arbitration: long-window vs fast-cut, evidence persisted.
            from extruder_gelat_accum.changeover_arbiter import ChangeoverArbiter

            ruling = ChangeoverArbiter().arbitrate_default()
            record = ledger.record_changeover_decision(
                lot_key="FAULT-CHANGEOVER",
                version_id=rolled.version_id,
                strategy=ruling.chosen_strategy,
                window_ms=_ruling_window(ruling),
                waste_segments=_ruling_waste(ruling),
                changeover_ms=_ruling_changeover(ruling),
                mix_risk=_ruling_mix(ruling),
                rationale=ruling.rationale,
                evidence={
                    "scores": ruling.scores,
                    "disqualifications": ruling.disqualifications,
                },
                digest=ruling.digest,
            )
            persisted = ledger.list_changeover_decisions(limit=1)
            changeover_ok = (
                ruling.feasible
                and ruling.chosen_strategy == "long_window"
                and bool(persisted)
                and persisted[0].digest == ruling.digest
            )
        finally:
            ledger.close()

        all_ok = (
            parity.all_passed
            and conflict_caught
            and rollback_isolated
            and retract_ok
            and species_ok
            and shadow_ok
            and changeover_ok
        )
        return FaultReplayReport(
            parity_passed=parity.all_passed, max_parity_delta=parity.max_overall_delta,
            conflict_caught=conflict_caught, rollback_isolated=rollback_isolated,
            retraction_max_delta=retract_diff, retraction_passed=retract_ok,
            all_passed=all_ok,
            species_isolation_passed=species_ok,
            max_species_delta=float(species_report["max_species_delta"]),
            shadow_isolated=shadow_ok,
            changeover_consistent=changeover_ok,
            changeover_strategy=ruling.chosen_strategy,
        )

    def run_streaming_benchmark(
        self, items: int = 800, batches: int = 16, seed: int = 9908,
    ) -> StreamingBenchReport:
        """Benchmark streaming throughput, P95 micro-batch latency, and bounded memory."""
        items = max(20, items)
        batches = max(1, min(batches, items))
        wm = 1_735_000_000_000

        def _measure_run(total_items: int, num_batches: int) -> tuple[float, list[float], float]:
            batch_size = max(1, total_items // num_batches)
            gate = BarrelLotIntakeGate(IntakePolicy(watermark_ts_ms=wm))
            norm = StarchMoistureNormalizer(self._rule)
            fence = PuffOutlierFence(self._rule)
            reducer = DieplateShardReducer(self._rule)
            accum = ScrewTorqueAccumulator(self._rule)

            latencies_ms: list[float] = []
            tracemalloc.start()
            t0 = time.perf_counter()
            produced, b_idx = 0, 0
            while produced < total_items:
                take = min(batch_size, total_items - produced)
                chunk = generate_synthetic_extruder_lot(
                    count=take, watermark_ts_ms=wm, seed=seed + b_idx,
                    include_noise=False, lot_id=f"BENCH-{b_idx:04d}",
                )
                bt0 = time.perf_counter()
                intake = gate.ingest(f"BENCH-{b_idx:04d}", chunk)
                fenced = fence.fence_batch(norm.normalize_batch(intake.active_samples).samples)
                reduced = reducer.reduce_by_die_zone(fenced.accepted)
                accum.accumulate_envelope(reduced.merged_envelope)
                accum.finalize_step(clear_staged=True)
                latencies_ms.append((time.perf_counter() - bt0) * 1000.0)
                produced += take
                b_idx += 1
            elapsed = max(1e-9, time.perf_counter() - t0)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return elapsed, latencies_ms, peak_bytes / 1024.0

        _, _, small_peak_kb = _measure_run(max(20, items // 4), max(1, batches // 2))
        elapsed_sec, batch_latencies, peak_kb = _measure_run(items, batches)
        sorted_lat = sorted(batch_latencies)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
        return StreamingBenchReport(
            items=items, batches=len(batch_latencies), elapsed_sec=elapsed_sec,
            throughput_items_per_sec=items / elapsed_sec, p95_batch_ms=sorted_lat[p95_idx],
            peak_memory_kb=peak_kb, small_scale_peak_kb=small_peak_kb,
            memory_growth_ratio=peak_kb / max(1.0, small_peak_kb),
        )
