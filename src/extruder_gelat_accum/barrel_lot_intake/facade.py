"""Intake gating, causal watermark filtering, and deterministic canonical ordering."""

from __future__ import annotations

import math
from typing import Iterable, Mapping

from extruder_gelat_accum.barrel_lot_intake.schemas import (
    ACTIVE_OP_MODE,
    UNSPECIFIED_SPECIES,
    CanonicalBarrelSample,
    IntakeBatchResult,
    IntakePolicy,
    RawBarrelSample,
)


def normalize_species(raw_species: object) -> str:
    """Normalize a feed-species tag to its upper-case canonical form."""
    text = str(raw_species or "").strip().upper()
    return text if text else UNSPECIFIED_SPECIES


def build_canonical_key(
    event_ts_ms: int,
    die_zone: str,
    hole_id: int,
    sample_id: str,
) -> str:
    """Build a total-order canonical sort key invariant to ingestion order."""
    return f"{event_ts_ms:016d}|{die_zone.strip().upper()}|{hole_id:04d}|{sample_id.strip()}"


def parse_raw_sample(payload: Mapping[str, object], default_lot_id: str = "lot-default") -> RawBarrelSample:
    """Parse an untyped mapping (e.g. JSON HTTP body) into a RawBarrelSample."""
    return RawBarrelSample(
        sample_id=str(payload["sample_id"]),
        lot_id=str(payload.get("lot_id", default_lot_id)),
        barrel_zone=str(payload.get("barrel_zone", "BZ-1")),
        die_zone=str(payload.get("die_zone", "DZ-A")),
        hole_id=int(payload.get("hole_id", 1)),
        event_ts_ms=int(payload["event_ts_ms"]),
        ingest_ts_ms=int(payload.get("ingest_ts_ms", payload["event_ts_ms"])),
        gelatinization_pct=float(payload["gelatinization_pct"]),
        steam_moisture_pct=float(payload["steam_moisture_pct"]),
        die_pressure_mpa=float(payload.get("die_pressure_mpa", 3.8)),
        screw_torque_nm=float(payload.get("screw_torque_nm", 420.0)),
        screw_rpm=float(payload.get("screw_rpm", 280.0)),
        op_mode=str(payload.get("op_mode", ACTIVE_OP_MODE)).upper(),
        is_valid=bool(payload.get("is_valid", True)),
        species=normalize_species(payload.get("species", UNSPECIFIED_SPECIES)),
    )


class BarrelLotIntakeGate:
    """Filters raw extruder lot readings by causal watermark and active mask."""

    def __init__(self, policy: IntakePolicy) -> None:
        policy.validate()
        self._policy = policy

    @property
    def policy(self) -> IntakePolicy:
        return self._policy

    def _is_masked_or_corrupt(self, sample: RawBarrelSample) -> bool:
        if not sample.is_valid:
            return True
        if sample.op_mode.strip().upper() != ACTIVE_OP_MODE:
            return True
        numeric_fields = (
            sample.gelatinization_pct,
            sample.steam_moisture_pct,
            sample.die_pressure_mpa,
            sample.screw_torque_nm,
            sample.screw_rpm,
        )
        for val in numeric_fields:
            if not math.isfinite(val):
                return True
            if val <= self._policy.sentinel_floor:
                return True
        if not self._policy.allow_negative_torque and sample.screw_torque_nm < 0.0:
            return True
        if sample.screw_rpm < 0.0 or sample.die_pressure_mpa < 0.0:
            return True
        return False

    def ingest(
        self,
        lot_id: str,
        samples: Iterable[RawBarrelSample],
    ) -> IntakeBatchResult:
        """Apply causal watermark fence, mask isolation, deduplication, and sorting."""
        active_by_key: dict[str, CanonicalBarrelSample] = {}
        masked_ids: list[str] = []
        future_ids: list[str] = []
        late_ids: list[str] = []
        duplicate_ids: list[str] = []
        floor_ts = self._policy.watermark_ts_ms - self._policy.max_lateness_ms

        for raw in samples:
            if self._is_masked_or_corrupt(raw):
                masked_ids.append(raw.sample_id)
                continue
            if raw.event_ts_ms > self._policy.watermark_ts_ms:
                future_ids.append(raw.sample_id)
                continue
            canonical_key = build_canonical_key(
                event_ts_ms=raw.event_ts_ms,
                die_zone=raw.die_zone,
                hole_id=raw.hole_id,
                sample_id=raw.sample_id,
            )
            if canonical_key in active_by_key:
                duplicate_ids.append(raw.sample_id)
                continue
            is_late = raw.event_ts_ms < floor_ts
            if is_late:
                late_ids.append(raw.sample_id)
            active_by_key[canonical_key] = CanonicalBarrelSample(
                canonical_key=canonical_key,
                sample_id=raw.sample_id,
                lot_id=lot_id,
                barrel_zone=raw.barrel_zone.strip().upper(),
                die_zone=raw.die_zone.strip().upper(),
                hole_id=raw.hole_id,
                event_ts_ms=raw.event_ts_ms,
                gelatinization_pct=raw.gelatinization_pct,
                steam_moisture_pct=raw.steam_moisture_pct,
                die_pressure_mpa=raw.die_pressure_mpa,
                screw_torque_nm=raw.screw_torque_nm,
                screw_rpm=raw.screw_rpm,
                is_late=is_late,
                species=normalize_species(raw.species),
            )

        ordered = tuple(
            active_by_key[key] for key in sorted(active_by_key.keys())
        )
        return IntakeBatchResult(
            lot_id=lot_id,
            watermark_ts_ms=self._policy.watermark_ts_ms,
            active_samples=ordered,
            masked_sample_ids=tuple(sorted(masked_ids)),
            future_rejected_ids=tuple(sorted(future_ids)),
            late_flagged_ids=tuple(sorted(late_ids)),
            duplicate_dropped_ids=tuple(sorted(duplicate_ids)),
        )


def partition_by_species(
    samples: Iterable[CanonicalBarrelSample],
) -> dict[str, tuple[CanonicalBarrelSample, ...]]:
    """Group canonical samples by normalized feed species in canonical-key order."""
    grouped: dict[str, list[CanonicalBarrelSample]] = {}
    for sample in samples:
        grouped.setdefault(normalize_species(sample.species), []).append(sample)
    return {
        species: tuple(sorted(rows, key=lambda row: row.canonical_key))
        for species, rows in sorted(grouped.items())
    }
