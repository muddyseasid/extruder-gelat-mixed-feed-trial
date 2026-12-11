"""Barrel segment intake, causal watermark gating, and idle/purge mask isolation."""

from extruder_gelat_accum.barrel_lot_intake.facade import (
    BarrelLotIntakeGate,
    build_canonical_key,
    normalize_species,
    parse_raw_sample,
    partition_by_species,
)
from extruder_gelat_accum.barrel_lot_intake.schemas import (
    CanonicalBarrelSample,
    IntakeBatchResult,
    IntakePolicy,
    RawBarrelSample,
    UNSPECIFIED_SPECIES,
)

__all__ = [
    "BarrelLotIntakeGate",
    "CanonicalBarrelSample",
    "IntakeBatchResult",
    "IntakePolicy",
    "RawBarrelSample",
    "UNSPECIFIED_SPECIES",
    "build_canonical_key",
    "normalize_species",
    "parse_raw_sample",
    "partition_by_species",
]
