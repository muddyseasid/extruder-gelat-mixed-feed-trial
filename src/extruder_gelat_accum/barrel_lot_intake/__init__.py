"""Barrel segment intake, causal watermark gating, and idle/purge mask isolation."""

from extruder_gelat_accum.barrel_lot_intake.facade import (
    BarrelLotIntakeGate,
    build_canonical_key,
    parse_raw_sample,
)
from extruder_gelat_accum.barrel_lot_intake.schemas import (
    CanonicalBarrelSample,
    IntakeBatchResult,
    IntakePolicy,
    RawBarrelSample,
)

__all__ = [
    "BarrelLotIntakeGate",
    "CanonicalBarrelSample",
    "IntakeBatchResult",
    "IntakePolicy",
    "RawBarrelSample",
    "build_canonical_key",
    "parse_raw_sample",
]
