"""Six-mode numerical parity probe, fault replay verifier, and tracemalloc O(N) benchmark."""

from extruder_gelat_accum.gelat_parity_probe.facade import (
    GelatParityProbe,
    generate_synthetic_extruder_lot,
)
from extruder_gelat_accum.gelat_parity_probe.schemas import (
    FaultReplayReport,
    ModeParityRecord,
    ParityProbeReport,
    StreamingBenchReport,
)

__all__ = [
    "FaultReplayReport",
    "GelatParityProbe",
    "ModeParityRecord",
    "ParityProbeReport",
    "StreamingBenchReport",
    "generate_synthetic_extruder_lot",
]
