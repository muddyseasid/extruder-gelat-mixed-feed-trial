"""Contracts for multi-mode parity probes, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class ModeParityRecord:
    """Comparison of one execution topology against the full-batch reference."""

    mode_name: str
    active_samples: int
    total_weight: float
    applied_delta: tuple[float, ...]
    max_grad_delta: float
    max_moment_delta: float
    passed: bool

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["applied_delta"] = list(self.applied_delta)
        return data


@dataclass(frozen=True)
class ParityProbeReport:
    """Aggregated six-mode batch alignment verification report."""

    version_id: str
    tolerance: float
    reference_delta: tuple[float, ...]
    max_overall_delta: float
    all_passed: bool
    modes: tuple[ModeParityRecord, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "version_id": self.version_id,
            "tolerance": self.tolerance,
            "reference_delta": list(self.reference_delta),
            "max_overall_delta": self.max_overall_delta,
            "all_passed": self.all_passed,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Outcome of parity + optimistic lock conflict + rollback + retraction replay."""

    parity_passed: bool
    max_parity_delta: float
    conflict_caught: bool
    rollback_isolated: bool
    retraction_max_delta: float
    retraction_passed: bool
    all_passed: bool
    species_isolation_passed: bool = False
    max_species_delta: float = 0.0
    shadow_isolated: bool = False
    changeover_consistent: bool = False
    changeover_strategy: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class StreamingBenchReport:
    """Throughput, P95 latency, and tracemalloc O(N) memory scaling metrics."""

    items: int
    batches: int
    elapsed_sec: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    small_scale_peak_kb: float
    memory_growth_ratio: float

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "batches": self.batches,
            "elapsed_sec": round(self.elapsed_sec, 6),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_batch_ms": round(self.p95_batch_ms, 4),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "small_scale_peak_kb": round(self.small_scale_peak_kb, 2),
            "memory_growth_ratio": round(self.memory_growth_ratio, 3),
        }
