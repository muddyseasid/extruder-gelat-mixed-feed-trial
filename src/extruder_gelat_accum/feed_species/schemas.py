"""Data contracts for feed-species calibration and species-scoped isolation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from extruder_gelat_accum.barrel_lot_intake.schemas import CanonicalBarrelSample


SPECIES_AQUA = "AQUA"
"""High-starch aquafeed (fish feed) species profile."""

SPECIES_LIVESTOCK = "LIVESTOCK"
"""High-fiber livestock feed species profile."""

SPECIES_UNSPECIFIED = "UNSPECIFIED"
"""Legacy/untagged species; falls back to the active rule's calibration."""


@dataclass(frozen=True)
class SpeciesProfile:
    """Rule-relative calibration offsets/scale factors for one feed species."""

    species_id: str
    gelat_baseline_offset: float = 0.0
    moisture_baseline_offset: float = 0.0
    gelat_scale_factor: float = 1.0
    moisture_scale_factor: float = 1.0

    def validate(self) -> None:
        if not self.species_id.strip():
            raise ValueError("species_id must not be empty")
        if self.gelat_scale_factor <= 0.0 or self.moisture_scale_factor <= 0.0:
            raise ValueError("species scale factors must be strictly positive")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SpeciesCalibration:
    """Absolute gelatinization/moisture calibration resolved against a rule version."""

    species_id: str
    gelat_baseline: float
    moisture_baseline: float
    gelat_scale: float
    moisture_scale: float

    def validate(self) -> None:
        if not self.species_id.strip():
            raise ValueError("species_id must not be empty")
        if self.gelat_scale <= 0.0 or self.moisture_scale <= 0.0:
            raise ValueError("resolved species scales must be strictly positive")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SpeciesPartition:
    """A group of canonical samples belonging to a single feed species."""

    species_id: str
    samples: tuple[CanonicalBarrelSample, ...] = field(default_factory=tuple)

    @property
    def active_count(self) -> int:
        return len(self.samples)

    def to_dict(self) -> dict[str, object]:
        return {
            "species_id": self.species_id,
            "active_count": self.active_count,
        }
