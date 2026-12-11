"""Species-scoped calibration resolution and partition-aware normalization."""

from __future__ import annotations

from typing import Iterable, Mapping

from extruder_gelat_accum.barrel_lot_intake.facade import normalize_species, partition_by_species
from extruder_gelat_accum.barrel_lot_intake.schemas import (
    UNSPECIFIED_SPECIES,
    CanonicalBarrelSample,
)
from extruder_gelat_accum.extrude_ver_ledger.schemas import ExtrudeRuleVersion
from extruder_gelat_accum.feed_species.schemas import (
    SPECIES_AQUA,
    SPECIES_LIVESTOCK,
    SPECIES_UNSPECIFIED,
    SpeciesCalibration,
    SpeciesPartition,
    SpeciesProfile,
)
from extruder_gelat_accum.starch_moisture_norm.facade import StarchMoistureNormalizer
from extruder_gelat_accum.starch_moisture_norm.schemas import NormBatchOutput


def build_default_species_profiles() -> dict[str, SpeciesProfile]:
    """Default high-starch aqua vs high-fiber livestock calibration offsets.

    Aquafeed gelatinizes at a slightly different baseline / spread than high-fiber
    livestock mash. The offsets are expressed relative to the active rule so a
    recipe upgrade keeps species identity stable while re-anchoring both species.
    """
    return {
        SPECIES_AQUA: SpeciesProfile(
            species_id=SPECIES_AQUA,
            gelat_baseline_offset=0.0,
            moisture_baseline_offset=0.0,
            gelat_scale_factor=1.0,
            moisture_scale_factor=1.0,
        ),
        SPECIES_LIVESTOCK: SpeciesProfile(
            species_id=SPECIES_LIVESTOCK,
            gelat_baseline_offset=-4.2,
            moisture_baseline_offset=3.6,
            gelat_scale_factor=1.35,
            moisture_scale_factor=1.25,
        ),
    }


class SpeciesCalibrator:
    """Resolves per-species absolute calibration from a rule version + profiles."""

    def __init__(
        self,
        rule: ExtrudeRuleVersion,
        profiles: Mapping[str, SpeciesProfile] | None = None,
    ) -> None:
        rule.validate()
        self._rule = rule
        self._profiles: dict[str, SpeciesProfile] = dict(profiles or build_default_species_profiles())
        for profile in self._profiles.values():
            profile.validate()

    @property
    def rule(self) -> ExtrudeRuleVersion:
        return self._rule

    def resolve(self, species_id: str | None) -> SpeciesCalibration:
        """Resolve an absolute species calibration, falling back to the rule itself."""
        normalized = normalize_species(species_id)
        profile = self._profiles.get(normalized)
        if profile is None:
            return SpeciesCalibration(
                species_id=SPECIES_UNSPECIFIED,
                gelat_baseline=self._rule.gelat_baseline,
                moisture_baseline=self._rule.moisture_baseline,
                gelat_scale=self._rule.gelat_scale,
                moisture_scale=self._rule.moisture_scale,
            )
        return SpeciesCalibration(
            species_id=normalized,
            gelat_baseline=self._rule.gelat_baseline + profile.gelat_baseline_offset,
            moisture_baseline=self._rule.moisture_baseline + profile.moisture_baseline_offset,
            gelat_scale=self._rule.gelat_scale * profile.gelat_scale_factor,
            moisture_scale=self._rule.moisture_scale * profile.moisture_scale_factor,
        )

    def partition(self, samples: Iterable[CanonicalBarrelSample]) -> dict[str, SpeciesPartition]:
        """Group samples into species partitions with resolved calibrations."""
        grouped = partition_by_species(samples)
        return {
            species: SpeciesPartition(species_id=species, samples=rows)
            for species, rows in grouped.items()
        }

    def normalize_species(
        self,
        species_id: str,
        samples: Iterable[CanonicalBarrelSample],
    ) -> NormBatchOutput:
        """Normalize only the samples of one species using its resolved calibration."""
        calibration = self.resolve(species_id)
        rule_for_species = _rule_with_calibration(self._rule, calibration)
        return StarchMoistureNormalizer(rule_for_species).normalize_batch(samples)

    def normalize_partitioned(
        self,
        samples: Iterable[CanonicalBarrelSample],
        expected_zones: tuple[str, ...] = (),
    ) -> dict[str, NormBatchOutput]:
        """Normalize a mixed-species lot, keeping each species numerically isolated."""
        partitions = self.partition(samples)
        return {
            species: self.normalize_species(species, partition.samples)
            for species, partition in partitions.items()
        }


def _rule_with_calibration(
    rule: ExtrudeRuleVersion,
    calibration: SpeciesCalibration,
) -> ExtrudeRuleVersion:
    """Project a rule version onto a species calibration without changing identity."""
    calibration.validate()
    from dataclasses import replace

    return replace(
        rule,
        gelat_baseline=calibration.gelat_baseline,
        moisture_baseline=calibration.moisture_baseline,
        gelat_scale=calibration.gelat_scale,
        moisture_scale=calibration.moisture_scale,
    )
