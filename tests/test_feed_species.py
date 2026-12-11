"""Unit tests for feed_species calibration and species-scoped isolation."""

from __future__ import annotations

import unittest

from extruder_gelat_accum.barrel_lot_intake import (
    BarrelLotIntakeGate,
    CanonicalBarrelSample,
    IntakePolicy,
    RawBarrelSample,
    normalize_species,
    partition_by_species,
)
from extruder_gelat_accum.extrude_ver_ledger import build_default_rule_version
from extruder_gelat_accum.feed_species import (
    SPECIES_AQUA,
    SPECIES_LIVESTOCK,
    SPECIES_UNSPECIFIED,
    SpeciesCalibration,
    SpeciesCalibrator,
    SpeciesProfile,
    build_default_species_profiles,
)


def _canon(sample_id: str, species: str, gelat: float = 84.5, moisture: float = 26.2) -> CanonicalBarrelSample:
    return CanonicalBarrelSample(
        canonical_key=f"0000000000010000|DZ-A|0001|{sample_id}",
        sample_id=sample_id,
        lot_id="LOT-SP",
        barrel_zone="BZ-COOK",
        die_zone="DZ-A",
        hole_id=1,
        event_ts_ms=10_000,
        gelatinization_pct=gelat,
        steam_moisture_pct=moisture,
        die_pressure_mpa=3.8,
        screw_torque_nm=420.0,
        screw_rpm=280.0,
        species=species,
    )


class TestFeedSpecies(unittest.TestCase):
    def test_default_profiles_distinguish_aqua_and_livestock(self) -> None:
        profiles = build_default_species_profiles()
        self.assertIn(SPECIES_AQUA, profiles)
        self.assertIn(SPECIES_LIVESTOCK, profiles)
        self.assertNotEqual(
            profiles[SPECIES_AQUA].gelat_scale_factor,
            profiles[SPECIES_LIVESTOCK].gelat_scale_factor,
        )

    def test_resolve_projects_rule_onto_species_calibration(self) -> None:
        rule = build_default_rule_version()
        cal = SpeciesCalibrator(rule)
        aqua = cal.resolve(SPECIES_AQUA)
        livestock = cal.resolve(SPECIES_LIVESTOCK)
        self.assertEqual(aqua.species_id, SPECIES_AQUA)
        self.assertAlmostEqual(aqua.gelat_baseline, rule.gelat_baseline)
        self.assertNotAlmostEqual(livestock.gelat_baseline, rule.gelat_baseline)
        self.assertGreater(livestock.gelat_scale, rule.gelat_scale)

    def test_unknown_or_blank_species_falls_back_to_rule_calibration(self) -> None:
        rule = build_default_rule_version()
        cal = SpeciesCalibrator(rule)
        fallback = cal.resolve("")
        self.assertEqual(fallback.species_id, SPECIES_UNSPECIFIED)
        self.assertEqual(fallback.gelat_baseline, rule.gelat_baseline)
        self.assertEqual(fallback.gelat_scale, rule.gelat_scale)

    def test_partition_by_species_is_order_invariant_and_total(self) -> None:
        samples = [_canon(f"S-{i}", SPECIES_AQUA if i % 2 == 0 else SPECIES_LIVESTOCK) for i in range(10)]
        fwd = partition_by_species(samples)
        rev = partition_by_species(list(reversed(samples)))
        self.assertEqual(sorted(fwd.keys()), sorted(rev.keys()))
        for species in fwd:
            self.assertEqual(
                [s.sample_id for s in fwd[species]],
                [s.sample_id for s in rev[species]],
            )
        self.assertEqual(sum(len(v) for v in fwd.values()), 10)

    def test_species_calibrations_produce_different_z_scores(self) -> None:
        rule = build_default_rule_version()
        cal = SpeciesCalibrator(rule)
        sample = _canon("S-1", SPECIES_AQUA, gelat=82.0, moisture=30.0)
        aqua_out = cal.normalize_species(SPECIES_AQUA, [sample]).samples[0]
        live_out = cal.normalize_species(SPECIES_LIVESTOCK, [sample]).samples[0]
        # Different calibration means different standardized z literally.
        self.assertNotAlmostEqual(aqua_out.gelat_z, live_out.gelat_z)

    def test_normalize_partitioned_returns_one_output_per_species(self) -> None:
        rule = build_default_rule_version()
        cal = SpeciesCalibrator(rule)
        samples = [
            _canon("A-1", SPECIES_AQUA),
            _canon("A-2", SPECIES_AQUA),
            _canon("L-1", SPECIES_LIVESTOCK),
        ]
        out = cal.normalize_partitioned(samples)
        self.assertEqual(sorted(out.keys()), [SPECIES_AQUA, SPECIES_LIVESTOCK])
        self.assertEqual(len(out[SPECIES_AQUA].samples), 2)
        self.assertEqual(len(out[SPECIES_LIVESTOCK].samples), 1)

    def test_intake_gate_propagates_normalized_species_tag(self) -> None:
        gate = BarrelLotIntakeGate(IntakePolicy(watermark_ts_ms=20_000))
        raw = RawBarrelSample(
            "S-1", "LOT-X", "BZ-COOK", "DZ-A", 1, 19_000, 19_050,
            84.5, 26.2, 3.8, 415.0, 285.0, species=" aqua ",
        )
        res = gate.ingest("LOT-X", [raw])
        self.assertEqual(res.active_samples[0].species, SPECIES_AQUA)

    def test_normalize_species_helper_handles_blank_and_none(self) -> None:
        self.assertEqual(normalize_species(None), SPECIES_UNSPECIFIED)
        self.assertEqual(normalize_species("  "), SPECIES_UNSPECIFIED)
        self.assertEqual(normalize_species("Livestock"), SPECIES_LIVESTOCK)

    def test_invalid_profile_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            SpeciesProfile(species_id="X", gelat_scale_factor=0.0).validate()
        with self.assertRaises(ValueError):
            SpeciesCalibration("X", 84.5, 26.2, 0.0, 2.5).validate()


if __name__ == "__main__":
    unittest.main()
