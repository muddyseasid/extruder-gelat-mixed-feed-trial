"""Shadow (trial) recipe evaluation isolated from the production torque accumulator."""

from __future__ import annotations

from dataclasses import replace

from extruder_gelat_accum.dieplate_shard_sum.schemas import ShardGradientEnvelope
from extruder_gelat_accum.extrude_ver_ledger.schemas import ExtrudeRuleVersion
from extruder_gelat_accum.screw_torque_accum.facade import ScrewTorqueAccumulator
from extruder_gelat_accum.shadow_recipe.schemas import ShadowEvaluation


def shadow_version_of(
    production: ExtrudeRuleVersion,
    trial: ExtrudeRuleVersion,
) -> ExtrudeRuleVersion:
    """Build an isolated shadow rule carrying the trial parameters under a trial id.

    The shadow keeps the trial's calibration/limits but gets a distinct
    ``version_id`` so its accumulator slot can never collide with production.
    """
    trial.validate()
    shadow_id = trial.version_id
    if shadow_id == production.version_id:
        shadow_id = f"{trial.version_id}::shadow-of-{production.version_id}"
    return replace(trial, version_id=shadow_id, is_active=False)


class ShadowRecipeEvaluator:
    """Evaluates a trial recipe without mutating the production accumulator state."""

    def __init__(self, production_accumulator: ScrewTorqueAccumulator) -> None:
        self._production = production_accumulator

    def _max_vec_diff(self, left: tuple[float, ...], right: tuple[float, ...]) -> float:
        return max((abs(a - b) for a, b in zip(left, right)), default=0.0)

    def evaluate(
        self,
        trial_rule: ExtrudeRuleVersion,
        trial_envelopes: tuple[ShardGradientEnvelope, ...],
    ) -> ShadowEvaluation:
        """Accumulate trial envelopes in a shadow slot and verify production isolation."""
        production_snapshot_before = self._production.snapshot()
        production_rule = self._production.active_rule
        shadow_rule = shadow_version_of(production_rule, trial_rule)
        shadow = ScrewTorqueAccumulator(shadow_rule)

        # Throwaway production-rule accumulator: same data, production recipe.
        baseline = ScrewTorqueAccumulator(production_rule)

        # Neutralize the trial envelopes' version binding into the shadow domain.
        for envelope in trial_envelopes:
            shadow.accumulate_envelope(
                replace(envelope, version_id=shadow_rule.version_id)
            )
            baseline.accumulate_envelope(
                replace(envelope, version_id=production_rule.version_id)
            )
        shadow_step = shadow.finalize_step(clear_staged=True)
        baseline_step = baseline.finalize_step(clear_staged=True)

        production_snapshot_after = self._production.snapshot()
        production_untouched = (
            production_snapshot_before.step_count == production_snapshot_after.step_count
            and production_snapshot_before.cumulative_params
            == production_snapshot_after.cumulative_params
        )
        shadow_isolated = shadow_rule.version_id not in (
            production_snapshot_after.isolated_versions
        )
        return ShadowEvaluation(
            production_version_id=production_rule.version_id,
            shadow_version_id=shadow_rule.version_id,
            shadow_step_index=shadow_step.step_index,
            shadow_applied_delta=shadow_step.applied_delta,
            production_step_count=production_snapshot_after.step_count,
            production_cumulative_params=production_snapshot_after.cumulative_params,
            delta_divergence=self._max_vec_diff(
                shadow_step.applied_delta, baseline_step.applied_delta
            ),
            production_untouched=production_untouched,
            shadow_isolated=shadow_isolated,
        )
