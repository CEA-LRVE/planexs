"""The `lab_quantile_bound_v1` acquisition, defined outside planexs."""

from __future__ import annotations

from statistics import NormalDist

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.objective import ScalarizedPosteriorTransform

from planexs.acquisition.AbstractAcquisitionBuilder import AbstractAcquisitionBuilder
from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.registerAcquisition import registerAcquisition
from planexs.core.ConfigError import ConfigError
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from uc11_lab_plugin.QuantileBoundConfig import QuantileBoundConfig
from uc11_lab_plugin.QuantileBoundFunction import QuantileBoundFunction

#: Who the errors of this module are about.
_COMPONENT = "acquisition 'lab_quantile_bound_v1'"


@registerAcquisition(
    "lab_quantile_bound_v1",
    config=QuantileBoundConfig,
    description=(
        "A quantile of the predicted objective, mean + z * std, for one point at a time."
    ),
    needs=frozenset({"posterior:marginal_normal", "objectives:single", "goal:optimize"}),
    supports=frozenset({"acquisition:differentiable"}),
)
class QuantileBoundBuilder(AbstractAcquisitionBuilder[QuantileBoundConfig]):
    """Builds `QuantileBoundFunction` for the objective of an optimize goal.

    The objective is the weighted sum of the outcomes that the goal optimizes, each in its own
    direction: a minimized outcome counts with a negative sign, so a higher score is always a
    better point. The builder needs no reference set, draws no random number and does not use
    the pending points, so it does not declare `pending:supported`.
    """

    def build(self, context: AcquisitionBuildContext) -> AcquisitionFunction:
        """Builds the acquisition for the surrogate and the goal of the context.

        Args:
            context: The surrogate, the goal, the pending points and the generator.

        Returns:
            A `QuantileBoundFunction` over the encoded space.

        Raises:
            ConfigError: if the goal is not an optimize goal with one scalar objective, or
                names an outcome that the surrogate does not model.
        """
        goal = context.goal.config
        if not isinstance(goal, OptimizeGoalConfig):
            raise ConfigError(
                f"The {_COMPONENT} scores the value of an objective, and the "
                f"{context.goal.label} is not an optimize goal.",
                component=_COMPONENT,
                field_path="goal",
                suggestion="use an optimize goal",
            )
        if len(goal.outcomes) > 1 and goal.weights is None:
            raise ConfigError(
                f"The goal optimizes {len(goal.outcomes)} outcomes with no weights, and the "
                f"{_COMPONENT} scores one scalar objective.",
                component=_COMPONENT,
                field_path="goal.weights",
                suggestion="give each outcome of the goal a weight",
            )
        names = context.surrogate.outcome_names
        missing = [name for name in goal.outcomes if name not in names]
        if missing:
            raise ConfigError(
                f"The goal optimizes {missing!r}, which the surrogate does not model.",
                component=_COMPONENT,
                field_path="goal.outcomes",
                suggestion="fit a surrogate that covers every outcome of the goal",
            )
        weights = torch.zeros(len(names), dtype=context.encoder.dtype)
        for position, name in enumerate(names):
            if name in goal.outcomes:
                weight = 1.0 if goal.weights is None else goal.weights[name]
                weights[position] = weight if goal.outcomes[name] == "maximize" else -weight
        z = NormalDist().inv_cdf(self.config.level)
        return QuantileBoundFunction(
            model=context.surrogate.model,
            z=z,
            posterior_transform=ScalarizedPosteriorTransform(weights),
        )
