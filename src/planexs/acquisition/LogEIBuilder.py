"""The `log_ei_v1` acquisition: the analytic log expected improvement."""

from __future__ import annotations

from typing import Any, assert_never

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.acquisition.objective import ScalarizedPosteriorTransform
from botorch.models.model import Model
from torch import Tensor

from planexs.acquisition.AbstractAcquisitionBuilder import AbstractAcquisitionBuilder
from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.AcquisitionContextError import AcquisitionContextError
from planexs.acquisition.baselinePoints import baselinePoints
from planexs.acquisition.LogEIConfig import IncumbentRule, LogEIConfig
from planexs.acquisition.objectiveWeights import objectiveWeights
from planexs.acquisition.observedOutcomes import observedOutcomes
from planexs.acquisition.registerAcquisition import registerAcquisition
from planexs.acquisition.requireOptimizeGoalConfig import requireOptimizeGoalConfig

#: Who the errors of this module are about.
_COMPONENT = "acquisition 'log_ei_v1'"


@registerAcquisition(
    "log_ei_v1",
    config=LogEIConfig,
    description="Analytic log expected improvement for a goal that optimizes one objective.",
    needs=frozenset({"goal:optimize", "objectives:single", "posterior:gaussian"}),
    supports=frozenset({"acquisition:differentiable"}),
)
class LogEIBuilder(AbstractAcquisitionBuilder[LogEIConfig]):
    """The analytic log expected improvement (BoTorch's `LogExpectedImprovement`) of a goal
    that optimizes one objective (specification 5.8, FR4).

    The expected improvement of a candidate is the average amount by which its outcome beats
    the incumbent, the best value reached so far, under the posterior of the model. It is
    computed in closed form from the mean and the standard deviation of the posterior at the
    candidate, which needs the posterior to be Gaussian (`posterior:gaussian`), and its
    logarithm is taken in a numerically robust way: in a region where an improvement is
    virtually impossible the plain function underflows to a flat zero with no gradient, and
    the logarithm keeps a usable value and gradient there, so an optimizer can climb out of it
    (Ament et al., 2023). The acquisition is differentiable in the candidate
    (`acquisition:differentiable`).

    **The objective.** The goal says what is optimized, as for every acquisition of one
    objective (`requireOptimizeGoalConfig`, `objectiveWeights`): one outcome in a direction, or
    several that the goal's weights combine into one, and a model that has more outcomes than
    the goal optimizes is read through the ones it names. The directions are in the weights of
    a scalarizing transform, so the engine always maximizes: a minimized outcome is negated,
    and the incumbent is the smallest observed value of it, negated. A Pareto goal, several
    outcomes with no weights, has no single objective and is refused, and the capability tags
    say so first: the entry needs `objectives:single`, which such a goal does not support.

    **The incumbent** is chosen by the `incumbent` rule of the configuration: the best
    observed value, or the best posterior mean at the observed points. Either is the best of
    the objective over the observations of the model, which are read from the native model as
    the build context holds none (`baselinePoints` for the points, `observedOutcomes` for the
    values).

    **What it does not do.** It takes no account of the points that were chosen and not
    evaluated yet: an analytic acquisition cannot (BoTorch refuses `X_pending` for it), so the
    entry does not declare `pending:supported`, and the pending points of the context are
    ignored. A batch of this acquisition is therefore not a set of points chosen to
    complement each other, and the policy says so when it builds one. It does not enforce
    limits on observed outcomes either, so the entry does not declare
    `outcome_constraints:supported`, and a goal with outcome constraints is refused when the
    study is built (`qlog_nei_v1` is the entry to use for one). It scores one candidate at a
    time (BoTorch's `q = 1`), as the optimizers that build a batch sequentially call it.
    """

    def build(self, context: AcquisitionBuildContext) -> AcquisitionFunction:
        """Builds the log expected improvement for the surrogate and the goal of the context.

        Args:
            context: The surrogate and the goal. The pending points are not used (see the
                class docstring), the reference set is not needed and the generator is not
                drawn from.

        Returns:
            A BoTorch `LogExpectedImprovement` over the native model of the surrogate. It
            maximizes the objective of the goal, through a scalarizing posterior transform,
            with the incumbent that the configuration chooses (in the units of that
            transformed outcome, so negated for an outcome that is minimized).

        Raises:
            ConfigError: if the goal is not an optimize goal, or has several outcomes and no
                weights, so that its objective is not a single scalar.
            AcquisitionContextError: if the surrogate does not model an outcome that the goal
                optimizes, the native model holds no observed data to read the incumbent from,
                or the incumbent is not finite.
        """
        goal_config = requireOptimizeGoalConfig(context, _COMPONENT)
        weights = objectiveWeights(
            goal_config,
            context.surrogate.outcome_names,
            dtype=context.encoder.dtype,
            device=context.generator.device,
            component=_COMPONENT,
        )
        transform = ScalarizedPosteriorTransform(weights)
        model = context.surrogate.model
        best_f = _incumbent(self.config.incumbent, model, transform)
        if not bool(torch.isfinite(best_f)):
            raise AcquisitionContextError(
                f"The incumbent chosen by the rule {self.config.incumbent!r} is not finite: "
                f"{float(best_f)!r}.",
                component=_COMPONENT,
                field_path="incumbent",
                suggestion="refit the surrogate on finite observations",
            )
        return LogExpectedImprovement(
            model=model,
            best_f=best_f,
            # The directions are in the weights, so the engine always maximizes.
            posterior_transform=transform,
            maximize=True,
        )


def _incumbent(
    rule: IncumbentRule, model: Model, transform: ScalarizedPosteriorTransform
) -> Tensor:
    """The incumbent that a rule picks, in the units of the transformed objective.

    Args:
        rule: The named rule of the configuration.
        model: The native model, which holds the observations.
        transform: The transform that reads the objective from the outputs of the model.

    Returns:
        A scalar tensor, the largest value of the objective: over the observations for
        `best_observed`, over the posterior mean at the observed points for
        `best_posterior_mean`. The objective is the one that is maximized, so a minimized
        outcome is negated.

    Raises:
        AcquisitionContextError: if the observations of the model cannot be read.
    """
    baseline = baselinePoints(model)
    # The transform lives where the observations do, whatever device the weights were made on.
    transform.to(device=baseline.device, dtype=baseline.dtype)
    if rule == "best_observed":
        return transform.evaluate(observedOutcomes(model, baseline)).max()
    if rule == "best_posterior_mean":
        with torch.no_grad():
            # `(n, 1, d)` is n batches of one point, so that the model gives the marginal of
            # each point and the cost stays linear in n.
            posterior: Any = model.posterior(
                baseline.unsqueeze(1), posterior_transform=transform
            )
            mean: Tensor = posterior.mean
            return mean.max()
    assert_never(rule)
