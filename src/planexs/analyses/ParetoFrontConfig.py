"""The configuration schema of the `pareto_front_v1` analysis."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class ParetoFrontConfig(ComponentConfig):
    """The configuration of the `pareto_front_v1` analysis: the non-dominated completed trials
    of a multi-objective goal (specification 5.10).

    It is the stored form of the analysis (what a configuration file says), and
    `ParetoFront.fromConfig` builds the analysis from it (specification 5.12). What the front
    is of is read from the goal: the outcomes and their directions. Two settings are policy
    values of the analysis itself: whether the front is of what was measured or of what the
    surrogate predicts, and whether the outcome constraints of the goal decide which trials
    may be on it.

    Attributes:
        type: The registered name, always `"pareto_front_v1"`.
        source: The values the trials are compared by: `"observed"` or `"posterior_mean"`.
        respect_outcome_constraints: Whether only trials that meet the goal's outcome
            constraints can be on the front.
    """

    type: Literal["pareto_front_v1"] = Field(
        default="pareto_front_v1",
        description=(
            "The registered name of this analysis, always 'pareto_front_v1'. It selects the "
            "'pareto_front_v1' entry of the 'analysis' registry, so that a stored analysis "
            "says which one it is (specification 5.10). It is the only value the field "
            "accepts."
        ),
    )
    source: Literal["observed", "posterior_mean"] = Field(
        default="observed",
        description=(
            "The values by which the completed trials are compared. 'observed' compares what "
            "each trial measured, so the front is the set of trials that no other trial beat "
            "in every objective, costs nothing to compute and never asks for a surrogate. "
            "'posterior_mean' compares what the surrogate predicts at the point of each "
            "trial, for the latent function with no observation noise, in the units of the "
            "outcomes: with noisy measurements the model's belief is a better estimate of "
            "what a configuration gives than the single measurement that happened to come "
            "out well, and a parameterization evaluated several times is one point. It needs "
            "a surrogate that gives a normal marginal at each point "
            "('posterior:marginal_normal'), which the compatibility check verifies. The "
            "default is 'observed': it needs no model, and it reports only what was "
            "measured, which is what a caller who wants to deploy a measured configuration "
            "expects."
        ),
    )
    respect_outcome_constraints: bool = Field(
        default=True,
        strict=True,
        description=(
            "Whether only the trials whose values meet every outcome constraint of the goal "
            "can be on the front, a flag. The values judged are those the front is made of: "
            "the measured ones for 'observed' and the posterior means for 'posterior_mean'. "
            "When True, a trial that breaks a limit is set aside before the comparison, so a "
            "feasible trial that only an infeasible one beats is on the front, and if no "
            "trial meets the constraints the front is empty (with the counts that say so). "
            "When False the constraints are ignored, which shows what they cost. It has no "
            "effect on a goal with no outcome constraints. The default is True: a point that "
            "breaks a limit the caller stated is not an answer to the goal (FR15), the same "
            "rule as the best-point analyses."
        ),
    )
