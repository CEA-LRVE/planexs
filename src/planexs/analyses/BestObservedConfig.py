"""The configuration schema of the `best_observed_v1` analysis."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class BestObservedConfig(ComponentConfig):
    """The configuration of the `best_observed_v1` analysis: the best completed trial by
    observed value (specification 5.10).

    It is the stored form of the analysis (what a configuration file says), and
    `BestObserved.fromConfig` builds the analysis from it (specification 5.12). Everything
    that says what is best is read from the goal: the outcomes, their directions and their
    weights. One setting is a policy value of the analysis: whether the outcome constraints of
    the goal decide which trials may be the answer.

    Attributes:
        type: The registered name, always `"best_observed_v1"`.
        respect_outcome_constraints: Whether only trials that meet the goal's outcome
            constraints can be the best point.
    """

    type: Literal["best_observed_v1"] = Field(
        default="best_observed_v1",
        description=(
            "The registered name of this analysis, always 'best_observed_v1'. It selects the "
            "'best_observed_v1' entry of the 'analysis' registry, so that a stored analysis "
            "says which one it is (specification 5.10). It is the only value the field "
            "accepts."
        ),
    )
    respect_outcome_constraints: bool = Field(
        default=True,
        strict=True,
        description=(
            "Whether only the trials whose observed values meet every outcome constraint of "
            "the goal can be the best point, a flag. When True, a trial that measured a "
            "throughput under its floor is passed over however good its yield, and if no "
            "completed trial meets the constraints the answer is empty (with the counts that "
            "say so). When False the constraints are ignored and the best observed value "
            "wins, which shows what the constraints cost. It has no effect on a goal with no "
            "outcome constraints. The default is True: a best point that breaks a limit the "
            "caller stated is not an answer to the goal (FR15), and this is what the study "
            "reports as the best feasible point."
        ),
    )
