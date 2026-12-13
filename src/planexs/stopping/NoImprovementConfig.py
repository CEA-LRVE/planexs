"""The configuration schema of the `no_improvement_v1` stopping criterion."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class NoImprovementConfig(ComponentConfig):
    """The configuration of the `no_improvement_v1` stopping criterion: stop when the best
    observed value has stopped improving (specification 5.10, FR28).

    It is the stored form of the criterion (what a configuration file says, as in
    `stopping: [{type: no_improvement_v1, window: 20, min_relative_improvement: 0.01}]`), and
    `NoImprovement.fromConfig` builds the criterion from it (specification 5.12). Everything
    that says what is better is read from the goal: the outcome, its direction and its weight.
    Three settings are policy values of the criterion: how long a plateau must last, how small
    an improvement still counts as none, and whether the outcome constraints of the goal decide
    which trials can hold the best value.

    Attributes:
        type: The registered name, always `"no_improvement_v1"`.
        window: The number of completed trials over which the best value must have improved.
        min_relative_improvement: The relative amount that the best value must have improved by
            over the window, for the study to count as still improving.
        respect_outcome_constraints: Whether only trials that meet the goal's outcome
            constraints can hold the best value.
    """

    type: Literal["no_improvement_v1"] = Field(
        default="no_improvement_v1",
        description=(
            "The registered name of this stopping criterion, always 'no_improvement_v1'. It "
            "selects the 'no_improvement_v1' entry of the 'stopping' registry, so that a "
            "stored criterion says which one it is (specification 5.10). It is the only value "
            "the field accepts."
        ),
    )
    window: int = Field(
        ge=1,
        strict=True,
        description=(
            "The length of the plateau, in completed trials: the criterion says to stop when "
            "the best observed value has not improved by more than 'min_relative_improvement' "
            "over the last 'window' completed trials, that is, when the best value now is not "
            "better than the best value before those trials by more than that amount. Only "
            "completed trials count, in the order of the history, so a failed, abandoned or "
            "pending trial neither fills the window nor resets it. The criterion needs more "
            "than 'window' completed trials to answer, because it compares with what was best "
            "before the window, and it says to continue until then. A whole number of at least"
            " 1, written as an integer: a boolean, a float (5.0 as well as 2.5) and a string "
            "are refused. It has no default: how long a plateau must last before the study is "
            "done depends on what an evaluation costs, how noisy the outcome is and how many "
            "parameters are searched, which no library default could know, and a window that "
            "nobody chose would silently end a study too early or never."
        ),
    )
    min_relative_improvement: float = Field(
        default=0.0,
        ge=0.0,
        strict=True,
        allow_inf_nan=False,
        description=(
            "How much the best observed value must have improved over the window to count as "
            "an improvement, as a fraction of the magnitude of the best value before the "
            "window, without a unit. The best value has improved when its gain is strictly "
            "more than this fraction times the absolute value it had before the window, so 0.0"
            " counts any better value and 0.01 asks for a gain of more than 1 percent of what "
            "was best before. When the best value before the window is exactly 0 the gain is "
            "compared with 0, so any better value counts, whatever this setting says. For a "
            "goal that weights several outcomes the value is the weighted score of the goal, a"
            " higher score being better. A finite number of 0 or more, with no upper bound "
            "(2.0 asks for a gain of more than twice the magnitude). The default is 0.0: it is"
            " the plainest reading of 'improved', any better value, and with it the criterion "
            "only stops a study whose best value has not moved at all, which is the safe side "
            "for a criterion that ends a study. A noisy outcome, where a lucky draw can beat "
            "the best by a hair, needs a positive value."
        ),
    )
    respect_outcome_constraints: bool = Field(
        default=True,
        strict=True,
        description=(
            "Whether only the trials whose observed values meet every outcome constraint of "
            "the goal can hold the best value, a flag. When True, a trial that measured a "
            "throughput under its floor is passed over however good its yield, so a study that"
            " only improves by breaking a limit counts as not improving, and while no "
            "completed trial meets the constraints there is no best value and the criterion "
            "says to continue. When False the constraints are ignored and the best observed "
            "value counts. It has no effect on a goal with no outcome constraints. The default"
            " is True, the default of the best-point analyses: the best value that this "
            "criterion follows is then the value of the best point that the study reports "
            "(FR15)."
        ),
    )
