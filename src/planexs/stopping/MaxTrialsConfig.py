"""The configuration schema of the `max_trials_v1` stopping criterion."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class MaxTrialsConfig(ComponentConfig):
    """The configuration of the `max_trials_v1` stopping criterion: stop when the completed
    trials reach a count (specification 5.10, FR28).

    It is the stored form of the criterion (what a configuration file says, as in
    `stopping: [{type: max_trials_v1, n_trials: 60}]`), and `MaxTrials.fromConfig` builds the
    criterion from it (specification 5.12). Its one setting is a policy value, the budget.

    Attributes:
        type: The registered name, always `"max_trials_v1"`.
        n_trials: The number of completed trials at which the criterion says to stop.
    """

    type: Literal["max_trials_v1"] = Field(
        default="max_trials_v1",
        description=(
            "The registered name of this stopping criterion, always 'max_trials_v1'. It "
            "selects the 'max_trials_v1' entry of the 'stopping' registry, so that a stored "
            "criterion says which one it is (specification 5.10). It is the only value the "
            "field accepts."
        ),
    )
    n_trials: int = Field(
        ge=1,
        strict=True,
        description=(
            "The budget, in completed trials: the criterion says to stop when the study has "
            "this many completed trials or more. Only completed trials count, so a failed, "
            "abandoned or pending trial does not use any of the budget, and data attached "
            "from outside counts as soon as it is completed. A whole number of at least 1, "
            "written as an integer: a boolean, a float (60.0 as well as 2.5) and a string are "
            "refused. It has no default: what an evaluation costs "
            "and how many the caller can afford are facts about the caller's problem, which "
            "no library default could know, and a budget that nobody chose would silently "
            "end a study too early or never."
        ),
    )
