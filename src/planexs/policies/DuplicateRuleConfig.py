"""The duplicate rule of the composed policy: which earlier trials a suggestion must differ
from.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from planexs.domain.TrialState import TrialState


class DuplicateRuleConfig(BaseModel):
    """What counts as a duplicate suggestion for a composed policy (specification 5.9, FR10,
    FR23).

    A policy that suggests points can suggest one that the study already holds: a design on a
    finite space (categorical parameters, integers, grids) lands twice on the same point, and
    an optimizer of a noisy acquisition can ask again for the best point it has seen. Whether
    that is wanted depends on what happened to the earlier trial, and on the problem: in a
    campaign of four or five costly experiments a repeated parameterization wastes one, while
    for a noisy outcome a replicate is how the noise is learned (specification 5.4 allows
    replicated evaluations). The rule says which earlier trials a suggestion must differ from,
    by their state. Two parameterizations are the same when every value is equal, exactly: a
    point that is merely close is not a duplicate, so in a continuous space the rule rarely
    fires.

    It is the settings of one rule, and not a registered component: it has no `type` field and
    is not in any registry, because one rule with one meaning is not a seam (specification
    3.10), like `FeasibleSamplingConfig`. A policy holds it under the name `duplicates`, and
    it is frozen: a value that has been checked does not change afterwards. The composed
    policy applies it (roadmap tasks P6-03 and P6-04); this class only says what it is.

    Attributes:
        avoid_states: The states of the earlier trials whose parameterizations a suggestion
            must not repeat, without repeats in the list and in the order of the lifecycle.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    avoid_states: tuple[TrialState, ...] = Field(
        default=(
            TrialState.pending,
            TrialState.completed,
            TrialState.failed,
            TrialState.abandoned,
        ),
        description=(
            "The states of the earlier trials whose parameterizations a suggestion must not "
            "repeat: any of 'pending' (suggested and not reported, which includes the "
            "points of the batch being built, since a point is pending from the moment it "
            "is chosen), 'completed' (evaluated, with an observation), 'failed' (the "
            "evaluation produced no observation) and 'abandoned' (withdrawn by the caller). "
            "Each state is listed at most once, and the order of the list does not matter: "
            "it is stored in the order of the lifecycle. An empty list allows every "
            "duplicate. A suggestion is a duplicate of a trial when every value of its "
            "parameterization equals the trial's, exactly. The default lists all four "
            "states: a study never suggests the same experiment twice, which is what a "
            "campaign of a few costly experiments wants, and which is what a caller who is "
            "told that a trial failed or was abandoned expects not to be asked for again. "
            "For a noisy outcome, where replicates are wanted, leave 'completed' out: "
            "['pending', 'failed', 'abandoned']."
        ),
    )

    @field_validator("avoid_states", mode="after")
    @classmethod
    def _requireEachStateOnce(cls, states: tuple[TrialState, ...]) -> tuple[TrialState, ...]:
        """Refuses a state that is listed twice and puts the states in the lifecycle order.

        Args:
            states: The states as validated, in the order the caller wrote them.

        Returns:
            The same states, in the order of `TrialState`, so that two lists with the same
            meaning are equal and write the same resolved configuration.

        Raises:
            ValueError: naming the field and the repeated states, if a state is listed twice.
                A repeated state is more likely a mistake than a wish.
        """
        repeated = sorted({state.value for state in states if states.count(state) > 1})
        if repeated:
            raise ValueError(
                f"avoid_states lists {', '.join(map(repr, repeated))} more than once: list "
                "each state once"
            )
        order = list(TrialState)
        return tuple(sorted(states, key=order.index))
