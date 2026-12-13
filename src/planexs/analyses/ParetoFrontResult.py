"""The result of the Pareto-front analysis: the trade-off between the outcomes of a goal."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from planexs.analyses.AnalysisResult import AnalysisResult
from planexs.analyses.FrontObjective import FrontObjective
from planexs.analyses.FrontObjectives import FrontObjectives
from planexs.analyses.nonDominatedMask import nonDominatedMask
from planexs.analyses.ParetoPoint import ParetoPoint


class ParetoFrontResult(AnalysisResult):
    """The Pareto front of a multi-objective optimize goal, and what it is a front of
    (specification 5.10; FR2, FR15).

    The front is the set of points that no other point beats in every objective at once: from
    any point of it, doing better on one outcome costs something on another. It is the answer
    to a goal that names several outcomes and prefers none of them, as the best point is the
    answer to a goal with one objective.

    **What it is a front of** is told by the result itself, never left to be guessed
    (specification 3.11). `objectives` lists the outcomes and their directions. `source` says
    what the points were compared by: `"observed"`, what each trial measured, or
    `"posterior_mean"`, the mean that the surrogate predicts at the point, for the latent
    function with no observation noise, in the units of the outcomes (and then every point
    carries the standard deviation of that belief).

    **An empty front is an answer.** A study with no completed trial has no front, and so has
    one in which no trial meets the outcome constraints of the goal. The result then has no
    points, and the counts say why: `n_completed` is the number of completed trials that were
    looked at and `n_feasible` how many of them met the constraints. Any other result has at
    least one point, since a finite set of points always has one that nothing beats.

    **Ties.** Points with exactly the same values do not dominate each other, so each is on the
    front, and a trial that measured exactly what an earlier one measured is listed beside it.
    A tie is an exact equality of the numbers, not a tolerance.

    **Order.** The points are in the order of their first trial, which is the order the trials
    were made, and the same for every call on the same history.

    A result is checked when it is built: the points are on the front of the objectives (no
    point dominates another), each holds the value of every objective, the trials are listed
    once, and the counts agree with the points. A stored result that was edited so that it no
    longer is a front does not load. It is frozen, so it can be compared, hashed and written as
    JSON with `toDict`.

    Attributes:
        source: What the points were compared by: `"observed"` or `"posterior_mean"`.
        objectives: The outcomes the front trades off, each with its direction, in the order
            the goal names them. There is at least one, and the outcomes are distinct.
        n_completed: The completed trials that were looked at, a non-negative integer.
        n_feasible: How many of them met the outcome constraints of the goal under the values
            that the front is made of (all of them if the constraints were not applied). Never
            more than `n_completed`.
        points: The points of the front, in the order of their first trial. Empty if no trial
            was feasible.
    """

    source: Literal["observed", "posterior_mean"]
    objectives: tuple[FrontObjective, ...] = Field(min_length=1)
    n_completed: int = Field(ge=0, strict=True)
    n_feasible: int = Field(ge=0, strict=True)
    points: tuple[ParetoPoint, ...] = ()

    @property
    def trial_ids(self) -> tuple[int, ...]:
        """The identifiers of every trial that is on the front, in ascending order (a
        flattening of the stored points: cheap, snake_case).

        Returns:
            The identifiers, each once. Empty for an empty front.
        """
        return tuple(sorted(trial_id for point in self.points for trial_id in point.trial_ids))

    @model_validator(mode="after")
    def _requireAFront(self) -> Self:
        """Checks that the pieces of the result describe one front.

        Returns:
            The result itself.

        Raises:
            ValueError: naming the field, if an objective outcome is repeated, `n_feasible`
                exceeds `n_completed`, there are points when no trial was feasible or none
                when some was, the trials of the points are more than the feasible ones or are
                repeated, the points are not in the order of their first trial, a point lacks
                the value of an objective, a point has a standard deviation for observed
                values or none for posterior means, or a point dominates another.
        """
        names = [objective.outcome for objective in self.objectives]
        if len(set(names)) != len(names):
            raise ValueError(f"objectives has a repeated outcome: {names!r}")
        if self.n_feasible > self.n_completed:
            raise ValueError(
                f"n_feasible is {self.n_feasible}, more than n_completed "
                f"({self.n_completed}): the feasible trials are some of the completed ones"
            )
        if bool(self.points) != (self.n_feasible > 0):
            raise ValueError(
                f"There are {len(self.points)} points and n_feasible is {self.n_feasible}: "
                "the front is empty exactly when no trial is feasible, since a set of points "
                "that is not empty has a point that nothing beats"
            )
        for position, point in enumerate(self.points):
            missing = [name for name in names if name not in point.values]
            if missing:
                raise ValueError(
                    f"points[{position}] has no value for the objectives {missing!r}: a point "
                    "holds the value of every objective"
                )
            if self.source == "observed" and point.std is not None:
                raise ValueError(
                    f"points[{position}] has std, but the source is 'observed': a measured "
                    "value has no posterior standard deviation"
                )
            if self.source == "posterior_mean" and point.std is None:
                raise ValueError(
                    f"points[{position}] has no std, but the source is 'posterior_mean': a "
                    "predicted value comes with its posterior standard deviation"
                )
        listed = [trial_id for point in self.points for trial_id in point.trial_ids]
        if len(set(listed)) != len(listed):
            raise ValueError(
                "A trial is on the front once, but the points list the trials "
                f"{sorted(listed)!r}"
            )
        if len(listed) > self.n_feasible:
            raise ValueError(
                f"The points stand for {len(listed)} trials, more than n_feasible "
                f"({self.n_feasible}): the front is made of feasible trials"
            )
        firsts = [point.trial_ids[0] for point in self.points]
        if firsts != sorted(firsts):
            raise ValueError(
                f"points must be in the order of their first trial, but the first trials are "
                f"{firsts!r}"
            )
        objectives = FrontObjectives(
            directions=tuple((o.outcome, o.direction) for o in self.objectives)
        )
        flags = nonDominatedMask([objectives.signed(point.values) for point in self.points])
        dominated = [position for position, flag in enumerate(flags) if not flag]
        if dominated:
            raise ValueError(
                f"points {dominated!r} are dominated by another point of the result: every "
                "point of a front is one that no other point beats in every objective"
            )
        return self
