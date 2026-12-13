"""Picks the Pareto front out of a list of ranked points."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from planexs.analyses.FrontObjective import FrontObjective
from planexs.analyses.FrontObjectives import FrontObjectives
from planexs.analyses.nonDominatedMask import nonDominatedMask
from planexs.analyses.ParetoFrontResult import ParetoFrontResult
from planexs.analyses.ParetoPoint import ParetoPoint
from planexs.analyses.RankedPoint import RankedPoint


def selectParetoFront(
    points: Sequence[RankedPoint],
    objectives: FrontObjectives,
    *,
    analysis: str,
    source: Literal["observed", "posterior_mean"],
    history_version: int,
) -> ParetoFrontResult:
    """Admits the points that meet the goal's constraints and answers with the ones that no
    other admitted point dominates (specification 5.10).

    The points that do not meet every outcome constraint of the objectives are set aside
    first, and the front is taken among the rest: a feasible point that only an infeasible one
    beats is on the front. Each remaining point is turned into one number for each objective,
    with every objective maximized (`FrontObjectives.signed`), and `nonDominatedMask` keeps
    the points that nothing beats. Points with exactly the same numbers are all kept, so the
    choice among equals is the reader's and never hidden.

    No point at all, or none that is admitted, is an answer with no point: the result is empty
    and its counts say why.

    Args:
        points: The points to compare, each standing for at least one trial, with a value for
            every outcome the objectives read. They are the trials' points in the order they
            were made, so that the front is listed in that order; a point whose first trial
            is later comes later whatever its position in the list.
        objectives: The objectives of the goal, with their directions, and its outcome
            constraints.
        analysis: The registered name of the analysis, for the result.
        source: What the values of the points describe, for the result.
        history_version: The version of the history the points were made from, for the result.

    Returns:
        The result. `n_completed` is the number of trials that the points stand for, and
        `n_feasible` the number of those that were admitted.

    Raises:
        ValueError: if a point stands for no trial: a front is made of evaluated points.
    """
    if any(not point.trial_ids for point in points):
        raise ValueError(
            "Every point of a Pareto front stands for at least one trial, but a point has "
            "none: a candidate that was never evaluated is not on the front of the trials"
        )
    n_completed = sum(len(point.trial_ids) for point in points)
    admitted = [point for point in points if objectives.isFeasible(point.values)]
    n_feasible = sum(len(point.trial_ids) for point in admitted)
    flags = nonDominatedMask([objectives.signed(point.values) for point in admitted])
    front = sorted(
        (point for point, flag in zip(admitted, flags, strict=True) if flag),
        key=lambda point: min(point.trial_ids),
    )
    return ParetoFrontResult(
        analysis=analysis,
        history_version=history_version,
        source=source,
        objectives=tuple(
            FrontObjective(outcome=name, direction=direction)
            for name, direction in objectives.directions
        ),
        n_completed=n_completed,
        n_feasible=n_feasible,
        points=tuple(
            ParetoPoint(
                trial_ids=tuple(sorted(point.trial_ids)),
                parameters=point.parameters,
                values=point.values,
                std=point.std,
            )
            for point in front
        ),
    )
