"""Picks the best of a list of ranked points for an optimize goal."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from planexs.analyses.BestPointResult import BestPointResult
from planexs.analyses.RankedPoint import RankedPoint
from planexs.analyses.ScalarObjective import ScalarObjective


def selectBestPoint(
    points: Sequence[RankedPoint],
    objective: ScalarObjective,
    *,
    analysis: str,
    source: Literal["observed", "posterior_mean"],
    history_version: int,
) -> BestPointResult:
    """Admits the points that meet the goal's constraints and answers with the best of them
    (specification 5.10).

    The points that do not meet every outcome constraint of the objective are set aside, and
    the rest are scored (`ScalarObjective.score`: a higher score is better, whichever the
    direction of the outcomes). The best score wins. If several points have exactly the same
    best score, the first of them in `points` wins, so the order the caller gives is the order
    of preference among equals: the analyses list the trials in the order they were made, and
    then the candidates that were never evaluated, so a trial is preferred to a candidate and
    an earlier trial to a later one. Every trial at the best score is reported in the result,
    so the choice among equals is visible and never hidden.

    No point at all, or none that is admitted, is an answer with no point: the result is empty
    and its counts say why.

    Args:
        points: The points to rank, in the order of preference among equals. Each holds a value
            for every outcome the objective reads.
        objective: The scalar objective and the limits of the goal.
        analysis: The registered name of the analysis, for the result.
        source: What the values of the points describe, for the result.
        history_version: The version of the history the points were made from, for the result.

    Returns:
        The result. `n_completed` is the number of trials that the points stand for, and
        `n_feasible` the number of those that were admitted.
    """
    n_completed = sum(len(point.trial_ids) for point in points)
    admitted = [point for point in points if objective.isFeasible(point.values)]
    n_feasible = sum(len(point.trial_ids) for point in admitted)
    if not admitted:
        return BestPointResult(
            analysis=analysis,
            history_version=history_version,
            source=source,
            n_completed=n_completed,
            n_feasible=n_feasible,
        )
    scores = [objective.score(point.values) for point in admitted]
    best_score = max(scores)
    winner = admitted[scores.index(best_score)]
    tied = sorted(
        trial_id
        for point, score in zip(admitted, scores, strict=True)
        if score == best_score
        for trial_id in point.trial_ids
    )
    return BestPointResult(
        analysis=analysis,
        history_version=history_version,
        source=source,
        n_completed=n_completed,
        n_feasible=n_feasible,
        trial_id=min(winner.trial_ids) if winner.trial_ids else None,
        tied_trial_ids=tuple(tied),
        parameters=winner.parameters,
        values=winner.values,
        std=winner.std,
    )
