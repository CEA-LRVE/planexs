"""Fakes shared by the tests of the Pareto-front analysis (roadmap task P7-03).

The analysis is tested over a problem with two real parameters in `[0, 1]` and two
continuous outcomes, a `yield` to maximize and a `cost` to minimize, so that the direction of
each objective is exercised in every test. The fronts are worked out by hand from the numbers
in the test, never by the code under test. The posterior-mean mode is tested through a real
`Surrogate` over a fake native model (`best_point_fakes`), whose mean is a known function of
the point.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from analysis_fakes import CountingProvider
from best_point_fakes import (
    buildAnalysis,
    completedTrial,
    makeGoal,
    makeProblem,
    makeState,
    point,
)

from planexs.analyses.ParetoFrontResult import ParetoFrontResult
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.goals.AbstractGoal import AbstractGoal

#: The registered name of the analysis.
NAME = "pareto_front_v1"

#: The outcomes of the default problem.
OUTCOMES = ("yield", "cost")

#: What the default goal wants of them: the yield high and the cost low.
DIRECTIONS = {"yield": "maximize", "cost": "minimize"}


def frontProblem(outcomes: Sequence[str] = OUTCOMES) -> Problem:
    """The default problem: two real parameters and the given continuous outcomes."""
    return makeProblem(outcomes)


def frontGoal(
    directions: Mapping[str, str] | None = None,
    *,
    constraints: Sequence[tuple[str, str, float]] = (),
) -> AbstractGoal[Any]:
    """An optimize goal with no weights: maximize the yield, minimize the cost by default."""
    return makeGoal(
        dict(DIRECTIONS if directions is None else directions), constraints=constraints
    )


def trialOf(trial_id: int, yield_: float, cost: float, **others: float) -> Trial:
    """A completed trial 0, 1, ... at its own point, that measured the given yield and cost."""
    return completedTrial(
        trial_id,
        point(0.1 * (trial_id + 1), 0.5),
        **{"yield": yield_, "cost": cost},
        **others,
    )


def history(*pairs: tuple[float, float]) -> list[Trial]:
    """Completed trials 0, 1, ... that measured these `(yield, cost)` pairs."""
    return [trialOf(index, yield_, cost) for index, (yield_, cost) in enumerate(pairs)]


def runFront(
    trials: Sequence[Trial],
    *,
    goal: AbstractGoal[Any] | None = None,
    problem: Problem | None = None,
    provider: CountingProvider | None = None,
    history_version: int = 9,
    **fields: Any,
) -> ParetoFrontResult:
    """Builds the analysis as a study does and runs it on a state made of `trials`."""
    bound_goal = frontGoal() if goal is None else goal
    bound_problem = frontProblem() if problem is None else problem
    state = makeState(
        trials, goal=bound_goal, problem=bound_problem, history_version=history_version
    )
    analysis = buildAnalysis(NAME, goal=bound_goal, problem=bound_problem, **fields)
    result = analysis.compute(state, CountingProvider() if provider is None else provider)
    assert isinstance(result, ParetoFrontResult)
    return result
