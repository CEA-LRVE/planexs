"""Fakes shared by the tests of `no_improvement_v1` (roadmap task P7-09).

The criterion reads the trials and the goal of a state and nothing else, so the tests build
real states over a real problem and real optimize goals, and the expected answers are worked
out by hand from the numbers written in each test, never by the code under test. A history is
written as a list of numbers, one completed trial for each.

Kept in a module of its own and not in `conftest.py`, so that the test files can import what is
not a fixture.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import planexs.stopping  # noqa: F401  (registers the criteria)
from planexs import Real, SearchSpace
from planexs.analyses.AnalysisState import AnalysisState
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RngTree import RngTree
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Observation import Observation
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.goals.OutcomeConstraint import OutcomeConstraint
from planexs.stopping.NoImprovement import NoImprovement
from planexs.stopping.stoppingRegistry import stoppingRegistry

#: The outcomes of the default problem: a yield to optimize and a throughput to constrain.
OUTCOMES = ("yield", "qps")

#: Where every trial of these tests was evaluated: the criterion never reads the parameters.
PARAMETERS = {"x0": 0.25, "x1": 0.5}


def makeProblem(outcomes: Sequence[str] = OUTCOMES) -> Problem:
    """A problem with two real parameters in `[0, 1]` and the given continuous outcomes."""
    return Problem(
        search_space=SearchSpace([Real("x0", 0.0, 1.0), Real("x1", 0.0, 1.0)]),
        outcomes=[Outcome(name=name, type="continuous") for name in outcomes],
    )


def makeGoal(
    outcomes: Mapping[str, str] | None = None,
    *,
    weights: Mapping[str, float] | None = None,
    constraints: Sequence[tuple[str, str, float]] = (),
) -> AbstractGoal[Any]:
    """An optimize goal.

    Args:
        outcomes: Maps each optimized outcome to its direction. `None` means maximizing
            `yield`.
        weights: The scalarizing weights, or `None`.
        constraints: The outcome constraints, as `(outcome, comparator, bound)`.
    """
    config = OptimizeGoalConfig(
        outcomes=dict({"yield": "maximize"} if outcomes is None else outcomes),
        weights=None if weights is None else dict(weights),
        outcome_constraints=[
            OutcomeConstraint(outcome=name, comparator=comparator, bound=bound)  # type: ignore[arg-type]
            for name, comparator, bound in constraints
        ],
    )
    return OptimizeGoal.fromConfig(config)


def completed(trial_id: int, **values: float) -> Trial:
    """A completed trial that observed the given value of each outcome."""
    return Trial(
        id=trial_id,
        parameters=dict(PARAMETERS),
        state=TrialState.completed,
        observation=Observation(values=values),
    )


def unfinished(trial_id: int, state: TrialState) -> Trial:
    """A pending, failed or abandoned trial, with what that state needs."""
    assert state is not TrialState.completed
    reason = "it broke" if state is TrialState.failed else None
    return Trial(id=trial_id, parameters=dict(PARAMETERS), state=state, reason=reason)


def yields(values: Sequence[float]) -> list[Trial]:
    """One completed trial for each number, which is its `yield`, with consecutive ids."""
    return [completed(index, **{"yield": value}) for index, value in enumerate(values)]


def makeState(
    trials: Sequence[Trial],
    *,
    goal: AbstractGoal[Any] | None = None,
    problem: Problem | None = None,
    history_version: int = 0,
    ask_index: int = 0,
) -> AnalysisState:
    """A state over the default problem and a maximize-`yield` goal, unless others are
    given.
    """
    return AnalysisState(
        problem=makeProblem() if problem is None else problem,
        goal=makeGoal() if goal is None else goal,
        trials=list(trials),
        history_version=history_version,
        ask_index=ask_index,
        random_sources=RngTree(7),
    )


def makeCriterion(
    window: int,
    *,
    min_relative_improvement: float | None = None,
    respect_outcome_constraints: bool | None = None,
    goal: AbstractGoal[Any] | None = None,
) -> NoImprovement:
    """The criterion, made the way a study makes one: resolve a mapping, then call the builder.

    Args:
        window: The number of completed trials to look back over.
        min_relative_improvement: The relative amount, or `None` for the default of the schema.
        respect_outcome_constraints: The flag, or `None` for the default of the schema.
        goal: The goal the criterion is built for. `None` means maximizing `yield`.
    """
    fields: dict[str, Any] = {"type": "no_improvement_v1", "window": window}
    if min_relative_improvement is not None:
        fields["min_relative_improvement"] = min_relative_improvement
    if respect_outcome_constraints is not None:
        fields["respect_outcome_constraints"] = respect_outcome_constraints
    resolved = resolveComponent(stoppingRegistry(), fields)
    built = resolved.entry.builder(
        resolved.config,
        problem=makeProblem(),
        goal=makeGoal() if goal is None else goal,
        runtime=RuntimeConfig(),
    )
    assert isinstance(built, NoImprovement)
    return built


def answersAlong(
    criterion: NoImprovement,
    trials: Sequence[Trial],
    *,
    goal: AbstractGoal[Any] | None = None,
) -> list[bool]:
    """The answer (`stop`) of the criterion as the history grows, one trial at a time.

    Args:
        criterion: The criterion.
        trials: The whole history.
        goal: The goal of the state. `None` means maximizing `yield`.

    Returns:
        One answer for each prefix of the history, from the empty one to the whole: a list of
        `len(trials) + 1` booleans.
    """
    return [
        criterion.evaluate(makeState(trials[:count], goal=goal)).stop
        for count in range(len(trials) + 1)
    ]
