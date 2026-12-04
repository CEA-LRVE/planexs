"""Problems, goals and policy configurations shared by the tests of need resolution
(roadmap task P6-05)."""

from __future__ import annotations

from typing import Any

from planexs import Real, SearchSpace
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.goals.LevelSetGoal import LevelSetGoal
from planexs.goals.LevelSetGoalConfig import LevelSetGoalConfig
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.goals.OutcomeConstraint import OutcomeConstraint


def problemOf(
    parameters: list[Any] | None = None,
    constraints: list[Any] | None = None,
    outcomes: list[Outcome] | None = None,
) -> Problem:
    """A problem of the given parts: by default one range and one continuous outcome `y`."""
    return Problem(
        search_space=SearchSpace(parameters or [Real("x", 0.0, 1.0)], constraints),
        outcomes=outcomes or [Outcome(name="y", type="continuous")],
    )


def outcomesOf(*names: str, type: str = "continuous") -> list[Outcome]:
    """Outcomes of one kind, with the given names."""
    return [Outcome(name=name, type=type) for name in names]


def maximize(*names: str, limits: list[OutcomeConstraint] | None = None) -> OptimizeGoal:
    """An optimize goal that maximizes the named outcomes, with limits on others if given."""
    return OptimizeGoal(
        OptimizeGoalConfig(
            outcomes=dict.fromkeys(names or ("y",), "maximize"),
            outcome_constraints=limits or [],
        )
    )


def findLevel(outcome: str = "y") -> LevelSetGoal:
    """A level-set goal on one outcome."""
    return LevelSetGoal(LevelSetGoalConfig(outcome=outcome, level=0.5))


def composed(**components: dict[str, Any]) -> dict[str, Any]:
    """A configuration of the composed policy over real components, one or more replaced.

    The default is the recipe the roadmap gives for one objective: a Sobol design, a
    single-task GP, `qlog_nei_v1` and the mixed optimizer.

    Args:
        **components: A replacement for `design`, `surrogate`, `acquisition` or
            `acquisition_optimizer`, as a mapping with its `type`.
    """
    data: dict[str, Any] = {
        "type": "composed_v1",
        "design": {"type": "sobol_v1", "n_points": 8},
        "surrogate": {"type": "single_task_gp_v1"},
        "acquisition": {"type": "qlog_nei_v1"},
        "acquisition_optimizer": {"type": "botorch_mixed_v1"},
    }
    data.update(components)
    return data
