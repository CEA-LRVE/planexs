"""Problems, goals, policy configurations and a fake policy for the tests of the study
(roadmap task P6-09)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field, JsonValue, create_model

from planexs import Categorical, Real, SearchSpace
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.goals.LevelSetGoal import LevelSetGoal
from planexs.goals.LevelSetGoalConfig import LevelSetGoalConfig
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.policies.AbstractPolicy import AbstractPolicy
from planexs.policies.registerPolicy import registerPolicy


def problemOf(
    *outcomes: Outcome, categorical: bool = False, parameters: list[Any] | None = None
) -> Problem:
    """A problem over one range (and one categorical parameter if asked) and the outcomes
    given, which are one continuous outcome `y` by default."""
    space = parameters or [Real("x", 0.0, 1.0)]
    if categorical:
        space = [*space, Categorical("kind", ["a", "b", "c"])]
    return Problem(
        search_space=SearchSpace(space),
        outcomes=list(outcomes) or [Outcome(name="y", type="continuous")],
    )


def continuous(*names: str) -> list[Outcome]:
    """Continuous outcomes with the given names."""
    return [Outcome(name=name, type="continuous") for name in names]


def maximize(*names: str) -> OptimizeGoal:
    """An optimize goal that maximizes the named outcomes (`y` by default)."""
    return OptimizeGoal(
        OptimizeGoalConfig(outcomes=dict.fromkeys(names or ("y",), "maximize"))
    )


def levelSet(outcome: str = "y", level: float = 0.5) -> LevelSetGoal:
    """A level-set goal on one outcome."""
    return LevelSetGoal(LevelSetGoalConfig(outcome=outcome, level=level))


def explore(*outcomes: str) -> ExploreGoal:
    """An explore goal over the named outcomes (all of them by default)."""
    return ExploreGoal(
        ExploreGoalConfig(outcomes=list(outcomes)) if outcomes else ExploreGoalConfig()
    )


def composed(**components: dict[str, Any]) -> dict[str, Any]:
    """A configuration of the composed policy over real components, one or more replaced.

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


def defineRecordingPolicy(name: str = "recording_v1") -> type[AbstractPolicy[Any]]:
    """Registers an opaque policy that records how the study built it.

    Call it inside a test that uses `isolatedPolicyKind`: a registered name is permanent. The
    class has a `calls` list, to which each call of its builder appends the arguments it got.
    It supports continuous outcomes and nothing else, so a categorical parameter is a need that
    it does not meet.

    Args:
        name: The registered name.

    Returns:
        The registered class.
    """
    schema: type[ComponentConfig] = create_model(
        "RecordingConfig",
        __base__=ComponentConfig,
        type=(Literal[name], Field(default=name, description="The registered name.")),  # type: ignore[valid-type]
        note=(str, Field(default="n", description="A setting, so that a default exists.")),
    )
    built: list[dict[str, Any]] = []

    @registerPolicy(
        name,
        config=schema,
        description="A policy that records how it was built.",
        supports=frozenset({"outcome_kind:continuous"}),
    )
    class Recording(AbstractPolicy[Any]):
        """A policy that is only ever built, never asked."""

        calls = built

        @classmethod
        def fromConfig(
            cls,
            config: Any,
            *,
            problem: Problem,
            goal: AbstractGoal[Any],
            runtime: RuntimeConfig,
        ) -> Recording:
            built.append(
                {"config": config, "problem": problem, "goal": goal, "runtime": runtime}
            )
            return cls(config)

        def suggest(self, view: Any, n: int) -> list[Any]:
            raise AssertionError("the construction tests never ask")

        def exportState(self) -> dict[str, JsonValue]:
            return {}

        def importState(self, state: Mapping[str, JsonValue]) -> None:
            raise AssertionError("the construction tests never import")

    return Recording
