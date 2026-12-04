"""Fakes for the tests of the composed policy: its configuration (roadmap task P6-02), its
design phase (roadmap task P6-03) and the resolution of its needs (roadmap task P6-05).

The composed policy nests a component of four kinds. Three of them have real components to
resolve to (the designs, the surrogates and the acquisitions of the earlier phases), and the
fourth has none until roadmap task P5-12, so these tests register a fake optimizer in the
isolated kind table. A second fake is a design whose schema has no `n_points`, which the design
contract does not require, to test the default of the switching rule where it cannot apply.
A third is a policy registered as `composed_v1` in an isolated `policy` kind, with the tags
that a test gives it: it stands for the real composed policy (registered since roadmap task
P6-03, with no tag of its own) so that the resolution of a configuration of this schema can be
tested with a policy type that declares needs or supports. Nothing here ever searches or
draws: the configuration is the unit under test.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import torch
from pydantic import Field, JsonValue, create_model
from torch import Tensor

from planexs import (
    Categorical,
    Integer,
    LinearConstraint,
    NonlinearConstraint,
    Real,
    SearchSpace,
)
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.RngTree import RngTree
from planexs.designs.AbstractDesign import AbstractDesign
from planexs.designs.DesignContext import DesignContext
from planexs.designs.registerDesign import registerDesign
from planexs.domain.Observation import Observation
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.optimizers.AbstractOptimizer import AbstractOptimizer
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.registerOptimizer import registerOptimizer
from planexs.policies.AbstractPolicy import AbstractPolicy
from planexs.policies.ComposedPolicyConfig import ComposedPolicyConfig
from planexs.policies.registerPolicy import registerPolicy
from planexs.policies.StudyStateView import StudyStateView


def _config(name: str, **fields: tuple[type, Any]) -> type[ComponentConfig]:
    """A configuration schema as real components write theirs, with the given extra fields.

    Args:
        name: The registered name, which the `type` field is pinned to.
        **fields: Extra fields, each as `(type, Field(...))`.
    """
    schema: type[ComponentConfig] = create_model(
        f"{name.title().replace('_', '')}Config",
        __base__=ComponentConfig,
        type=(Literal[name], Field(default=name, description=f"The registered name, {name}.")),  # type: ignore[valid-type]
        **fields,  # type: ignore[call-overload]
    )
    return schema


def defineFakeOptimizer(
    name: str = "fake_search_v1",
    *,
    supports: frozenset[str] = frozenset(),
) -> type[AbstractOptimizer[Any]]:
    """Registers a fake acquisition optimizer in the kind that is current.

    It has one setting, `restarts`, so that a nested optimizer has a default to write out.
    Call it inside a test that uses `isolatedPolicyKind`: a registered name is permanent.

    Args:
        name: The registered name.
        supports: The capability tags it supports.

    Returns:
        The registered class.
    """

    @registerOptimizer(
        name,
        config=_config(
            name, restarts=(int, Field(default=3, ge=1, description="How many restarts."))
        ),
        description="A fake acquisition optimizer for tests.",
        supports=supports,
    )
    class FakeSearch(AbstractOptimizer[Any]):
        """An optimizer that is only ever configured, never run."""

        def optimizePoints(self, context: OptimizerContext, n: int) -> Tensor:
            raise AssertionError("the configuration tests never search")

    return FakeSearch


def defineDesignWithoutPointCount(name: str = "countless_v1") -> type[AbstractDesign[Any]]:
    """Registers a fake design whose schema has no `n_points`, and returns its class.

    The design contract asks every design for `pointsNeeded`, and says nothing of a field
    called `n_points`, so a plugin's design may have none.

    Args:
        name: The registered name.

    Returns:
        The registered class.
    """

    @registerDesign(
        name,
        config=_config(
            name,
            spread=(float, Field(default=0.5, gt=0, description="How far the points spread.")),
        ),
        description="A fake design with no n_points, for tests.",
    )
    class Countless(AbstractDesign[Any]):
        """A design that is only ever configured, never run."""

        def pointsNeeded(self, trials: Sequence[Trial]) -> int:
            return 0

        def drawPoints(self, context: DesignContext, n: int) -> Tensor:
            raise AssertionError("the configuration tests never draw")

    return Countless


def defineDesignWithLooseCount(
    name: str = "loose_v1", count_type: type = int
) -> type[AbstractDesign[Any]]:
    """Registers a fake design whose `n_points` has no bound, and returns its class.

    The two built-in designs bound it to at least 1, but the design contract does not, so a
    plugin's design can hold `0`, a negative number or a `bool` there.

    Args:
        name: The registered name.
        count_type: The type of the `n_points` field.

    Returns:
        The registered class.
    """

    @registerDesign(
        name,
        config=_config(
            name, n_points=(count_type, Field(description="A count with no bound, for tests."))
        ),
        description="A fake design with an unbounded n_points, for tests.",
    )
    class Loose(AbstractDesign[Any]):
        """A design that is only ever configured, never run."""

        def pointsNeeded(self, trials: Sequence[Trial]) -> int:
            return 0

        def drawPoints(self, context: DesignContext, n: int) -> Tensor:
            raise AssertionError("the configuration tests never draw")

    return Loose


# --------------------------------------------------------------------------------------------
# Problems, views and trials for the design phase
# --------------------------------------------------------------------------------------------


def problemOver(space: SearchSpace) -> Problem:
    """A problem over `space` with one continuous outcome, `yield`."""
    return Problem(search_space=space, outcomes=[Outcome(name="yield", type="continuous")])


def constrainedProblem() -> Problem:
    """A mixed space with a linear and a nonlinear constraint: `x + y <= 12`, `x * y >= 4`.

    Two reals, an integer on a grid and an unordered categorical, so that snapping, one-hot
    columns and both kinds of constraint are exercised.
    """
    return problemOver(
        SearchSpace(
            [
                Real("x", 0.0, 10.0),
                Real("y", 0.0, 10.0),
                Integer("n", 1, 9),
                Categorical("kind", ["a", "b", "c"]),
            ],
            [
                LinearConstraint({"x": 1.0, "y": 1.0}, 12.0, "<="),
                NonlinearConstraint("x * y", ">=", 4.0),
            ],
        )
    )


def finiteProblem(levels: int = 3) -> Problem:
    """One categorical parameter, `kind`, with `levels` levels: the whole space is `levels`
    points, so two draws can land on the same one.
    """
    names = [chr(ord("a") + index) for index in range(levels)]
    return problemOver(SearchSpace([Categorical("kind", names)]))


def tinyRegionProblem() -> Problem:
    """Two reals in `[0, 1]` whose feasible region is a quarter disc of about 0.8% of the
    space: `x0 ** 2 + x1 ** 2 <= 0.01`.
    """
    return problemOver(
        SearchSpace(
            [Real("x0", 0.0, 1.0), Real("x1", 0.0, 1.0)],
            [NonlinearConstraint("x0 ** 2 + x1 ** 2", "<=", 0.01)],
        )
    )


def goal() -> ExploreGoal:
    """A goal the design phase never reads."""
    return ExploreGoal.fromConfig(ExploreGoalConfig())


def viewOf(
    problem: Problem,
    trials: list[Trial] | None = None,
    *,
    ask_index: int = 0,
    seed: int = 7,
    history_version: int = 0,
) -> StudyStateView:
    """A study-state view over `problem`."""
    return StudyStateView(
        problem=problem,
        goal=goal(),
        trials=[] if trials is None else trials,
        history_version=history_version,
        ask_index=ask_index,
        random_sources=RngTree(seed),
    )


def trialIn(
    state: TrialState, trial_id: int, level: str | None = None, **parameters: Any
) -> Trial:
    """A trial in `state` with the given parameterization (`level` is the `kind` of a finite
    problem), and what the state needs: an observation, or a reason.
    """
    values: dict[str, Any] = dict(parameters)
    if level is not None:
        values["kind"] = level
    if state is TrialState.completed:
        return Trial(
            id=trial_id,
            parameters=values,
            state=state,
            observation=Observation(values={"yield": float(trial_id)}),
        )
    if state is TrialState.failed:
        return Trial(id=trial_id, parameters=values, state=state, reason="it broke")
    return Trial(id=trial_id, parameters=values, state=state)


def levelsOf(suggestions: Sequence[Any]) -> list[str]:
    """The level of the categorical parameter `kind` of each suggestion."""
    return [str(suggestion.parameters["kind"]) for suggestion in suggestions]


# --------------------------------------------------------------------------------------------
# A design registered by the test: it records what the policy asks of it
# --------------------------------------------------------------------------------------------

#: What the recording design was asked, one entry per call: the number of points, the initial
#: seed of the generator, and the context.
CALLS: list[tuple[int, int, DesignContext]] = []


class PlugDesignConfig(ComponentConfig):
    """The configuration of the design that the tests register."""

    type: Literal["plug_design_v1"] = Field(default="plug_design_v1", description="The name.")
    n_points: int = Field(default=2, ge=1, description="The size of the design, in points.")


class PlugDesign(AbstractDesign[PlugDesignConfig]):
    """A design that stands for a plugin's: random points, and a record of its calls."""

    def pointsNeeded(self, trials: Sequence[Trial]) -> int:
        """The size of the design."""
        return self.config.n_points

    def drawPoints(self, context: DesignContext, n: int) -> Tensor:
        """`n` uniform points of the unit cube, recording the call."""
        CALLS.append((n, context.generator.initial_seed(), context))
        return torch.rand(
            n,
            context.encoder.n_columns,
            generator=context.generator,
            dtype=context.encoder.dtype,
            device=context.generator.device,
        )


def definePlugDesign() -> type[PlugDesign]:
    """Registers `plug_design_v1` in the kind that is current, and starts an empty record."""
    CALLS.clear()
    registerDesign(
        "plug_design_v1",
        config=PlugDesignConfig,
        description="A design that records what it is asked, for tests.",
    )(PlugDesign)
    return PlugDesign


# --------------------------------------------------------------------------------------------
# A policy registered as `composed_v1` in an isolated kind: the resolution of needs
# --------------------------------------------------------------------------------------------


def defineFakeComposedPolicy(
    *, needs: frozenset[str] = frozenset(), supports: frozenset[str] = frozenset()
) -> type[AbstractPolicy[ComposedPolicyConfig]]:
    """Registers a fake policy as `composed_v1`, with the configuration of the composed policy.

    Call it inside a test that uses `isolatedPolicyKind`, whose `policy` kind starts empty: the
    name is permanent, and the real composed policy has it in the real registry.

    Args:
        needs: The capability tags that the policy type declares it needs.
        supports: The capability tags that the policy type declares it supports.

    Returns:
        The registered class.
    """

    @registerPolicy(
        "composed_v1",
        config=ComposedPolicyConfig,
        description="A fake composed policy for tests.",
        needs=needs,
        supports=supports,
    )
    class FakeComposed(AbstractPolicy[ComposedPolicyConfig]):
        """A policy that is only ever configured, never asked."""

        def suggest(self, view: Any, n: int) -> list[Any]:
            raise AssertionError("the resolution tests never ask")

        def exportState(self) -> dict[str, JsonValue]:
            return {}

        def importState(self, state: Mapping[str, JsonValue]) -> None:
            raise AssertionError("the resolution tests never import")

    return FakeComposed


def defineFakeOpaquePolicy(
    name: str, *, supports: frozenset[str] = frozenset()
) -> type[AbstractPolicy[Any]]:
    """Registers a fake opaque policy: one that holds no component, like an adapter.

    Call it inside a test that uses `isolatedPolicyKind`: a registered name is permanent.

    Args:
        name: The registered name.
        supports: The capability tags that the policy type declares it supports.

    Returns:
        The registered class.
    """

    @registerPolicy(
        name,
        config=_config(name),
        description="A fake opaque policy for tests.",
        supports=supports,
    )
    class FakeOpaque(AbstractPolicy[Any]):
        """A policy that is only ever configured, never asked."""

        def suggest(self, view: Any, n: int) -> list[Any]:
            raise AssertionError("the resolution tests never ask")

        def exportState(self) -> dict[str, JsonValue]:
            return {}

        def importState(self, state: Mapping[str, JsonValue]) -> None:
            raise AssertionError("the resolution tests never import")

    return FakeOpaque
