"""Fakes for the tests of the configuration of the composed policy (roadmap task P6-02).

The composed policy nests a component of four kinds. Three of them have real components to
resolve to (the designs, the surrogates and the acquisitions of the earlier phases), and the
fourth has none until roadmap task P5-12, so these tests register a fake optimizer in the
isolated kind table. A second fake is a design whose schema has no `n_points`, which the design
contract does not require, to test the default of the switching rule where it cannot apply.
Nothing here ever searches or draws: the configuration is the unit under test.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field, create_model
from torch import Tensor

from planexs.core.ComponentConfig import ComponentConfig
from planexs.designs.AbstractDesign import AbstractDesign
from planexs.designs.DesignContext import DesignContext
from planexs.designs.registerDesign import registerDesign
from planexs.domain.Trial import Trial
from planexs.optimizers.AbstractOptimizer import AbstractOptimizer
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.registerOptimizer import registerOptimizer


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
