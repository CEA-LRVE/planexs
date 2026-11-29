"""Fakes shared by the tests of the optimizer contract: spaces, constraints, acquisitions,
contexts, optimizers.

A fake optimizer stands for a real one (roadmap tasks P5-12 to P5-14), so that the contract of
the kind (registration, tags, the context, what `optimize` checks) is tested on its own, with
a kind that starts empty and whatever the real optimizers do. The space has a linear
constraint, so that a point can be infeasible, and the acquisition is a real BoTorch
`AcquisitionFunction` over a small model, as the contract says. The fake optimizer draws
feasible candidates with the real feasible sampler and keeps the best ones by the acquisition,
which uses everything the context holds. Kept in a module of its own and not in `conftest.py`,
so that the test files can import what is not a fixture.
"""

from __future__ import annotations

import warnings
from typing import Any, ClassVar, Literal

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.exceptions.warnings import InputDataWarning
from botorch.models import SingleTaskGP
from pydantic import Field, create_model
from torch import Tensor

from planexs import LinearConstraint, Real, SearchSpace
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.encoding.EncodedConstraints import EncodedConstraints
from planexs.encoding.sampleFeasibleEncoded import sampleFeasibleEncoded
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.encoding.torch_runtime import torchDtype, torchGenerator
from planexs.optimizers.AbstractOptimizer import AbstractOptimizer
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.registerOptimizer import registerOptimizer

#: The encoded columns of `makeSpace`: one for `x`, one for `y`.
N_COLUMNS = 2

#: A point of `makeSpace` that satisfies the constraint: `x + y = 0.5` on the unit columns.
FEASIBLE = [0.2, 0.3]

#: A point of `makeSpace` that breaks the constraint: `x + y = 2` on the unit columns, where
#: the constraint `x + y <= 12` on `[0, 10]` allows `1.2` at most.
INFEASIBLE = [1.0, 1.0]


def makeSpace() -> SearchSpace:
    """Two reals in `[0, 10]` with the constraint `x + y <= 12`, which on the unit columns is
    `u_x + u_y <= 1.2`: the far corner of the cube is infeasible.
    """
    return SearchSpace(
        [Real("x", 0.0, 10.0), Real("y", 0.0, 10.0)],
        [LinearConstraint({"x": 1.0, "y": 1.0}, 12.0, "<=")],
    )


def points(*rows: list[float], runtime: RuntimeConfig | None = None) -> Tensor:
    """A set of encoded points in the precision of the runtime settings.

    Args:
        *rows: One list of `N_COLUMNS` numbers per point.
        runtime: The runtime settings. `None` means `RuntimeConfig()`.
    """
    dtype = torchDtype(RuntimeConfig() if runtime is None else runtime)
    return torch.tensor(list(rows), dtype=dtype).reshape(len(rows), N_COLUMNS)


class ToyAcquisition(AcquisitionFunction):
    """A native acquisition function that scores a point by the sum of its coordinates.

    It counts how many times it was called, so that a test can see that an optimizer used it.
    """

    def __init__(self, model: Any) -> None:
        super().__init__(model=model)
        self.calls = 0

    def forward(self, X: Tensor) -> Tensor:
        """The sum of the coordinates of each candidate."""
        self.calls += 1
        return X.sum(dim=(-2, -1))


def makeAcquisition(runtime: RuntimeConfig | None = None) -> ToyAcquisition:
    """A toy acquisition over a real BoTorch model on four points, left unfitted.

    Args:
        runtime: The runtime settings. `None` means `RuntimeConfig()`.
    """
    dtype = torchDtype(RuntimeConfig() if runtime is None else runtime)
    train_x = torch.tensor([[0.1, 0.2], [0.4, 0.9], [0.7, 0.3], [0.9, 0.8]], dtype=dtype)
    train_y = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=dtype)
    with warnings.catch_warnings():
        # A single-precision model is what a test of the precision wants, and BoTorch warns
        # that double precision is recommended: that is not what is under test.
        warnings.simplefilter("ignore", InputDataWarning)
        model = SingleTaskGP(train_x, train_y)
    model.eval()
    return ToyAcquisition(model)


def makeContext(runtime: RuntimeConfig | None = None, **overrides: Any) -> OptimizerContext:
    """A valid optimizer context over `makeSpace`, with any field replaced.

    Args:
        runtime: The runtime settings. `None` means `RuntimeConfig()`.
        **overrides: Fields of `OptimizerContext` to replace, for example `pending_points=...`
            or `acquisition=...`.

    Returns:
        The context, with no pending points unless overridden.
    """
    settings = RuntimeConfig() if runtime is None else runtime
    space = makeSpace()
    encoder = SearchSpaceEncoder(space, settings)
    fields: dict[str, Any] = {
        "acquisition": makeAcquisition(settings),
        "encoder": encoder,
        "constraints": EncodedConstraints(space, encoder),
        "generator": torchGenerator(7, settings),
    }
    fields.update(overrides)
    return OptimizerContext(**fields)


def fakeConfig(name: str) -> type[ComponentConfig]:
    """A configuration schema as real optimizers will write theirs: every field described, the
    `type` field pinned to `name`.

    Args:
        name: The registered name the schema is for.
    """
    fields: dict[str, Any] = {
        "type": (
            Literal[name],
            Field(default=name, description=f"The registered name, {name}."),
        ),
        "n_candidates": (
            int,
            Field(
                default=32,
                ge=1,
                description="The size of the pool of random feasible candidates, in points.",
            ),
        ),
    }
    schema: type[ComponentConfig] = create_model(
        f"{name.title().replace('_', '')}Config", __base__=ComponentConfig, **fields
    )
    return schema


class _FakeBase(AbstractOptimizer[Any]):
    """The search of every fake: the best candidates, by the acquisition, of a pool of random
    feasible points drawn from the generator of the context.

    It keeps what it was given, so that a test can see that it was passed through.
    """

    calls: ClassVar[list[tuple[OptimizerContext, int]]]

    def maximize(self, context: OptimizerContext, n: int) -> Tensor:
        """Returns the `n` best-scoring points of a pool of feasible candidates."""
        type(self).calls.append((context, n))
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=context.generator))
        pool = sampleFeasibleEncoded(
            context.encoder, context.constraints, max(n, self.config.n_candidates), seed=seed
        )
        scores = context.acquisition(pool.unsqueeze(-2))
        return pool[scores.topk(n).indices]


def defineFake(
    name: str = "fake_v1",
    *,
    needs: frozenset[str] = frozenset(),
    supports: frozenset[str] = frozenset({"constraints:linear"}),
    description: str = "A fake optimizer for tests.",
) -> type[AbstractOptimizer[Any]]:
    """Registers a fake optimizer in the kind that is current, and returns its class.

    The fake draws a pool of feasible candidates from the generator of the context and
    returns the best ones by the acquisition. Its class keeps the contexts and counts it was
    given in `calls`. Call it inside a test that uses the `isolatedOptimizerKind` fixture: a
    registered name is permanent, and must not reach the real registry.

    Args:
        name: The registered name.
        needs: The capability tags it needs.
        supports: The capability tags it supports.
        description: Its one-line description.

    Returns:
        The registered class.
    """

    @registerOptimizer(
        name,
        config=fakeConfig(name),
        description=description,
        needs=needs,
        supports=supports,
    )
    class FakeOptimizer(_FakeBase):
        """A search that scores nothing worth scoring."""

        calls: ClassVar[list[tuple[OptimizerContext, int]]] = []

    return FakeOptimizer  # type: ignore[no-any-return]
