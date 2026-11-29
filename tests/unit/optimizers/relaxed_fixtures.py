"""Fixtures shared by the tests of `botorch_relaxed_v1` (roadmap task P5-12).

The problems here are fitted with the pieces that the legacy alpha layer is made of, because
the task is a port of it and its tests compare the two on the same acquisition: a surrogate
fitted on a few space-filling points, and the exploration/exploitation acquisition that the
legacy layer builds from it. The legacy layer is used as it is: it is the reference, and is not
modified. Kept in a module of its own and not in `conftest.py`, so that the test files can
import what is not a fixture.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.exceptions.warnings import InputDataWarning
from botorch.models import SingleTaskGP
from botorch.models.model import Model
from botorch.optim.optimize import optimize_acqf
from torch import Tensor

from planexs import (
    AlphaAcquisitionStrategy,
    LegacyMetric,
    LegacyObjective,
    LegacyTrial,
    SearchSpace,
)
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.encoding.EncodedConstraints import EncodedConstraints
from planexs.encoding.sampleFeasibleEncoded import sampleFeasibleEncoded
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.encoding.torch_runtime import torchDtype, torchGenerator
from planexs.models.buildSurrogateModel import buildSurrogateModel
from planexs.models.encodeTrials import encodeTrials
from planexs.optimizers.OptimizerContext import OptimizerContext

#: The module whose names a test patches to make the engine's search fail, as a solver that
#: gives up would: the optimizer calls `optimize_acqf` through its own namespace.
OPTIMIZER_MODULE = "planexs.optimizers.BotorchRelaxedOptimizer"

#: The logger that the optimizer reports its fallback with.
OPTIMIZER_LOGGER = "planexs.optimizers.BotorchRelaxedOptimizer"

Parameterization = dict[str, float | int | str | bool]


@dataclass(frozen=True, eq=False, kw_only=True)
class Problem:
    """A search space with a fitted surrogate, and what an optimizer needs to search it.

    Attributes:
        strategy: The legacy alpha layer, with small budgets: it builds the acquisition and it
            is the reference that the optimizer is compared with.
        space: The search space.
        objective: The legacy objective that the surrogate was fitted for.
        encoder: The encoder of the space, in the default precision.
        constraints: The constraints of the space on the encoded columns.
        model: The surrogate, fitted on the encoded trials.
        reference_points: The space-filling set that the two terms of the acquisition are
            normalized over.
    """

    strategy: AlphaAcquisitionStrategy
    space: SearchSpace
    objective: LegacyObjective
    encoder: SearchSpaceEncoder
    constraints: EncodedConstraints
    model: Model
    reference_points: Tensor

    def acquisition(self, alpha: float) -> AcquisitionFunction:
        """A new exploration/exploitation acquisition of the problem.

        A new one at each call, because a batch changes the acquisition that it is handed.

        Args:
            alpha: The exploration weight, in `[0, 1]`.
        """
        return self.strategy.buildAcquisitionFunction(
            self.model, self.objective, alpha, self.reference_points
        )

    def context(
        self,
        alpha: float,
        *,
        seed: int = 7,
        pending_points: Tensor | None = None,
        acquisition: AcquisitionFunction | None = None,
    ) -> OptimizerContext:
        """An optimizer context over the problem.

        Args:
            alpha: The exploration weight of the acquisition, when none is given.
            seed: The seed of the generator of the context.
            pending_points: The pending points, which the acquisition is told about too.
            acquisition: The acquisition to search. `None` builds a new one for `alpha`.
        """
        built = self.acquisition(alpha) if acquisition is None else acquisition
        if pending_points is not None:
            built.set_X_pending(pending_points)
        return OptimizerContext(
            acquisition=built,
            encoder=self.encoder,
            constraints=self.constraints,
            generator=torchGenerator(seed, RuntimeConfig()),
            pending_points=pending_points,
        )


def fitProblem(
    space: SearchSpace,
    function: Callable[[Parameterization], float],
    *,
    minimize: bool = False,
    n_points: int = 8,
) -> Problem:
    """Fits a surrogate on space-filling points of `space`, and returns the problem.

    Args:
        space: The search space, with its constraints.
        function: The value of the one metric, for a parameterization.
        minimize: Whether the metric is minimized.
        n_points: How many space-filling points the surrogate is fitted on.
    """
    # Small budgets: these tests check behaviour, not the quality of the solution.
    strategy = AlphaAcquisitionStrategy(
        num_restarts=4, raw_samples=128, n_reference_points=128, n_mc_samples=64
    )
    objective = LegacyObjective([LegacyMetric("f", minimize=minimize)])
    trials = [
        LegacyTrial(parameters=point, results={"f": function(point)})
        for point in strategy.suggestSpaceFilling(space, n_points, seed=0)
    ]
    encoder = SearchSpaceEncoder(space)
    constraints = EncodedConstraints(space, encoder)
    train_x, train_y, train_yvar = encodeTrials(encoder, objective, trials)
    return Problem(
        strategy=strategy,
        space=space,
        objective=objective,
        encoder=encoder,
        constraints=constraints,
        model=buildSurrogateModel(train_x, train_y, train_yvar),
        reference_points=sampleFeasibleEncoded(encoder, constraints, 128, seed=0, snap=True),
    )


class WeightedSum(AcquisitionFunction):
    """A native acquisition that scores a point by a weighted sum of its coordinates.

    It is differentiable and knows nothing of pending points, which makes it the acquisition of
    a test that needs a known optimum: the best point of a box is a corner, and of a box cut by
    a constraint it is on the constraint.

    Args:
        weights: One weight per encoded column.
    """

    def __init__(self, weights: list[float]) -> None:
        dtype = torchDtype(RuntimeConfig())
        train_x = torch.rand(4, len(weights), dtype=dtype, generator=_fixed())
        train_y = torch.rand(4, 1, dtype=dtype, generator=_fixed())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InputDataWarning)
            model = SingleTaskGP(train_x, train_y)
        model.eval()
        super().__init__(model=model)
        self.weights = torch.tensor(weights, dtype=dtype)
        self.calls = 0

    def forward(self, X: Tensor) -> Tensor:
        """The weighted sum of the coordinates of each candidate."""
        self.calls += 1
        return (X * self.weights).sum(dim=(-2, -1))


def weightedContext(
    space: SearchSpace, weights: list[float], *, seed: int = 3
) -> OptimizerContext:
    """An optimizer context over `space` whose acquisition is a `WeightedSum`.

    Args:
        space: The search space, with its constraints. It must have as many encoded columns as
            `weights` has numbers.
        weights: One weight per encoded column.
        seed: The seed of the generator of the context.
    """
    encoder = SearchSpaceEncoder(space)
    return OptimizerContext(
        acquisition=WeightedSum(weights),
        encoder=encoder,
        constraints=EncodedConstraints(space, encoder),
        generator=torchGenerator(seed, RuntimeConfig()),
    )


def _fixed() -> torch.Generator:
    """A generator with a fixed seed, for the training data of a model that is never used."""
    generator = torch.Generator()
    generator.manual_seed(0)
    return generator


def valueOf(acquisition: AcquisitionFunction, point: Tensor) -> float:
    """The value of the acquisition at one encoded point.

    Args:
        acquisition: The acquisition.
        point: A tensor of shape `(d,)`.
    """
    with torch.no_grad():
        return float(acquisition(point.reshape(1, 1, -1)))


def spyOn(target: Any, name: str, record: list[Any]) -> None:
    """Replaces the method `name` of `target` by one that records its first argument and calls
    the original, as it was.

    Args:
        target: The object whose method is spied on.
        name: The name of the method.
        record: Where the first argument of each call is appended, as a copy.
    """
    original: Callable[..., Any] = getattr(target, name)

    def spy(argument: Any = None, *args: Any, **kwargs: Any) -> Any:
        record.append(None if argument is None else argument.clone())
        return original(argument, *args, **kwargs)

    setattr(target, name, spy)


def recordSearches(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Makes the optimizer's calls of the engine's search visible, and leaves them as they are.

    Args:
        monkeypatch: The fixture of the test, which puts the real function back afterwards.

    Returns:
        The list that the keyword arguments of each call are appended to.
    """
    calls: list[dict[str, Any]] = []

    def search(**kwargs: Any) -> tuple[Tensor, Tensor]:
        calls.append(kwargs)
        return optimize_acqf(**kwargs)

    monkeypatch.setattr(f"{OPTIMIZER_MODULE}.optimize_acqf", search)
    return calls


def failSearches(monkeypatch: pytest.MonkeyPatch, relaxed: list[float]) -> None:
    """Makes the engine's search end at `relaxed` every time, as a solver that gives up would.

    Args:
        monkeypatch: The fixture of the test, which puts the real function back afterwards.
        relaxed: The relaxed point that every search returns, one number per encoded column.
    """

    def search(**kwargs: Any) -> tuple[Tensor, Tensor]:
        dtype = kwargs["bounds"].dtype
        return torch.tensor([relaxed], dtype=dtype), torch.zeros(1, dtype=dtype)

    monkeypatch.setattr(f"{OPTIMIZER_MODULE}.optimize_acqf", search)


def recordPools(monkeypatch: pytest.MonkeyPatch) -> list[tuple[dict[str, Any], Tensor]]:
    """Makes the optimizer's draws of feasible points visible, and leaves them as they are.

    Args:
        monkeypatch: The fixture of the test, which puts the real function back afterwards.

    Returns:
        The list that the keyword arguments of each call, with the points it returned, are
        appended to. The size of the draw is `kwargs["n"]`.
    """
    draws: list[tuple[dict[str, Any], Tensor]] = []

    def sample(encoder: Any, constraints: Any, n: int, **kwargs: Any) -> Tensor:
        points = sampleFeasibleEncoded(encoder, constraints, n, **kwargs)
        draws.append(({"n": n, **kwargs}, points))
        return points

    monkeypatch.setattr(f"{OPTIMIZER_MODULE}.sampleFeasibleEncoded", sample)
    return draws
