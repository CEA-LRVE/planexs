"""Fakes shared by the tests of the level-set estimate (roadmap task P7-04).

Two kinds of surrogate are used. A **profile surrogate** is a real `Surrogate`, with its real
encoder, over a native model whose mean and standard deviation are simple known functions of
the point, so that every label, band and boundary point is worked out by hand and never by the
code under test. A **real surrogate** is the registered `single_task_gp_v1` or
`variational_gp_classifier_v1`, fitted to data from a function whose level set is known in
closed form, which is what the roadmap's done-when boxes ask for.

The problems have real parameters in `[0, 1]`, whose encoding is the identity, so a function of
the encoded point is also a function of the natural value.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from analysis_fakes import CountingProvider
from best_point_fakes import FakePosterior
from torch import Tensor

from planexs import Real, SearchSpace
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.LevelSetEstimate import LevelSetEstimate
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RngTree import RngTree
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.encoding.torch_runtime import torchDtype, torchGenerator
from planexs.goals.LevelSetGoal import LevelSetGoal
from planexs.goals.LevelSetGoalConfig import LevelSetGoalConfig
from planexs.surrogates.BuiltSurrogate import BuiltSurrogate
from planexs.surrogates.FitStatus import FitStatus
from planexs.surrogates.probitLink import probitLink
from planexs.surrogates.Surrogate import Surrogate
from planexs.surrogates.SurrogateBuildContext import SurrogateBuildContext
from planexs.surrogates.surrogateRegistry import surrogateRegistry


def makeLine(*, outcome: str = "y", kind: str = "continuous") -> Problem:
    """A problem with one real parameter `x` in `[0, 1]` and one outcome."""
    return Problem(
        search_space=SearchSpace([Real("x", 0.0, 1.0)]),
        outcomes=[Outcome(name=outcome, type=kind)],
    )


def makePlane(
    *, outcome: str = "y", kind: str = "continuous", constraints: Sequence[Any] = ()
) -> Problem:
    """A problem with two real parameters `x0` and `x1` in `[0, 1]` and one outcome."""
    return Problem(
        search_space=SearchSpace(
            [Real("x0", 0.0, 1.0), Real("x1", 0.0, 1.0)], list(constraints)
        ),
        outcomes=[Outcome(name=outcome, type=kind)],
    )


def makeLevelGoal(outcome: str = "y", level: float | None = 0.5) -> LevelSetGoal:
    """A level-set goal on `outcome`, at `level` (`None` keeps the default of a binary one)."""
    return LevelSetGoal.fromConfig(LevelSetGoalConfig(outcome=outcome, level=level))


class ProfileModel:
    """A native model with one output whose mean is `mean(X)` and whose standard deviation is
    `std(X)` at the encoded points `X` of shape `(..., d)`, both of shape `(...)`.

    It honours what `Surrogate.predict` asks of a model (`num_outputs` and `posterior`), and
    records the points it was asked about.
    """

    def __init__(
        self, mean: Callable[[Tensor], Tensor], std: Callable[[Tensor], Tensor] | float = 0.1
    ) -> None:
        self.mean = mean
        self.std = std if callable(std) else (lambda X, s=std: torch.full_like(X[..., 0], s))
        self.num_outputs = 1
        self.inputs: list[Tensor] = []

    def posterior(
        self,
        X: Tensor,
        output_indices: Sequence[int] | None = None,
        observation_noise: bool = False,
        posterior_transform: object = None,
    ) -> FakePosterior:
        """The posterior at `X`, of shape `X.shape[:-1] + (1,)`."""
        self.inputs.append(X.detach().clone())
        mean = self.mean(X).to(X.dtype).unsqueeze(-1)
        variance = (self.std(X).to(X.dtype) ** 2).unsqueeze(-1)
        return FakePosterior(mean, variance)


def makeProfileSurrogate(
    problem: Problem,
    model: ProfileModel,
    *,
    with_link: bool = False,
    n_observations: int = 5,
    is_low_data: bool = False,
) -> Surrogate:
    """A real `Surrogate`, with its real encoder, over a profile model.

    Args:
        problem: The problem it is bound to.
        model: The native model.
        with_link: Give the surrogate a probit link, so that it speaks of a latent and a
            response space like the classifier does.
        n_observations: How many observations the fit status says it was fitted on.
        is_low_data: Whether the fit status flags that count as too small.
    """
    runtime = RuntimeConfig()
    built = BuiltSurrogate(
        model=model,  # type: ignore[arg-type]
        status=FitStatus(n_observations=n_observations, is_low_data=is_low_data, warnings=()),
        link=probitLink() if with_link else None,
    )
    return Surrogate(
        built,
        problem=problem,
        encoder=SearchSpaceEncoder(problem.search_space, runtime),
        runtime=runtime,
        outcome_names=[outcome.name for outcome in problem.outcomes],
    )


def rising(std: float | Callable[[Tensor], Tensor] = 0.1) -> ProfileModel:
    """A model whose mean is the first encoded coordinate: the level `L` is crossed at `L`."""
    return ProfileModel(lambda X: X[..., 0], std)


def makeLevelState(
    problem: Problem,
    goal: Any | None = None,
    *,
    history_version: int = 0,
    seed: int = 7,
) -> AnalysisState:
    """An analysis state over `problem`, with a level-set goal unless another is given."""
    return AnalysisState(
        problem=problem,
        goal=makeLevelGoal(problem.outcomes[0].name) if goal is None else goal,
        trials=[],
        history_version=history_version,
        ask_index=0,
        random_sources=RngTree(seed),
    )


def buildEstimate(
    problem: Problem | None = None, goal: Any | None = None, **fields: Any
) -> LevelSetEstimate:
    """The registered analysis, built the way a study builds it (resolve, then the builder).

    Args:
        problem: The problem. `None` means `makeLine()`.
        goal: The goal. `None` means a level-set goal on its outcome at the level 0.5.
        **fields: The fields of the configuration besides `type`.
    """
    bound = makeLine() if problem is None else problem
    resolved = resolveComponent(
        analysisRegistry(), {"type": "level_set_estimate_v1", **fields}
    )
    analysis = resolved.entry.builder(
        resolved.config,
        problem=bound,
        goal=makeLevelGoal(bound.outcomes[0].name) if goal is None else goal,
        runtime=RuntimeConfig(),
    )
    assert isinstance(analysis, LevelSetEstimate)
    return analysis


def line(*xs: float) -> list[dict[str, float]]:
    """A grid of points on `makeLine`: `[{"x": x}, ...]`."""
    return [{"x": x} for x in xs]


def buildRealSurrogate(
    problem: Problem, inputs: Tensor, outcomes: Tensor, name: str, *, seed: int = 3
) -> Surrogate:
    """A registered surrogate, fitted to the data, through the registry like a study does.

    Args:
        problem: The problem it is bound to.
        inputs: The encoded training inputs, shape `(n, d)`.
        outcomes: The outcome tensor, shape `(n, m)`.
        name: The registered name of the surrogate (with its default configuration).
        seed: The seed of the generator of the fit.
    """
    runtime = RuntimeConfig()
    encoder = SearchSpaceEncoder(problem.search_space, runtime)
    dtype = torchDtype(runtime)
    context = SurrogateBuildContext(
        problem=problem,
        encoder=encoder,
        train_inputs=inputs.to(dtype),
        train_outcomes=outcomes.to(dtype),
        generator=torchGenerator(seed, runtime),
        runtime=runtime,
    )
    resolved = resolveComponent(surrogateRegistry(), {"type": name})
    built = resolved.entry.builder(resolved.config).build(context)
    return Surrogate(
        built,
        problem=problem,
        encoder=encoder,
        runtime=runtime,
        outcome_names=[outcome.name for outcome in problem.outcomes],
    )


def providerOf(surrogate: Surrogate) -> CountingProvider:
    """A provider that gives `surrogate` and counts how often it is asked."""
    return CountingProvider(surrogate)
