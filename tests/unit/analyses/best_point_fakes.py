"""Fakes shared by the tests of the best-point analyses (roadmap task P7-02).

The posterior-mean analysis is tested through a real `Surrogate`, with its real encoder, over a
native model whose mean is a simple, known function of the point, so that the best point is
worked out by hand and never by the code under test. The model honours exactly what
`Surrogate.predict` asks of one: `num_outputs`, and `posterior(X, observation_noise=)` that
returns an object with `mean` and `variance` of shape `X.shape[:-1] + (num_outputs,)`.

The problems have real parameters in `[0, 1]`, whose encoding is the identity, so the
function of the encoded point is also the function of the natural value.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from analysis_fakes import CountingProvider
from torch import Tensor

from planexs import Integer, LinearConstraint, NonlinearConstraint, Real, SearchSpace
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.AnalysisState import AnalysisState
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RngTree import RngTree
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Observation import Observation
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.goals.OutcomeConstraint import OutcomeConstraint
from planexs.surrogates.BuiltSurrogate import BuiltSurrogate
from planexs.surrogates.FitStatus import FitStatus
from planexs.surrogates.Surrogate import Surrogate

#: The outcomes of the default problem: a yield to optimize and a throughput to constrain.
OUTCOMES = ("yield", "qps")


def makeProblem(
    outcomes: Sequence[str] = OUTCOMES,
    *,
    constraints: Sequence[LinearConstraint | NonlinearConstraint] = (),
) -> Problem:
    """A problem with two real parameters in `[0, 1]` and the given continuous outcomes.

    Args:
        outcomes: The names of the outcomes.
        constraints: Constraints on the parameters.
    """
    space = SearchSpace([Real("x0", 0.0, 1.0), Real("x1", 0.0, 1.0)], list(constraints))
    return Problem(
        search_space=space,
        outcomes=[Outcome(name=name, type="continuous") for name in outcomes],
    )


def makeIntegerProblem(outcomes: Sequence[str] = ("yield",)) -> Problem:
    """A problem with one integer parameter, `n` in `0..2`: three points in all."""
    return Problem(
        search_space=SearchSpace([Integer("n", 0, 2)]),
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


def completedTrial(trial_id: int, parameters: Mapping[str, float], **values: float) -> Trial:
    """A completed trial that observed the given value of each outcome."""
    return Trial(
        id=trial_id,
        parameters=dict(parameters),
        state=TrialState.completed,
        observation=Observation(values=values),
    )


def point(x0: float, x1: float) -> dict[str, float]:
    """The parameterization `{"x0": x0, "x1": x1}`."""
    return {"x0": x0, "x1": x1}


def makeState(
    trials: Sequence[Trial],
    *,
    problem: Problem | None = None,
    goal: AbstractGoal[Any] | None = None,
    history_version: int = 0,
    ask_index: int = 0,
    seed: int = 7,
) -> AnalysisState:
    """An analysis state over the default problem and goal, unless others are given."""
    return AnalysisState(
        problem=makeProblem() if problem is None else problem,
        goal=makeGoal() if goal is None else goal,
        trials=list(trials),
        history_version=history_version,
        ask_index=ask_index,
        random_sources=RngTree(seed),
    )


class FakePosterior:
    """Independent normal marginals, with the part of BoTorch's posterior that
    `Surrogate.predict` reads.
    """

    def __init__(self, mean: Tensor, variance: Tensor) -> None:
        self.mean = mean
        self.variance = variance


class FunctionModel:
    """A native model whose outcome `j` has the mean `means[j](x)` and the standard deviation
    `stds[j]` at the encoded point `x`.

    Each mean takes the batch of points `X` of shape `(..., d)` and returns a tensor of shape
    `(...)`. The model records the shape of every `X` it is asked about in `calls`, and the
    points themselves in `inputs`.
    """

    def __init__(
        self,
        means: Sequence[Callable[[Tensor], Tensor]],
        stds: Sequence[float] | None = None,
    ) -> None:
        self.means = list(means)
        self.stds = [0.1] * len(self.means) if stds is None else list(stds)
        self.num_outputs = len(self.means)
        self.calls: list[tuple[int, ...]] = []
        self.inputs: list[Tensor] = []

    def posterior(
        self,
        X: Tensor,
        output_indices: Sequence[int] | None = None,
        observation_noise: bool = False,
        posterior_transform: object = None,
    ) -> FakePosterior:
        """The posterior at `X`, of shape `X.shape[:-1] + (num_outputs,)`."""
        self.calls.append(tuple(X.shape))
        self.inputs.append(X.detach().clone())
        mean = torch.stack([f(X) for f in self.means], dim=-1)
        variance = torch.stack(
            [torch.full(X.shape[:-1], std**2, dtype=X.dtype) for std in self.stds], dim=-1
        )
        return FakePosterior(mean, variance)


def hill(x0: float, x1: float) -> Callable[[Tensor], Tensor]:
    """The mean `-((x0 - a) ** 2 + (x1 - b) ** 2)`: a single peak of height 0 at `(a, b)`."""
    return lambda X: -((X[..., 0] - x0) ** 2 + (X[..., 1] - x1) ** 2)


def plane(coefficient0: float, coefficient1: float = 0.0) -> Callable[[Tensor], Tensor]:
    """The mean `coefficient0 * x0 + coefficient1 * x1`."""
    return lambda X: coefficient0 * X[..., 0] + coefficient1 * X[..., 1]


def makeSurrogate(
    model: FunctionModel,
    *,
    problem: Problem | None = None,
    outcome_names: Sequence[str] = ("yield",),
) -> Surrogate:
    """A real `Surrogate`, with its real encoder, over a fake native model.

    Args:
        model: The native model, with one output per name in `outcome_names`.
        problem: The problem it is bound to. `None` means `makeProblem()`.
        outcome_names: The outcomes the surrogate covers, in the order of the outputs.
    """
    bound = makeProblem() if problem is None else problem
    runtime = RuntimeConfig()
    built = BuiltSurrogate(
        model=model,  # type: ignore[arg-type]
        status=FitStatus(n_observations=5, is_low_data=False, warnings=()),
    )
    return Surrogate(
        built,
        problem=bound,
        encoder=SearchSpaceEncoder(bound.search_space, runtime),
        runtime=runtime,
        outcome_names=outcome_names,
    )


def providerOf(surrogate: Surrogate) -> CountingProvider:
    """A provider that gives `surrogate` and counts how often it is asked."""
    return CountingProvider(surrogate)


def buildAnalysis(
    name: str,
    *,
    problem: Problem | None = None,
    goal: AbstractGoal[Any] | None = None,
    **fields: Any,
) -> Any:
    """Builds a registered analysis the way a study does: resolve, then call the builder.

    Args:
        name: The registered name.
        problem: The problem. `None` means `makeProblem()`.
        goal: The goal. `None` means maximizing `yield`.
        **fields: The fields of the configuration besides `type`.
    """
    resolved = resolveComponent(analysisRegistry(), {"type": name, **fields})
    return resolved.entry.builder(
        resolved.config,
        problem=makeProblem() if problem is None else problem,
        goal=makeGoal() if goal is None else goal,
        runtime=RuntimeConfig(),
    )
