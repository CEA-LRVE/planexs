"""Fakes for the tests of the acquisitions that read the objective of a goal and the
observations of a model (roadmap task P5-02).

The surrogate is a real one over a small BoTorch model, left unfitted, on data that the tests
know: six observations of up to three outcomes, whose values are written down here so that a
test can compute what an acquisition should do from them and not from the model. The noise of
the observations can be fixed to a known variance, which is what makes the best observed value
differ from the best value that the model believes in.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from botorch.exceptions.warnings import InputDataWarning
from botorch.models import SingleTaskGP
from torch import Tensor

from planexs import Real, SearchSpace
from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.encoding.torch_runtime import torchDtype, torchGenerator
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.goals.OutcomeConstraint import OutcomeConstraint
from planexs.surrogates.BuiltSurrogate import BuiltSurrogate
from planexs.surrogates.FitStatus import FitStatus
from planexs.surrogates.Surrogate import Surrogate

#: The encoded training inputs, one row per observation, one column per parameter.
TRAIN_X = [[0.1, 0.2], [0.4, 0.9], [0.7, 0.3], [0.9, 0.8], [0.5, 0.5], [0.2, 0.7]]

#: The observed values of each outcome, in the order of `TRAIN_X`. The best value of `y` is
#: 4.0 (the fourth observation) and its smallest 1.0 (the first), and they are the ones that
#: the tests look for.
OBSERVED = {
    "y": [1.0, 2.0, 3.0, 4.0, 2.5, 1.5],
    "c": [5.0, 3.0, 4.0, 1.0, 2.0, 6.0],
    "t": [10.0, 20.0, 15.0, 30.0, 25.0, 5.0],
}

#: The variance of the observation noise that `makeSurrogateOf` reports by default: large
#: enough that the model smooths the data and does not pass through every observation.
NOISE_VARIANCE = 0.3


def makeProblemOf(names: Sequence[str]) -> Problem:
    """A problem over two real parameters, with one continuous outcome per name."""
    return Problem(
        search_space=SearchSpace([Real("x", 0.0, 1.0), Real("z", 0.0, 1.0)]),
        outcomes=[Outcome(name=name, type="continuous") for name in names],
    )


def makeSurrogateOf(
    names: Sequence[str] = ("y",),
    *,
    noise_variance: float | None = NOISE_VARIANCE,
    runtime: RuntimeConfig | None = None,
) -> Surrogate:
    """A surrogate over the observations of `OBSERVED`, with the outcomes `names`.

    Args:
        names: The outcomes the model covers, in the order of its outputs. Each is a key of
            `OBSERVED`.
        noise_variance: The known variance of every observation, or `None` to leave the noise
            to be inferred.
        runtime: The runtime settings. `None` means `RuntimeConfig()`.

    Returns:
        The surrogate, whose native model is a `SingleTaskGP` in evaluation mode.
    """
    settings = RuntimeConfig() if runtime is None else runtime
    dtype = torchDtype(settings)
    problem = makeProblemOf(names)
    encoder = SearchSpaceEncoder(problem.search_space, settings)
    train_x = torch.tensor(TRAIN_X, dtype=dtype)
    train_y = torch.tensor([OBSERVED[name] for name in names], dtype=dtype).transpose(0, 1)
    train_yvar = None if noise_variance is None else torch.full_like(train_y, noise_variance)
    with warnings.catch_warnings():
        # A single-precision model is what a test of the precision wants, and BoTorch warns
        # that double precision is recommended: that is not what is under test.
        warnings.simplefilter("ignore", InputDataWarning)
        model = SingleTaskGP(train_x, train_y, train_Yvar=train_yvar)
    model.eval()
    return Surrogate(
        BuiltSurrogate(model=model, status=FitStatus(n_observations=6, is_low_data=False)),
        problem=problem,
        encoder=encoder,
        runtime=settings,
        outcome_names=tuple(names),
    )


def makeGoalOf(
    outcomes: Mapping[str, str],
    *,
    weights: Mapping[str, float] | None = None,
    constraints: Sequence[tuple[str, str, float]] = (),
) -> OptimizeGoal:
    """An optimize goal.

    Args:
        outcomes: Maps each optimized outcome to its direction.
        weights: Optional scalarizing weights, one for each optimized outcome.
        constraints: `(outcome, comparator, bound)` triples of outcome constraints.
    """
    config: dict[str, Any] = {"outcomes": dict(outcomes)}
    if weights is not None:
        config["weights"] = dict(weights)
    config["outcome_constraints"] = [
        OutcomeConstraint(outcome=name, comparator=comparator, bound=bound)
        for name, comparator, bound in constraints
    ]
    return OptimizeGoal(OptimizeGoalConfig(**config))


def makeContextOf(
    surrogate: Surrogate, goal: Any, runtime: RuntimeConfig | None = None, **overrides: Any
) -> AcquisitionBuildContext:
    """A build context over `surrogate` and `goal`, with any field replaced.

    Args:
        surrogate: The surrogate the acquisition is built on.
        goal: The goal of the context.
        runtime: The runtime settings of the generator. `None` means `RuntimeConfig()`.
        **overrides: Fields of `AcquisitionBuildContext` to replace, for example
            `pending_points=...`.
    """
    settings = RuntimeConfig() if runtime is None else runtime
    fields: dict[str, Any] = {
        "surrogate": surrogate,
        "goal": goal,
        "generator": torchGenerator(7, settings),
    }
    fields.update(overrides)
    return AcquisitionBuildContext(**fields)


def candidates(dtype: torch.dtype = torch.float64) -> Tensor:
    """Six candidate points that are not training points, shaped `(6, 1, 2)`: six batches of
    one point, which is what a q = 1 acquisition function takes.
    """
    rows = [[0.05, 0.95], [0.3, 0.4], [0.6, 0.6], [0.85, 0.15], [0.95, 0.95], [0.5, 0.05]]
    return torch.tensor(rows, dtype=dtype).unsqueeze(-2)
