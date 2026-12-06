"""Helpers shared by the tests of the leave-one-out analysis (roadmap task P7-07).

The surrogates are real: the registered `single_task_gp_v1`, fitted through the registry on
histories of real trials, as a study does it. What the analysis says is compared with an
oracle that does not use the closed form: `conditionedOnTheOthers` copies the fitted model,
removes one training point from it, and lets GPyTorch's ordinary exact prediction answer at
that point, once for every point, with every hyperparameter left as it was.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from gpytorch.likelihoods import FixedNoiseGaussianLikelihood
from level_set_fakes import providerOf
from torch import Tensor

from planexs import Real, SearchSpace
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.LooCrossValidation import LooCrossValidation
from planexs.analyses.LooCrossValidationResult import LooCrossValidationResult
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RngTree import RngTree
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Observation import Observation
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.encoding.torch_runtime import torchGenerator
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.surrogates.Surrogate import Surrogate
from planexs.surrogates.SurrogateBuildContext import SurrogateBuildContext
from planexs.surrogates.surrogateRegistry import surrogateRegistry
from planexs.surrogates.trialsToTensors import trialsToTensors

#: Noiseless toy functions of one parameter in `[0, 1]`, one for each outcome name. Both are
#: positive, so that a logarithm can be taken of them.
FUNCTIONS: dict[str, Callable[[float], float]] = {
    "y": lambda x: 2.0 + math.sin(6.0 * x) + x,
    "z": lambda x: 10.0 + 5.0 * x * x,
}


def makeProblem(*outcomes: str) -> Problem:
    """A problem with one real parameter `x` in `[0, 1]` and continuous outcomes.

    Args:
        *outcomes: Their names. None given means `y`.
    """
    names = outcomes or ("y",)
    return Problem(
        search_space=SearchSpace([Real("x", 0.0, 1.0)]),
        outcomes=[Outcome(name=name, type="continuous") for name in names],
    )


def evenly(n: int) -> list[float]:
    """`n` points of `[0, 1]`, evenly spaced, away from its ends."""
    return [(i + 0.5) / n for i in range(n)]


def makeHistory(
    problem: Problem,
    xs: Sequence[float],
    *,
    functions: Mapping[str, Callable[[float], float]] | None = None,
    noise_std: Sequence[float] | None = None,
) -> list[Trial]:
    """Completed trials at the points `xs`, observing the toy functions without noise.

    Args:
        problem: The problem.
        xs: The values of `x`, one trial each, with the ids `0, 1, ...`.
        functions: The function of each outcome. `None` means `FUNCTIONS`.
        noise_std: A known noise standard deviation for each trial, given for every outcome,
            or `None` for none. The observed values are the same either way.
    """
    used = FUNCTIONS if functions is None else functions
    names = [outcome.name for outcome in problem.outcomes]
    trials = []
    for i, x in enumerate(xs):
        known = None if noise_std is None else {name: noise_std[i] for name in names}
        observation = Observation.create(
            problem.outcomes, {name: used[name](x) for name in names}, noise_std=known
        )
        trials.append(
            Trial(
                id=i,
                parameters={"x": x},
                state=TrialState.completed,
                observation=observation,
            )
        )
    return trials


def fitSurrogate(
    problem: Problem,
    trials: Sequence[Trial],
    *,
    runtime: RuntimeConfig | None = None,
    **fields: Any,
) -> Surrogate:
    """`single_task_gp_v1` fitted to the completed trials, through the registry.

    Args:
        problem: The problem.
        trials: The history.
        runtime: The precision and device. `None` means the default.
        **fields: The fields of the surrogate's configuration besides `type`.
    """
    used = RuntimeConfig() if runtime is None else runtime
    encoder = SearchSpaceEncoder(problem.search_space, used)
    data = trialsToTensors(problem, encoder, trials, used)
    context = SurrogateBuildContext(
        problem=problem,
        encoder=encoder,
        train_inputs=data.train_inputs,
        train_outcomes=data.train_outcomes,
        train_noise_std=data.train_noise_std,
        generator=torchGenerator(3, used),
        runtime=used,
    )
    resolved = resolveComponent(surrogateRegistry(), {"type": "single_task_gp_v1", **fields})
    built = resolved.entry.builder(resolved.config).build(context)
    return Surrogate(
        built,
        problem=problem,
        encoder=encoder,
        runtime=used,
        outcome_names=[outcome.name for outcome in problem.outcomes],
    )


def makeState(
    problem: Problem, trials: Sequence[Trial], *, history_version: int = 0
) -> AnalysisState:
    """An analysis state over the history, with the explore goal."""
    return AnalysisState(
        problem=problem,
        goal=ExploreGoal.fromConfig(ExploreGoalConfig()),
        trials=list(trials),
        history_version=history_version,
        ask_index=0,
        random_sources=RngTree(7),
    )


def buildLoo(problem: Problem, **fields: Any) -> LooCrossValidation:
    """The registered analysis, built the way a study builds it (resolve, then the builder).

    Args:
        problem: The problem.
        **fields: The fields of the configuration besides `type`.
    """
    resolved = resolveComponent(
        analysisRegistry(), {"type": "loo_cross_validation_v1", **fields}
    )
    analysis = resolved.entry.builder(
        resolved.config,
        problem=problem,
        goal=ExploreGoal.fromConfig(ExploreGoalConfig()),
        runtime=RuntimeConfig(),
    )
    assert isinstance(analysis, LooCrossValidation)
    return analysis


def runLoo(
    problem: Problem, trials: Sequence[Trial], surrogate: Surrogate, **fields: Any
) -> LooCrossValidationResult:
    """The analysis over a state built from the history."""
    return buildLoo(problem, **fields).compute(
        makeState(problem, trials), providerOf(surrogate)
    )


def conditionedOnTheOthers(member: Any) -> tuple[Tensor, Tensor]:
    """The oracle: for each training point, the model conditioned on all the other points,
    asked about that point, in the space of the model.

    Args:
        member: A fitted exact GP with `m` outputs (one, or a batch of them) and `n` points.

    Returns:
        The means and the variances of the held-out observations, noise included, each of
        shape `(n, m)` in double precision.
    """
    inputs = member.train_inputs[0]
    targets = member.train_targets
    n = targets.shape[-1]
    fixed = isinstance(member.likelihood, FixedNoiseGaussianLikelihood)
    noise = member.likelihood.noise.detach()
    means, variances = [], []
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        reduced = copy.deepcopy(member)
        reduced.set_train_data(
            inputs=inputs[..., keep, :], targets=targets[..., keep], strict=False
        )
        if fixed:
            reduced.likelihood.noise = noise[..., keep]
        with torch.no_grad():
            latent = reduced(inputs[..., i : i + 1, :])
        added = noise[..., i : i + 1] if fixed else noise
        means.append(latent.mean.reshape(-1))
        variances.append((latent.variance + added).reshape(-1))
    return torch.stack(means).double(), torch.stack(variances).double()


def inOutcomeUnits(member: Any, means: Tensor, variances: Tensor) -> tuple[Tensor, Tensor]:
    """The oracle's moments brought from the space of the model to the units of the outcomes,
    with the formulas of a standardization and of a log-normal.

    Args:
        member: The fitted model, whose outcome transform is undone.
        means: The means in the space of the model, shape `(n, m)`.
        variances: The variances there, shape `(n, m)`.

    Returns:
        The means and the standard deviations in the units of the outcomes.
    """
    transform = getattr(member, "outcome_transform", None)
    if transform is None:
        return means, variances.sqrt()
    steps = list(transform.values()) if hasattr(transform, "values") else [transform]
    for step in reversed(steps):
        kind = type(step).__name__
        if kind == "Standardize":
            spread = step.stdvs.detach().double().reshape(-1)
            means = step.means.detach().double().reshape(-1) + spread * means
            variances = spread**2 * variances
        else:
            assert kind == "StrictlyPositiveLog", kind  # what `log_v1` builds
            means, variances = (
                torch.exp(means + variances / 2),
                torch.expm1(variances) * torch.exp(2 * means + variances),
            )
    return means, variances.sqrt()
