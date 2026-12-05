"""Fakes shared by the tests of the parameter-importance analysis (roadmap task P7-05).

The surrogates are real `Surrogate`s, with their real encoders, over native models whose
posterior mean is a known function of the point (`ProfileModel`), so that every index has a
value worked out from the function and not from the code under test. The most important is
the Ishigami function, the standard test of a sensitivity method, whose indices are known in
closed form.

The problems have real parameters whose encoding is the identity on `[0, 1]`, unless a test
says otherwise, so a function of the encoded point is also a function of the natural value.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from level_set_fakes import (
    ProfileModel,
    makeLevelGoal,
    makeLevelState,
    makeProfileSurrogate,
    providerOf,
)
from torch import Tensor

from planexs import Real, SearchSpace
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.ParameterImportance import ParameterImportance
from planexs.analyses.ParameterImportanceResult import ParameterImportanceResult
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.surrogates.Surrogate import Surrogate

__all__ = [
    "ISHIGAMI_FIRST",
    "ISHIGAMI_TOTAL",
    "ISHIGAMI_VARIANCE",
    "ProfileModel",
    "buildImportance",
    "ishigami",
    "makeBox",
    "makeLevelGoal",
    "makeLevelState",
    "makeProfileSurrogate",
    "providerOf",
    "runImportance",
]

#: The two constants of the Ishigami function, `sin(x1) + A sin(x2)^2 + B x3^4 sin(x1)`.
A = 7.0
B = 0.1

#: The variance of the function over `x1, x2, x3` uniform on `[-pi, pi]`, and the parts of it
#: that its closed form gives: `V1` from `x1` alone (the second-order term of `x1` included),
#: `V2` from `x2` alone, and `V13` from the interaction of `x1` and `x3`. `x3` has no effect
#: on its own, so its first-order index is exactly zero. These are the formulas of the
#: literature (Sobol and Levitan, 1999), not numbers read off a run.
_V = A**2 / 8 + B * math.pi**4 / 5 + B**2 * math.pi**8 / 18 + 0.5
_V1 = B * math.pi**4 / 5 + B**2 * math.pi**8 / 50 + 0.5
_V2 = A**2 / 8
_V13 = B**2 * math.pi**8 * 8 / 225

ISHIGAMI_VARIANCE = _V
ISHIGAMI_FIRST = np.array([_V1, _V2, 0.0]) / _V
ISHIGAMI_TOTAL = np.array([_V1 + _V13, _V2, _V13]) / _V


def ishigami(X: Tensor) -> Tensor:
    """The Ishigami function of encoded points `X` of shape `(..., 3)`, each coordinate in
    `[0, 1]` standing for `[-pi, pi]`.
    """
    x = -math.pi + 2 * math.pi * X
    return (
        torch.sin(x[..., 0])
        + A * torch.sin(x[..., 1]) ** 2
        + B * x[..., 2] ** 4 * torch.sin(x[..., 0])
    )


def makeBox(*names: str, outcome: str = "y", kind: str = "continuous") -> Problem:
    """A problem with one real parameter in `[0, 1]` for each name, and one outcome."""
    return Problem(
        search_space=SearchSpace([Real(name, 0.0, 1.0) for name in names]),
        outcomes=[Outcome(name=outcome, type=kind)],
    )


def buildImportance(problem: Problem, **fields: Any) -> ParameterImportance:
    """The registered analysis, built the way a study builds it (resolve, then the builder).

    Args:
        problem: The problem.
        **fields: The fields of the configuration besides `type`.
    """
    resolved = resolveComponent(
        analysisRegistry(), {"type": "parameter_importance_v1", **fields}
    )
    analysis = resolved.entry.builder(
        resolved.config,
        problem=problem,
        goal=makeLevelGoal(problem.outcomes[0].name, 0.5),
        runtime=RuntimeConfig(),
    )
    assert isinstance(analysis, ParameterImportance)
    return analysis


def runImportance(
    problem: Problem, surrogate: Surrogate, *, seed: int = 7, **fields: Any
) -> ParameterImportanceResult:
    """The analysis over a state built from `problem`, with the given random seed."""
    return buildImportance(problem, **fields).compute(
        makeLevelState(problem, seed=seed), providerOf(surrogate)
    )
