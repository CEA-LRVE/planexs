"""Fakes shared by the tests of the prediction-grid analysis (roadmap task P7-06).

The surrogates are real `Surrogate`s, with their real encoders, over native models whose
posterior mean is a known function of the encoded point (`ProfileModel`, `FunctionModel`), so
that every value of a grid is worked out from the function and not from the code under test.

The problems have real parameters in `[0, 1]` unless a test says otherwise, so that the
encoding is the identity and a function of the encoded point is also a function of the natural
value. The conditional problem lays its columns out as the encoder does: the choice `kind` is a
one-hot block of three columns (0 to 2), `extra` is column 3 and `x` is column 4.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from level_set_fakes import (
    ProfileModel,
    makeLevelGoal,
    makeLevelState,
    makeProfileSurrogate,
    providerOf,
)

from planexs import Categorical, Derived, Fixed, Integer, Real, SearchSpace
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.PredictionGrid import PredictionGrid
from planexs.analyses.PredictionGridResult import PredictionGridResult
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.constraints.LinearConstraint import LinearConstraint
from planexs.domain.constraints.NonlinearConstraint import NonlinearConstraint
from planexs.domain.Outcome import Outcome
from planexs.domain.parameters.Range import Range
from planexs.domain.Problem import Problem
from planexs.surrogates.Surrogate import Surrogate

__all__ = [
    "KINDS",
    "ProfileModel",
    "axis",
    "buildGrid",
    "makeConditionalProblem",
    "makeCube",
    "makeLevelGoal",
    "makeLevelState",
    "makeMixedProblem",
    "makeProfileSurrogate",
    "providerOf",
    "runGrid",
]

#: The levels of the choice of the conditional problem. `extra` exists only when it is `b`.
KINDS = ["a", "b", "c"]


def axis(parameter: str, **fields: Any) -> dict[str, Any]:
    """The configuration of one axis, as a mapping a configuration file could hold."""
    return {"parameter": parameter, **fields}


def buildGrid(
    problem: Problem, *, runtime: RuntimeConfig | None = None, **fields: Any
) -> PredictionGrid:
    """The registered analysis, built the way a study builds it (resolve, then the builder).

    Args:
        problem: The problem.
        runtime: The runtime settings. `None` means `RuntimeConfig()`.
        **fields: The fields of the configuration besides `type`.
    """
    resolved = resolveComponent(analysisRegistry(), {"type": "prediction_grid_v1", **fields})
    analysis = resolved.entry.builder(
        resolved.config,
        problem=problem,
        goal=makeLevelGoal(problem.outcomes[0].name, 0.5),
        runtime=RuntimeConfig() if runtime is None else runtime,
    )
    assert isinstance(analysis, PredictionGrid)
    return analysis


def runGrid(
    problem: Problem,
    surrogate: Surrogate,
    *,
    runtime: RuntimeConfig | None = None,
    **fields: Any,
) -> PredictionGridResult:
    """The analysis over a state built from `problem`, given `surrogate`."""
    return buildGrid(problem, runtime=runtime, **fields).compute(
        makeLevelState(problem), providerOf(surrogate)
    )


def makeCube(
    *names: str,
    defaults: Mapping[str, float] | None = None,
    constraints: Sequence[LinearConstraint | NonlinearConstraint] = (),
    outcomes: Sequence[str] = ("y",),
) -> Problem:
    """Real parameters with the given names, each in `[0, 1]`, so that the encoding is the
    identity and a function of the encoded point is also a function of the natural value.

    Args:
        *names: The names of the parameters, in order.
        defaults: The default of the parameters that have one.
        constraints: Constraints on the parameters.
        outcomes: The names of the continuous outcomes.
    """
    given = {} if defaults is None else defaults
    return Problem(
        search_space=SearchSpace(
            [Real(name, 0.0, 1.0, default=given.get(name)) for name in names],
            list(constraints),
        ),
        outcomes=[Outcome(name=name, type="continuous") for name in outcomes],
    )


def makeConditionalProblem() -> Problem:
    """A choice `kind`, a real `extra` that exists only when `kind` is `b`, and a real `x`."""
    return Problem(
        search_space=SearchSpace(
            [
                Categorical("kind", KINDS, dependent_parameters={"b": ["extra"]}),
                Real("extra", 0.0, 1.0),
                Real("x", 0.0, 1.0),
            ]
        ),
        outcomes=[Outcome(name="y", type="continuous")],
    )


def makeMixedProblem() -> Problem:
    """A log-scaled real, an integer, a stepped real, a choice, a fixed value and a derived
    parameter: every kind of parameter that an axis or a held value can meet.
    """
    return Problem(
        search_space=SearchSpace(
            [
                Range("rate", (0.01, 1.0), scaling="log", default=0.1),
                Integer("depth", 1, 3, default=2),
                Range("share", (0.0, 1.0), step_size=0.1, default=0.5),
                Categorical("solver", ["adam", "sgd"], default="adam"),
                Fixed("version", 3),
                Derived("double_rate", "rate * 2", "float"),
            ]
        ),
        outcomes=[Outcome(name="y", type="continuous")],
    )
