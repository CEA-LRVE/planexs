"""Draws a sample of feasible parameterizations for an analysis to evaluate a model at."""

from __future__ import annotations

import numpy as np
from botorch.exceptions.errors import InfeasibilityError

from planexs.analyses.AnalysisState import AnalysisState
from planexs.core.ConfigError import ConfigError
from planexs.encoding.EncodedConstraints import EncodedConstraints
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig
from planexs.encoding.ParameterEncoding import LevelValue
from planexs.encoding.sampleFeasibleEncoded import sampleFeasibleEncoded
from planexs.surrogates.Surrogate import Surrogate


def sampleCandidateParameterizations(
    state: AnalysisState,
    surrogate: Surrogate,
    *,
    count: int,
    sampling: FeasibleSamplingConfig,
    component: str,
    path: str,
    field_path: str,
    suggestion: str,
) -> list[dict[str, LevelValue]]:
    """Draws feasible points of the search space, for an analysis that evaluates the model on
    a set of candidates (specification 5.10).

    The points are drawn by the sampler that the designs use, inside the constraints of the
    search space, on the encoding of the surrogate (so that what is decoded here is what the
    surrogate encodes again), with a seed that comes from the random sources of the state, so
    that the same state gives the same points (specification 3.7). The sampling settings are
    those the constraints are built with, which is where the sampler reads them from, as for
    the designs. A candidate that is not an observed point or a point of a grid is a choice of
    the analysis, and the layers of specification 5.1 do not let `analyses` depend on
    `designs`, so the sampler is used directly, as `best_posterior_mean_v1` does.

    Args:
        state: The state, which gives the random stream of the analysis.
        surrogate: The surrogate, which gives the problem and the encoder.
        count: How many points to draw, one or more.
        sampling: The settings of the feasible sampler.
        component: Who an error is about, for example `analysis 'level_set_estimate_v1'`.
        path: The path of the stream of the analysis in the random sources, for example
            `analysis.level_set_estimate_v1`.
        field_path: The field of the configuration to name in the error, for example
            `n_candidates`.
        suggestion: What the error tells the caller to do, for example `give a grid`.

    Returns:
        `count` parameterizations, decoded onto natural values and legal for the problem.
        There are fewer distinct ones if the feasible region holds fewer: the sampler repeats
        what it found.

    Raises:
        ConfigError: if the constraints leave no feasible point to draw. The sampler reports
            that in two ways, a `RuntimeError` when its rounds find nothing and the engine's
            `InfeasibilityError` when the linear constraints are an empty polytope, and both
            are turned into this error, which names the analysis.
    """
    encoder = surrogate.encoder
    generator = state.generatorFor(path)
    seed = int(generator.integers(np.iinfo(np.int32).max))
    constraints = EncodedConstraints(surrogate.problem.search_space, encoder, sampling)
    try:
        encoded = sampleFeasibleEncoded(
            encoder,
            constraints,
            count,
            seed=seed,
            snap=True,
        )
    except (RuntimeError, InfeasibilityError) as error:
        raise ConfigError(
            f"The {component} could not draw a candidate point inside the constraints of "
            f"the search space: {error}",
            component=component,
            field_path=field_path,
            suggestion=suggestion,
        ) from error
    return [encoder.decode(row) for row in encoded]
