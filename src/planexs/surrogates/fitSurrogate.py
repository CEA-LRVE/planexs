"""Fits a surrogate, chosen by configuration, to the completed trials of a history."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.surrogates.NoisePolicyConfig import NoisePolicyConfig
from planexs.surrogates.Surrogate import Surrogate
from planexs.surrogates.SurrogateBuildContext import SurrogateBuildContext
from planexs.surrogates.surrogateRegistry import surrogateRegistry
from planexs.surrogates.trialsToTensors import trialsToTensors


def fitSurrogate(
    config: ComponentConfig,
    *,
    problem: Problem,
    encoder: SearchSpaceEncoder,
    trials: Sequence[Trial],
    runtime: RuntimeConfig,
    generator: torch.Generator,
    parameterization_check: ParameterizationCheckConfig | None = None,
) -> Surrogate:
    """Fits the surrogate that `config` names to the completed trials, and binds it to the
    encoding and the outcomes (specification 5.6).

    This is the one place that does the whole job the pieces of the layer divide between them:
    the builder is looked up in the `surrogate` registry by the `type` of the configuration
    (never imported, specification 3.3), the completed trials become the tensors of a build
    context (`trialsToTensors`, which leaves out pending, failed and abandoned trials), the
    builder fits the native model, and the `Surrogate` wrapper binds the result to the problem.
    The composed policy fits its surrogate here, and so can anything else that needs the model
    for a history (specification 5.13), so that the model a caller reads is the one the policy
    uses.

    The surrogate models every outcome of the problem, in the order of the problem. What a
    builder does with the outcomes (a classifier takes one binary outcome) is the builder's own
    declared limit, checked when a study is built (specification 5.12).

    **The noise policy.** What to do when only some observations give a noise standard
    deviation is a setting of the surrogate (`SingleTaskGPConfig.noise_policy`), but it acts
    when the history becomes tensors and not when the model is fitted, so it is read here. A
    configuration that has no such field (a classifier of a binary outcome, which has no noise)
    gets the default of `NoisePolicyConfig`. That the setting is found by its name is a
    convention of the surrogate configurations and not a part of any contract.

    Args:
        config: The validated configuration of the surrogate, whose `type` is a registered
            name.
        problem: What can be varied and what is measured.
        encoder: The encoder of the problem's search space.
        trials: The history, in any state. Only completed trials are fitted.
        runtime: The precision and device of the tensors and of the fit.
        generator: The seeded generator that every random choice of the fit draws from.
        parameterization_check: The tolerances with which the surrogate checks the points it
            is asked about, as a study checks the points it is given. `None` means the
            defaults of `ParameterizationCheckConfig`.

    Returns:
        The fitted surrogate.

    Raises:
        ConfigError: if `config.type` is not a registered surrogate.
        ModelNotReadyError: if the history has too few completed trials for the surrogate to
            fit (it is not an invalid request: asking again with more data can succeed).
        SurrogateContextError: if the history cannot be turned into the data of a fit.
    """
    builder = surrogateRegistry().lookup(config.type).builder(config)
    noise_policy = getattr(config, "noise_policy", None)
    tensors = trialsToTensors(
        problem,
        encoder,
        trials,
        runtime,
        noise_policy if isinstance(noise_policy, NoisePolicyConfig) else None,
    )
    context = SurrogateBuildContext(
        problem=problem,
        encoder=encoder,
        train_inputs=tensors.train_inputs,
        train_outcomes=tensors.train_outcomes,
        train_noise_std=tensors.train_noise_std,
        generator=generator,
        runtime=runtime,
    )
    built = builder.build(context)
    return Surrogate(
        built,
        problem=problem,
        encoder=encoder,
        runtime=runtime,
        outcome_names=context.outcome_names,
        parameterization_check=parameterization_check,
    )
