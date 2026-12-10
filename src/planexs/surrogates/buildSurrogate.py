"""Builds a fitted surrogate from a problem, a configuration and trials, with no study."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.RngTree import RngTree
from planexs.core.validateConfig import validateConfig
from planexs.domain.ParameterizationError import ParameterizationError
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.encoding.torch_runtime import torchGenerator
from planexs.surrogates.BuildSurrogateConfig import BuildSurrogateConfig
from planexs.surrogates.fitSurrogate import fitSurrogate
from planexs.surrogates.resolveSurrogateConfig import resolveSurrogateConfig
from planexs.surrogates.Surrogate import Surrogate
from planexs.surrogates.SurrogateContextError import SurrogateContextError

logger = logging.getLogger(__name__)

#: The path of the stream that the fit draws from, as the specification names a component
#: (specification 5.11). It is not under `policy.`: there is no policy here, so this stream
#: is its own and never the one a study's policy uses for its surrogate.
_SURROGATE_PATH = "surrogate"


def buildSurrogate(
    problem: Problem,
    config: Mapping[str, Any] | ComponentConfig,
    trials: Sequence[Trial],
    options: BuildSurrogateConfig | Mapping[str, Any] | None = None,
) -> Surrogate:
    """Fits the surrogate that `config` names to observations, and returns it, with no study
    (specification 5.6, FR22).

    A `Surrogate` works without a study: this is the entry that builds one from what a caller
    already has, a problem, the configuration of a surrogate and a list of observed points, and
    nothing else. No goal is needed, no policy, no history and no ask or tell: the result
    predicts (`Surrogate.predict`), draws posterior samples and exposes its native model, and
    the analyses of the surrogate layer can read it. It does the same job as the study's own
    surrogate access (`Study.surrogate`), so the same data and configuration give the same
    model either way.

    **The observations are trials.** A point with its measurement is a completed trial
    (specification 4: "a trial is one parameterization with an identity and a state", and data
    gathered elsewhere enters a study as a completed trial). Give each row of a table as
    `Trial(id=..., parameters={...}, state=TrialState.completed,
    observation=Observation.create(problem.outcomes, {...}))`, or hand over the trials of a
    study (`Study.trials()`) or of a snapshot as they are. **Only completed trials are
    fitted:** a pending, failed or abandoned trial in the list is left out, which is what a
    study's history needs, so a table of results has no reason to hold any. Rows keep the
    order given, and a replicated measurement of one parameterization is a row of its own.

    **What is checked, and when.** Everything that can be wrong with the inputs is reported
    here, before any fit, with the name of what is at fault (specification 3.6):

    1. `config` is resolved through the `surrogate` registry (`resolveSurrogateConfig`): an
       unknown `type`, an unknown field or a wrong value is a `ConfigError` with the path of
       the field;
    2. each completed trial's parameterization is checked against the problem
       (`Problem.validateParameterization`, with the tolerances of
       `options.parameterization_check`), so a value outside its range, a constraint that is
       violated or a name the search space does not have is reported with the trial's id;
    3. the trials become tensors (`trialsToTensors`): a completed trial with no value for an
       outcome of the problem is refused.

    Whether the surrogate fits the problem (a classifier takes one binary outcome) and whether
    there are enough observations are the surrogate's own declared limits, and its builder
    reports them: too few completed trials is a `ModelNotReadyError`, which is not an invalid
    request, since asking again with more rows can succeed.

    **Reproducibility.** The fit draws all its random numbers from one stream, derived from
    `options.seed` by the same derivation as a study's (`RngTree`, ask index 0, the path
    `surrogate`), and never from a global random state (specification 3.7). The same seed, data
    and configuration give the same surrogate in every process. With no seed, entropy is drawn
    from the operating system and logged at INFO, and passing it back as the seed rebuilds the
    fit.

    **Tolerances.** The tolerances that check the observations are also the ones the surrogate
    keeps for the points it is asked about (`Surrogate.predict`, `Surrogate.sample`), so a
    point that was accepted as an observation can be predicted.

    **Encoding.** The surrogate is bound to the encoding of `options.encoder` and predicts from
    parameterizations, so a caller never handles the unit cube. The study's own surrogate uses
    the encoding of its policy; two surrogates fitted with different encoder settings are two
    models, and neither is wrong.

    Args:
        problem: What can be varied and what is measured. Its outcomes are the ones the
            surrogate models, in the order of the problem.
        config: The configuration of the surrogate: a mapping whose `type` is the registered
            name of a surrogate (for example `{"type": "single_task_gp_v1"}`), or a validated
            configuration object.
        trials: The observed points. Only the completed ones are fitted.
        options: The runtime settings, the encoder settings, the tolerances of the check and
            the seed: a `BuildSurrogateConfig`, or a mapping that validates as one. `None`
            means the defaults of `BuildSurrogateConfig`.

    Returns:
        The fitted surrogate, covering every outcome of the problem.

    Raises:
        ConfigError: if `problem` is not a `Problem`, `trials` is not a sequence of `Trial`,
            `options` is neither a `BuildSurrogateConfig` nor a mapping, or `config` or
            `options` does not validate (the message names the field).
        SurrogateContextError: if a completed trial's parameterization is refused by the
            problem, or its observation has no value for an outcome, or its parameters cannot
            be encoded. The message names the trial.
        ModelNotReadyError: if there are too few completed trials for the surrogate to fit.
        RegistryError: if the surrogate is registered with a schema that is not a component
            configuration, a defect of the registration.
    """
    _requireProblem(problem)
    _requireTrials(trials)
    settings = _options(options)
    resolved = resolveSurrogateConfig(config)
    for trial in trials:
        if trial.state is TrialState.completed:
            _checkAgainstProblem(problem, trial, settings)
    tree = RngTree(settings.seed)
    if settings.seed is None:
        logger.info(
            "buildSurrogate: no seed was given; drew entropy %d from the operating system. "
            "Pass it as the seed to rebuild this fit.",
            tree.entropy,
        )
    encoder = SearchSpaceEncoder(problem.search_space, settings.runtime, settings.encoder)
    return fitSurrogate(
        resolved,
        problem=problem,
        encoder=encoder,
        trials=trials,
        runtime=settings.runtime,
        generator=torchGenerator(tree.seed(0, _SURROGATE_PATH), settings.runtime),
        parameterization_check=settings.parameterization_check,
    )


def _requireProblem(problem: object) -> None:
    """Checks the type of the problem, so that a mistake is reported by name here and not as
    an `AttributeError` inside a later step.

    Args:
        problem: The argument.

    Raises:
        ConfigError: if it is not a `Problem`.
    """
    if not isinstance(problem, Problem):
        raise ConfigError(
            f"A surrogate is fitted for a Problem, but got {type(problem).__name__}.",
            component="buildSurrogate",
            field_path="problem",
            suggestion="build it with `Problem(search_space=..., outcomes=[...])`",
        )


def _requireTrials(trials: object) -> None:
    """Checks that the observations are a sequence of trials.

    A single trial, a string or a mapping is a sequence of the wrong kind of thing, and is
    reported as such instead of being iterated.

    Args:
        trials: The argument.

    Raises:
        ConfigError: if it is not a sequence of `Trial`.
    """
    if (
        not isinstance(trials, Sequence)
        or isinstance(trials, str | bytes)
        or not all(isinstance(trial, Trial) for trial in trials)
    ):
        raise ConfigError(
            f"The observations of a surrogate must be a sequence of Trial, but got "
            f"{type(trials).__name__}.",
            component="buildSurrogate",
            field_path="trials",
            suggestion="give each row as a completed Trial, for example "
            "`Trial(id=0, parameters={...}, state=TrialState.completed, "
            "observation=Observation.create(problem.outcomes, {...}))`",
        )


def _options(options: BuildSurrogateConfig | Mapping[str, Any] | None) -> BuildSurrogateConfig:
    """Reads the options of the build, with every default filled in.

    Args:
        options: The options, an instance of `BuildSurrogateConfig`, a mapping that validates
            as one, or `None` for the defaults.

    Returns:
        The options.

    Raises:
        ConfigError: if it is none of these, or the mapping does not validate (the message
            names the field, for example `runtime.dtype`).
    """
    if options is None:
        return BuildSurrogateConfig()
    if isinstance(options, BuildSurrogateConfig):
        return options
    if isinstance(options, Mapping):
        return validateConfig(BuildSurrogateConfig, options, label="the surrogate options")
    raise ConfigError(
        f"The options of buildSurrogate must be a BuildSurrogateConfig or a mapping, but got "
        f"{type(options).__name__}.",
        component="buildSurrogate",
        field_path="options",
        suggestion="give a mapping such as {'seed': 7}, or leave it out for the defaults",
    )


def _checkAgainstProblem(
    problem: Problem, trial: Trial, settings: BuildSurrogateConfig
) -> None:
    """Checks one completed trial's parameterization against the problem.

    Args:
        problem: What can be varied.
        trial: A completed trial.
        settings: The options, whose `parameterization_check` holds the tolerances.

    Raises:
        SurrogateContextError: if the problem refuses the parameterization. The message names
            the trial and says why.
    """
    try:
        problem.validateParameterization(trial.parameters, settings.parameterization_check)
    except ParameterizationError as error:
        raise SurrogateContextError(
            f"Trial {trial.id} is not a legal point of the problem: {error}",
            component=f"trial {trial.id}",
            field_path="parameters",
            suggestion="correct the row, or leave it out; an observation outside the search "
            "space cannot be encoded for the surrogate",
        ) from error
