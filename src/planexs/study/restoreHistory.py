"""Rebuilds the history of a study from the trials a snapshot stored."""

from __future__ import annotations

from collections.abc import Sequence

from planexs.core.ConfigError import ConfigError
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.ParameterizationError import ParameterizationError
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.study.History import History


def restoreHistory(
    trials: Sequence[Trial],
    version: int,
    *,
    problem: Problem,
    check: ParameterizationCheckConfig,
    where: str,
) -> History:
    """Checks that the stored trials fit the problem, and rebuilds the history from them
    (specification 5.11; ADR-0014 decision 3).

    A snapshot holds the trials as the domain validated them: a completed trial has an
    observation and a failed one a reason, and the ids and the version are consistent. What the
    document cannot know is the problem that it was loaded into, so that is checked here, with
    the tolerances the study uses everywhere else (`Study.attach`, `Study.ask`): the
    parameterization of every trial, in every state, must be legal for the problem, and the
    observation of a completed trial must be for the outcomes of the problem. A document that
    was edited by hand, or one that belongs to another problem, is refused here with the trial
    named, and not later by a surrogate that cannot read it.

    The observation is checked for its names and its noise, not for the values of its
    outcomes. A stored value is in the stored form (a label is `1.0`), which the kind of an
    outcome does not accept as a reported value, so it is not judged by the kind a second time
    (`Observation`).

    Nothing is replayed: the history is made as it was saved, and no component is told of any
    change. The state that a component kept of these trials is in the snapshot, under the path
    of the component, and is given back separately (`Study.restoreComponentStates`).

    Args:
        trials: Every trial, in every state, in order of id.
        version: The version of the history when it was saved.
        problem: The problem of the study that is being rebuilt.
        check: The tolerances of the study's parameterization check.
        where: Where the trials come from, for the message: a repository's location.

    Returns:
        The history, holding the trials and the version it had when it was saved.

    Raises:
        ConfigError: if a trial is not legal for the problem or its observation does not
            match the outcomes. The first one found is named, with its id and the path of the
            field (`trials[3].parameters`). Also if the ids or the version are not those of a
            history.
    """
    outcomes = {outcome.name: outcome for outcome in problem.outcomes}
    for position, trial in enumerate(trials):
        try:
            problem.validateParameterization(trial.parameters, check)
        except ParameterizationError as error:
            raise ConfigError(
                f"The trial {trial.id} in {where} does not fit the problem. {error.message}",
                component="snapshot",
                field_path=f"trials[{position}].parameters",
                suggestion="load the snapshot into the study it was saved from, or correct "
                "the trial",
            ) from error
        observation = trial.observation
        if observation is None:
            continue
        faults: list[str] = []
        missing = [name for name in outcomes if name not in observation.values]
        unknown = [name for name in observation.values if name not in outcomes]
        if missing:
            faults.append(f"no value for {missing!r}")
        if unknown:
            faults.append(f"a value for {unknown!r}, which is no outcome")
        for name in observation.noise_std:
            if name not in outcomes:
                faults.append(f"a noise standard deviation for {name!r}, which is no outcome")
            elif not outcomes[name].kind().allows_noise:
                faults.append(
                    f"a noise standard deviation for {name!r}, whose kind "
                    f"{outcomes[name].type!r} has none"
                )
        if faults:
            raise ConfigError(
                f"The observation of the trial {trial.id} in {where} does not match the "
                f"outcomes {list(outcomes)!r}: it has {' and it has '.join(faults)}.",
                component="snapshot",
                field_path=f"trials[{position}].observation",
                suggestion="load the snapshot into the study it was saved from, or correct "
                "the observation",
            )
    return History.restore(trials, version)
