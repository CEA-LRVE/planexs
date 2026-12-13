"""Groups trials by the parameterization they evaluated."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from planexs.analyses.parameterizationKey import parameterizationKey
from planexs.domain.Trial import Trial
from planexs.encoding.ParameterEncoding import LevelValue


def groupTrialsByParameterization(
    trials: Sequence[Trial],
) -> list[tuple[Mapping[str, LevelValue], tuple[int, ...]]]:
    """Groups trials by parameterization: a model predicts one value per point.

    The analyses that evaluate the surrogate at the points of the completed trials (the best
    posterior mean, the Pareto front of the posterior means) predict each distinct
    parameterization once, and let every trial that evaluated it stand for it.

    Args:
        trials: The trials to group, in the order they were made.

    Returns:
        One entry per distinct parameterization, in the order of its first trial: the
        parameterization and the identifiers of every trial that evaluated it, in the order
        they were made.
    """
    groups: dict[
        tuple[tuple[str, LevelValue], ...], tuple[Mapping[str, LevelValue], list[int]]
    ] = {}
    for trial in trials:
        _, ids = groups.setdefault(
            parameterizationKey(trial.parameters), (trial.parameters, [])
        )
        ids.append(trial.id)
    return [(parameters, tuple(ids)) for parameters, ids in groups.values()]
