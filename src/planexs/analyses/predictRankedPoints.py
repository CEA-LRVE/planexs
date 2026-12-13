"""Predicts the outcomes at a list of parameterizations and pairs each with its trials."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from planexs.analyses.RankedPoint import RankedPoint
from planexs.encoding.ParameterEncoding import LevelValue
from planexs.surrogates.Surrogate import Surrogate


def predictRankedPoints(
    surrogate: Surrogate,
    parameterizations: Sequence[Mapping[str, LevelValue]],
    trial_ids: Sequence[tuple[int, ...]],
) -> list[RankedPoint]:
    """Predicts the outcomes at the points and pairs each with the trials that stand for it.

    One batched call of the surrogate gives the posterior mean and standard deviation of every
    outcome it covers, for the latent function with no observation noise (the default of
    `Surrogate.predict`), in the units of the outcomes.

    Args:
        surrogate: The fitted surrogate.
        parameterizations: The points to predict, observed ones first.
        trial_ids: For the first points, the trials that evaluated each, in the same order.
            The points after them (a sample, for example) are no trial's.

    Returns:
        One ranked point for each parameterization, with the posterior mean and the standard
        deviation of every outcome the surrogate covers.
    """
    prediction = surrogate.predict(parameterizations)
    return [
        RankedPoint(
            parameters=parameters,
            values={name: prediction.mean[name][index] for name in prediction.outcomes},
            std={name: prediction.std[name][index] for name in prediction.outcomes},
            trial_ids=trial_ids[index] if index < len(trial_ids) else (),
        )
        for index, parameters in enumerate(parameterizations)
    ]
