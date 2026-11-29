"""One point that a best-point analysis ranks, with the values it is ranked by."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from planexs.encoding.ParameterEncoding import LevelValue


@dataclass(frozen=True, slots=True, kw_only=True)
class RankedPoint:
    """A parameterization together with the value of each outcome that the ranking reads
    (specification 5.10).

    The analyses that answer an optimize goal differ in where the values come from: what a
    trial measured, or what a surrogate predicts at a point. They all hand `selectBestPoint`
    a list of these, and it does the same thing with each: admit it or not, score it, and keep
    the best. A point can stand for several trials, because a model predicts the same value at
    every evaluation of one parameterization, and it stands for none when it is a candidate
    that was never evaluated.

    It is built with keywords and is frozen.

    Attributes:
        parameters: The parameterization, on natural values.
        values: The value of each outcome at the point, in the units of the outcomes.
        trial_ids: The identifiers of the completed trials this point stands for, empty for a
            candidate that was never evaluated.
        std: The standard deviation of each value, when the values are predicted, or `None`.
    """

    parameters: Mapping[str, LevelValue]
    values: Mapping[str, float]
    trial_ids: tuple[int, ...] = ()
    std: Mapping[str, float] | None = None
