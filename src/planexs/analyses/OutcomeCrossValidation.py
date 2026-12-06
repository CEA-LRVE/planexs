"""The leave-one-out diagnostics of one outcome."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import NormalDist

from pydantic import BaseModel, ConfigDict, Field

from planexs.analyses.HeldOutPoint import HeldOutPoint


class OutcomeCrossValidation(BaseModel):
    """The held-out predictions of one outcome, and how often they covered the observation
    (specification 5.10, FR8).

    It is an immutable record, part of a `LooCrossValidationResult`, which checks that
    `coverage` follows from the points.

    Attributes:
        outcome: The name of the outcome.
        points: One held-out point for each completed trial, in the order of the history.
        coverage: For each coverage level of the result, in its order, the share of the points
            whose observation lies in the central predictive interval of that probability.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    outcome: str = Field(min_length=1)
    points: tuple[HeldOutPoint, ...] = Field(min_length=1)
    coverage: tuple[float, ...] = Field(min_length=1)

    @staticmethod
    def empiricalCoverage(points: Sequence[HeldOutPoint], level: float) -> float:
        """The share of the points whose observation lies in the central interval that holds
        the probability `level`.

        A predictive distribution is Gaussian in the space of the standardized residuals, so
        the interval is the residuals of magnitude at most the normal quantile of
        `(1 + level) / 2`, its ends included. It is computed from the lower tail, which stays
        accurate for a level close to 1.

        Args:
            points: The held-out points, at least one.
            level: The probability of the interval, strictly between 0 and 1.

        Returns:
            The share, between 0 and 1.
        """
        half_width = -NormalDist().inv_cdf((1.0 - level) / 2.0)
        inside = sum(abs(point.standardized_residual) <= half_width for point in points)
        return inside / len(points)
