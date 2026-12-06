"""The result of the prediction-grid analysis: mean and deviation of each outcome on a grid."""

from __future__ import annotations

import math
from typing import Self

from pydantic import Field, model_validator

from planexs.analyses.AnalysisResult import AnalysisResult
from planexs.analyses.FixedParameter import FixedParameter
from planexs.analyses.GridAxis import GridAxis
from planexs.analyses.OutcomeGrid import OutcomeGrid
from planexs.core.ConfigError import ConfigError
from planexs.surrogates.PredictionSpace import PredictionSpace


class PredictionGridResult(AnalysisResult):
    """What the surrogate predicts for each outcome on a grid or a slice of the search space
    (specification 5.10, 3.11; FR7, FR8).

    **The grid** is the product of the `axes`: each axis is a parameter and the values it took,
    and every other searched parameter was held at one value, listed in `fixed`. The points of
    the grid are listed with the last axis varying fastest, which is the order of
    `numpy.ravel` on an array of shape `shape`, so a reader who wants a map reshapes with
    `numpy.asarray(grid.mean).reshape(result.shape)`. The point `(i, j, ...)` takes the value
    `axes[0].values[i]` for the first axis, `axes[1].values[j]` for the second, and so on.
    The values that the surrogate was asked about are the decoded ones: a conditional
    parameter that does not exist at a point is absent from it, and a derived one is computed.

    **What it describes** (specification 3.11). `space` says which function the numbers
    belong to: `"latent"`, the latent function of the surrogate with no observation noise (for
    a classifier, on the scale of its link and not a probability), or `"response"`, a new
    measurement of the outcome, or the outcome as the link of the surrogate reads it.
    `includes_observation_noise` says whether `std` includes the noise. A model fitted to few
    observations predicts little worth reading, so the result says how many observations the
    surrogate was fitted on and whether the builder judged that count too small to trust.

    **Points that were not evaluated.** A point of the grid that breaks a constraint of the
    search space is not a legal point of the problem, so the surrogate is not asked about it:
    `is_feasible` is `False` there and every outcome has `None` for it. The result holds at
    least one feasible point, and every entry of `is_feasible` is checked against the entries
    that are `None`.

    A result is checked when it is built: the axes and the fixed parameters are over distinct
    parameters and share none, the lengths agree with the shape, and the outcomes are distinct
    and cover the same points. It is frozen, and so is everything in it, and is written as JSON
    with `toDict`.

    Attributes:
        space: The space that `mean` and `std` describe.
        includes_observation_noise: Whether `std` includes the observation noise.
        n_observations: How many observations the surrogate was fitted on.
        is_low_data: Whether the builder judged that count too small for the model to be
            trusted.
        axes: The parameters that varied, in the order of the axes of the grid, at least one.
        fixed: The searched parameters that were held at one value, with the value and its
            source, in the order of the search space.
        is_feasible: For each point of the grid, whether it satisfies the constraints of the
            search space, and so was evaluated.
        outcomes: The prediction for each reported outcome, at least one.
    """

    space: PredictionSpace
    includes_observation_noise: bool = Field(strict=True)
    n_observations: int = Field(ge=0, strict=True)
    is_low_data: bool = Field(strict=True)
    axes: tuple[GridAxis, ...] = Field(min_length=1)
    fixed: tuple[FixedParameter, ...]
    is_feasible: tuple[bool, ...] = Field(min_length=1)
    outcomes: tuple[OutcomeGrid, ...] = Field(min_length=1)

    @property
    def shape(self) -> tuple[int, ...]:
        """The number of values along each axis, in the order of the axes (cheap,
        snake_case).
        """
        return tuple(len(axis.values) for axis in self.axes)

    @property
    def n_points(self) -> int:
        """The number of points of the grid, evaluated or not: the product of `shape` (cheap
        arithmetic, snake_case).
        """
        return math.prod(self.shape)

    @property
    def n_feasible(self) -> int:
        """The number of points that satisfy the constraints and were evaluated (a count over
        the stored flags: cheap, snake_case).
        """
        return sum(self.is_feasible)

    def forOutcome(self, outcome: str) -> OutcomeGrid:
        """The prediction for one outcome.

        Args:
            outcome: The name of a reported outcome.

        Returns:
            Its record.

        Raises:
            ConfigError: if the outcome was not reported. The message lists those that were.
        """
        for record in self.outcomes:
            if record.outcome == outcome:
                return record
        raise ConfigError(
            f"The outcome {outcome!r} is not in the result; it holds "
            f"{[record.outcome for record in self.outcomes]!r}.",
            component="prediction grid result",
            field_path="outcome",
            suggestion="ask for one of the reported outcomes",
        )

    @model_validator(mode="after")
    def _requireConsistentGrid(self) -> Self:
        """Checks that the axes, the fixed parameters, the flags and the outcomes describe one
        grid.

        Returns:
            The result itself.

        Raises:
            ValueError: naming the field, if a parameter is named twice among the axes and the
                fixed parameters, no point is feasible, the flags or an outcome do not hold
                one entry for each point, an outcome repeats, or an outcome has `None` at
                other points than the flags say.
        """
        names = [axis.parameter for axis in self.axes] + [
            item.parameter for item in self.fixed
        ]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(
                f"The parameters {repeated} are named more than once among the axes and the "
                "fixed parameters: a parameter varies along one axis or is held at one value"
            )
        if len(self.is_feasible) != self.n_points:
            raise ValueError(
                f"is_feasible holds {len(self.is_feasible)} entries, but the axes of shape "
                f"{self.shape} give {self.n_points} points"
            )
        if not any(self.is_feasible):
            raise ValueError(
                "no point of the grid is feasible: a result holds at least one evaluated point"
            )
        outcome_names = [record.outcome for record in self.outcomes]
        duplicated = sorted({name for name in outcome_names if outcome_names.count(name) > 1})
        if duplicated:
            raise ValueError(
                f"The outcomes of a result must be distinct, but {duplicated} repeat"
            )
        for record in self.outcomes:
            if len(record.mean) != self.n_points:
                raise ValueError(
                    f"The outcome {record.outcome!r} holds {len(record.mean)} points, but the "
                    f"grid has {self.n_points}"
                )
            evaluated = tuple(mean is not None for mean in record.mean)
            if evaluated != self.is_feasible:
                raise ValueError(
                    f"The outcome {record.outcome!r} was evaluated at other points than "
                    "is_feasible says: a point is evaluated exactly when it is feasible"
                )
        return self
