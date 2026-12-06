"""The predicted mean and standard deviation of one outcome at every point of a grid."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class OutcomeGrid(BaseModel):
    """What the surrogate predicts for one outcome at every point of the grid, in the order
    of the points (specification 5.10, FR7, FR8).

    It is a part of `PredictionGridResult`, so it is frozen like the result it is in. `mean`
    and `std` have one entry for each point of the grid, listed with the last axis varying
    fastest (the order of `numpy.ravel` on an array of the shape of the grid). They are in the
    space that the result states, and in the units of the outcome. A point of the grid that
    breaks a constraint of the search space is not evaluated, and both of its entries are
    `None`: the result checks that the entries that are `None` are the same in `mean` and in
    `std`, and it checks them against its own list of the points that satisfy the constraints.

    A record is compared by value and written as JSON by `toDict` of the result that holds it.

    Attributes:
        outcome: The name of the outcome.
        mean: The predicted mean at each point, `None` where the point was not evaluated.
        std: The predicted standard deviation at each point, never negative, `None` where the
            point was not evaluated.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    outcome: str = Field(min_length=1, strict=True)
    mean: tuple[float | None, ...] = Field(min_length=1)
    std: tuple[float | None, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _requireMatchingEntries(self) -> Self:
        """Checks that `mean` and `std` cover the same points, and that no deviation is
        negative.

        Returns:
            The record itself.

        Raises:
            ValueError: naming the field, if the two do not have the same length, are not
                `None` at the same positions, or a standard deviation is negative.
        """
        if len(self.mean) != len(self.std):
            raise ValueError(
                f"mean holds {len(self.mean)} entries and std holds {len(self.std)}: both "
                "have one entry for each point of the grid"
            )
        for position, (mean, std) in enumerate(zip(self.mean, self.std, strict=True)):
            if (mean is None) != (std is None):
                raise ValueError(
                    f"The point {position} has a mean of {mean!r} and a std of {std!r}: a "
                    "point is evaluated, with both, or it is not, with neither"
                )
            if std is not None and std < 0.0:
                raise ValueError(
                    f"std holds {std!r} at the point {position}: a standard deviation is "
                    "zero or more"
                )
        return self
