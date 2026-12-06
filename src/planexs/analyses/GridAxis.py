"""One axis of an evaluated prediction grid: a parameter and the values it took."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from planexs.encoding.ParameterEncoding import LevelValue


class GridAxis(BaseModel):
    """A parameter that varied over the grid, with the values it took, in order
    (specification 5.10, FR7).

    It is a part of `PredictionGridResult`, so it is frozen like the result it is in. The
    values are the ones that the grid was evaluated at: for an axis over a range they are the
    values that the encoder gives to the points spread over it, rounded onto the values the
    range can take, with values that rounding made equal kept once, so there can be fewer
    than were asked for. They are distinct, and on natural values.

    A record is compared by value and written as JSON by `toDict` of the result that holds it.

    Attributes:
        parameter: The name of the parameter.
        values: The values it took, at least one, in the order of the axis.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    parameter: str = Field(min_length=1, strict=True)
    values: tuple[LevelValue, ...] = Field(min_length=1)

    @field_validator("values")
    @classmethod
    def _requireDistinctValues(cls, value: tuple[LevelValue, ...]) -> tuple[LevelValue, ...]:
        """Refuses an axis that holds a value twice.

        Args:
            value: The values.

        Returns:
            The values, unchanged.

        Raises:
            ValueError: naming the repeated values.
        """
        repeated = sorted({repr(item) for item in value if value.count(item) > 1})
        if repeated:
            raise ValueError(f"The values of an axis must be distinct, but {repeated} repeat")
        return value
