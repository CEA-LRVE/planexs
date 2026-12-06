"""A parameter that was held at one value while a prediction grid was evaluated."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from planexs.encoding.ParameterEncoding import LevelValue


class FixedParameter(BaseModel):
    """A searched parameter that did not vary over the grid, the value it was held at, and
    where that value came from (specification 5.10, 3.11; FR7).

    It is a part of `PredictionGridResult`, so it is frozen like the result it is in. The
    result lists one for every searched parameter that is not an axis and that was given a
    value, so a reader sees exactly which slice of the search space the grid is a slice of,
    and can tell a value that the caller chose from one that the parameter's default supplied.
    A conditional parameter that no point of the grid needed is not listed unless it was given
    a value.

    A record is compared by value and written as JSON by `toDict` of the result that holds it.

    Attributes:
        parameter: The name of the parameter.
        value: The value it was held at, on natural values.
        source: `"configured"` if the value came from the `fixed` field of the configuration,
            `"default"` if it is the default of the parameter.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    parameter: str = Field(min_length=1, strict=True)
    value: LevelValue
    source: Literal["configured", "default"]
