"""The configuration of one axis of the grid that `prediction_grid_v1` evaluates."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from planexs.encoding.ParameterEncoding import LevelValue


class PredictionAxisConfig(BaseModel):
    """One parameter that varies over the grid of `prediction_grid_v1`, and at which values
    (specification 5.10, FR7).

    An axis names a parameter of the search space and says which values it takes. There are
    three ways to say it, and an axis uses at most one of the first two:

    - `values`: the values themselves, on natural values. They are used as given and in this
      order, and each must be legal for the parameter. This works for every kind of
      parameter, and it is the way to pick some levels of a choice or to put the points of a
      range where the caller wants them (for example more of them near an optimum).
    - `n_points`: for a range, how many values to spread over its whole domain, from its
      lower bound to its upper bound, on the scale of the parameter (evenly spaced on a log
      scale for a log-scaled range). They are rounded onto the grid of the range, as every
      point of the search space is, and values that are the same after rounding are kept
      once.
    - Neither: a range takes `n_axis_points` of the analysis, and a choice takes all its
      levels, in the order the parameter lists them.

    This class has no `type` field, is not registered in any kind and is not a
    `ComponentConfig`, like `FeasibleSamplingConfig`: it is a part of the configuration of
    the analysis, which holds a list of them. It is frozen: build a new one to change a
    setting. Whether the parameter exists, is searched, and is of a kind for which `n_points`
    means something depends on the problem, which this class does not know: the analysis
    checks it, and names the field.

    Attributes:
        parameter: The name of the parameter that varies.
        n_points: The number of values spread over a range, or `None`.
        values: The values to take, or `None`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    parameter: str = Field(
        min_length=1,
        strict=True,
        description=(
            "The name of the parameter that varies along this axis, one of the searched "
            "parameters of the search space: not a computed (derived) parameter, and not one "
            "that has a single value, because neither has anything to vary. It must be "
            "named by one axis only. A parameter that exists only when a choice takes a "
            "given value (a conditional parameter) can be an axis: at the points of the "
            "grid where it does not exist the value is ignored, and the prediction there is "
            "that of the point without it."
        ),
    )
    n_points: int | None = Field(
        default=None,
        ge=2,
        strict=True,
        description=(
            "For an axis over a range, how many values to spread over its whole domain, a "
            "count of points of at least 2, the two ends of the range included. They are "
            "evenly spaced on the scale of the parameter, so evenly spaced in the logarithm "
            "for a log-scaled range, and rounded onto the values the range can take (its "
            "grid, if it has a step or is an integer range). Values that are the same after "
            "rounding are kept once, so an integer range of three values asked for ten points "
            "gives three, and the axis says which it got. It cannot be given together with "
            "'values', and it is an error for a choice, which has levels and not a domain "
            "to spread points over: use 'values' to pick some of them. The default is None: "
            "the axis takes 'n_axis_points' of the analysis, so that the resolution of every "
            "axis can be set in one place and changed for one."
        ),
    )
    values: list[LevelValue] | None = Field(
        default=None,
        min_length=1,
        description=(
            "The values the parameter takes along this axis, in this order, each legal for "
            "the parameter on natural values (a number inside the bounds and on the grid of a "
            "range, one of the values of a choice). Given values are used exactly as given "
            "and are not rounded or reordered, and none may repeat. They work for every kind "
            "of parameter, and are how to evaluate the surrogate at points that a spread of "
            "'n_points' would not give, or at some levels of a choice only. It cannot be "
            "given together with 'n_points'. The default is None: the values come from "
            "'n_points', or from the default of the analysis, or are all the levels of a "
            "choice."
        ),
    )

    @field_validator("values")
    @classmethod
    def _requireDistinctValues(cls, value: list[LevelValue] | None) -> list[LevelValue] | None:
        """Refuses a value that is given twice, because the axis would repeat a column.

        Args:
            value: The values, or `None`.

        Returns:
            The values, unchanged.

        Raises:
            ValueError: naming the repeated values.
        """
        if value is not None:
            repeated = sorted({repr(item) for item in value if value.count(item) > 1})
            if repeated:
                raise ValueError(
                    f"The values of an axis must be distinct, but {repeated} repeat: the axis "
                    "would hold the same point twice"
                )
        return value

    @model_validator(mode="after")
    def _requireOneWayToSayTheValues(self) -> Self:
        """Refuses an axis that gives both a count of points and the values.

        Returns:
            The axis itself.

        Raises:
            ValueError: naming both fields, if both are given.
        """
        if self.n_points is not None and self.values is not None:
            raise ValueError(
                f"The axis of {self.parameter!r} gives both n_points and values: the values "
                "are either spread over the range or given, not both"
            )
        return self
