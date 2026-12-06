"""The configuration schema of the `prediction_grid_v1` analysis."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from planexs.analyses.PredictionAxisConfig import PredictionAxisConfig
from planexs.core.ComponentConfig import ComponentConfig
from planexs.encoding.ParameterEncoding import LevelValue
from planexs.surrogates.PredictionConfig import PredictionConfig


class PredictionGridConfig(ComponentConfig):
    """The configuration of the `prediction_grid_v1` analysis: the prediction of the
    surrogate on a grid or a slice of the search space (specification 5.10, FR7).

    It is the stored form of the analysis (what a configuration file says), and
    `PredictionGrid.fromConfig` builds the analysis from it (specification 5.12). The grid is
    the product of its `axes`: each axis is a parameter that varies over some values, and every
    other searched parameter is held at one value, taken from `fixed` or, for a parameter that
    is not in it, from the default of the parameter. One axis is a slice along a line, two are
    a slice through a plane, and naming every searched parameter gives the full grid. The
    surrogate is fitted by the study and given to the analysis on demand.

    Attributes:
        type: The registered name, always `"prediction_grid_v1"`.
        axes: The parameters that vary, in the order of the axes of the grid.
        n_axis_points: How many values an axis over a range takes when it does not say.
        fixed: The value of each searched parameter that does not vary.
        outcomes: The outcomes to report, or `None` for every outcome the surrogate models.
        prediction: Whether the prediction includes the observation noise, and whether it is
            read through the link of the surrogate.
        max_points: The most points the grid may hold.
    """

    type: Literal["prediction_grid_v1"] = Field(
        default="prediction_grid_v1",
        description=(
            "The registered name of this analysis, always 'prediction_grid_v1'. It selects "
            "the 'prediction_grid_v1' entry of the 'analysis' registry, so that a stored "
            "analysis says which one it is (specification 5.10). It is the only value the "
            "field accepts."
        ),
    )
    axes: list[PredictionAxisConfig] = Field(
        min_length=1,
        description=(
            "The parameters that vary, one entry each, in the order of the axes of the grid: "
            "the grid is the product of the axes, and its points are listed with the last "
            "axis varying fastest. At least one is needed, and none may name the same "
            "parameter as another or as an entry of 'fixed'. One axis gives a slice along a "
            "line, two a slice through a plane, and every searched parameter the full grid. "
            "There is no default: which parameters to look at is the question the analysis "
            "answers, and the search space alone does not say."
        ),
    )
    n_axis_points: int = Field(
        default=25,
        ge=2,
        strict=True,
        description=(
            "How many values an axis over a range takes when it gives neither 'n_points' nor "
            "'values', a count of points of at least 2, the two ends of the range included. "
            "The grid holds the product of the sizes of its axes, so the cost of the analysis "
            "grows with this number to the power of the number of range axes: 25 gives 25 "
            "points for a slice along a line and 625 for a plane, which is enough to draw a "
            "smooth curve or a map of a Gaussian process, and far below 'max_points'. It is "
            "not used for an axis over a choice, which takes its levels. The default is 25, "
            "a starting point and not a recommendation: a function with sharp features wants "
            "more, and a plot of a fitted model with few observations does not."
        ),
    )
    fixed: dict[str, LevelValue] = Field(
        default_factory=dict,
        description=(
            "The value at which each searched parameter that does not vary is held, a mapping "
            "from parameter name to a value on natural values, legal for the parameter. A "
            "searched parameter that is neither an axis nor here is held at its own default "
            "(the 'default' of the parameter, FR13), and it is an error if it has none, "
            "because the analysis does not choose a value for the caller: a midpoint, the "
            "best observed value or the posterior maximum are different questions with "
            "different answers. The exception is a conditional parameter, which exists only "
            "when a choice takes a given value: it needs a value only at the points of the "
            "grid where it exists. A parameter that has a single value, and a computed "
            "(derived) one, are not searched and cannot be named here. The result reports "
            "every value that was held and whether it came from here or from a default. The "
            "default is an empty mapping: every parameter that does not vary is held at "
            "its default."
        ),
    )
    outcomes: list[str] | None = Field(
        default=None,
        min_length=1,
        description=(
            "The names of the outcomes to report, each of which the surrogate must model, or "
            "None for every outcome that it models. The cost does not depend on how many are "
            "reported, because the surrogate predicts all of its outcomes at every point "
            "anyway: the setting only limits what the result holds. A name that the surrogate "
            "does not model is an error that lists the names it does. The default is None, "
            "so that every outcome is reported without the caller having to know their names."
        ),
    )
    prediction: PredictionConfig = Field(
        default_factory=PredictionConfig,
        description=(
            "What the prediction describes: whether the observation noise is included in the "
            "standard deviation, and whether the prediction is read through the link of the "
            "surrogate (the probability that a classifier reads from its latent function). "
            "These are the options of 'Surrogate.predict', documented on 'PredictionConfig', "
            "and they are passed to it as they are; the result states the space and the noise "
            "that the numbers describe. The default is the default of 'PredictionConfig', "
            "which describes the latent function of the surrogate with no observation noise, "
            "the question a caller asks of a model in almost every case (specification 5.6)."
        ),
    )
    max_points: int = Field(
        default=10000,
        ge=1,
        strict=True,
        description=(
            "The most points that the grid may hold, a count of points: the product of the "
            "number of values of its axes. A grid larger than this is an error that gives the "
            "size it would have, and nothing is evaluated. It guards against a product that "
            "grows without being noticed: five axes of 25 points would be nearly ten million "
            "points. An axis over a range that alone asks for more points than this is "
            "refused before it is swept, whatever the other axes are. The surrogate is asked "
            "about every point of the grid that satisfies the "
            "constraints in one batched call, so the cost grows linearly with it, and every "
            "point is also checked and encoded one by one on the way, which is the larger "
            "part of it. The default is 10000, which holds a map of 100 by 100 points and "
            "is evaluated in seconds; raise it deliberately for a larger grid."
        ),
    )

    @field_validator("axes")
    @classmethod
    def _requireDistinctAxes(
        cls, value: list[PredictionAxisConfig]
    ) -> list[PredictionAxisConfig]:
        """Refuses two axes over the same parameter.

        Args:
            value: The axes.

        Returns:
            The axes, unchanged.

        Raises:
            ValueError: naming the parameters that more than one axis names.
        """
        names = [axis.parameter for axis in value]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(
                f"The axes must be over distinct parameters, but {repeated} appear more than "
                "once: a parameter takes its values along one axis"
            )
        return value

    @field_validator("outcomes")
    @classmethod
    def _requireDistinctOutcomes(cls, value: list[str] | None) -> list[str] | None:
        """Refuses an empty outcome name and a name given twice.

        Args:
            value: The names, or `None`.

        Returns:
            The names, unchanged.

        Raises:
            ValueError: naming the offending entry.
        """
        if value is not None:
            for position, name in enumerate(value):
                if not name:
                    raise ValueError(f"The outcome name at position {position} is empty")
            repeated = sorted({name for name in value if value.count(name) > 1})
            if repeated:
                raise ValueError(f"The outcome names must be distinct, but {repeated} repeat")
        return value

    @model_validator(mode="after")
    def _requireNoParameterBothVaryingAndFixed(self) -> Self:
        """Refuses a parameter that is an axis and also has a fixed value.

        Returns:
            The configuration itself.

        Raises:
            ValueError: naming the parameters, if an axis is also a key of `fixed`.
        """
        both = sorted({axis.parameter for axis in self.axes} & self.fixed.keys())
        if both:
            raise ValueError(
                f"The parameters {both} are both an axis and in 'fixed': a parameter either "
                "varies or is held at one value"
            )
        return self
