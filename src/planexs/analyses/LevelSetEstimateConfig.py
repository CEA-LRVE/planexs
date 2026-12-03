"""The configuration schema of the `level_set_estimate_v1` analysis."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator

from planexs.core.ComponentConfig import ComponentConfig
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig
from planexs.encoding.ParameterEncoding import LevelValue


class LevelSetEstimateConfig(ComponentConfig):
    """The configuration of the `level_set_estimate_v1` analysis: the estimate of the level
    set of an outcome, from a set of candidate points (specification 5.10, FR20).

    It is the stored form of the analysis (what a configuration file says), and
    `LevelSetEstimate.fromConfig` builds the analysis from it (specification 5.12). Which
    outcome and which level come from the goal. What the analysis chooses itself are its four
    settings: the width of the posterior band that decides whether a point is certainly above
    or below the level, the candidate points that it classifies (a sample of the search space,
    or a grid that the caller gives), how many of them it reports as the boundary, and the
    sampler that draws the sample. The surrogate is fitted by the study and given to the
    analysis on demand.

    Attributes:
        type: The registered name, always `"level_set_estimate_v1"`.
        band_width: The half-width of the posterior band, in posterior standard deviations.
        n_candidates: The size of the sample, when no grid is given.
        sampling: The settings of the feasible sampler that draws the sample.
        grid: The candidate points to classify instead of a sample, or `None` for a sample.
        n_boundary_points: How many of the candidates closest to the level are reported as
            the boundary.
    """

    type: Literal["level_set_estimate_v1"] = Field(
        default="level_set_estimate_v1",
        description=(
            "The registered name of this analysis, always 'level_set_estimate_v1'. It "
            "selects the 'level_set_estimate_v1' entry of the 'analysis' registry, so that a "
            "stored analysis says which one it is (specification 5.10). It is the only value "
            "the field accepts."
        ),
    )
    band_width: float = Field(
        default=1.96,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "The half-width of the posterior band around the predicted value of each "
            "candidate, in posterior standard deviations of the latent function (a "
            "multiplier, with no unit). The band of a candidate runs from its mean minus "
            "this many standard deviations to its mean plus this many. A candidate is "
            "labelled 'above' when its whole band lies above the level, 'below' when its "
            "whole band lies below it, and 'uncertain' when the band holds the level, so a "
            "wider band calls more candidates uncertain and a narrower one commits earlier "
            "and is wrong more often. 0 gives no band: a candidate is above or below by its "
            "mean alone, and is uncertain only when its mean is exactly the level. The "
            "default is 1.96, the half-width of a central 95% interval of a normal "
            "distribution, and the same multiplier that the straddle acquisition uses, so "
            "that the band that the search is drawn to is the band that the estimate "
            "reports. It is a starting point and not a recommendation for every problem."
        ),
    )
    n_candidates: int = Field(
        default=1024,
        ge=1,
        strict=True,
        description=(
            "The number of feasible points of the search space that are drawn and "
            "classified, a count of points. It is read only when 'grid' is not given. The "
            "surrogate predicts every candidate in one batched call, so the cost grows "
            "linearly with it, and under linear constraints drawing them is the larger part "
            "of the cost, because each point is the end of a chain of steps inside the "
            "feasible region (see 'sampling'). Points that are the same after rounding onto "
            "valid values are classified once, so a space with few points has fewer "
            "candidates than this. A larger sample resolves the boundary more finely, and a "
            "high-dimensional search space needs far more points than a low-dimensional one "
            "for the same resolution. The default is 1024, a power of two, so that the "
            "scrambled Sobol points that the sampler draws without constraints are balanced, "
            "and the size that 'best_posterior_mean_v1' draws for its own sample: about one "
            "point in thirty-two along each axis of a plane, which outlines a boundary "
            "that is not thin. It is a starting point."
        ),
    )
    sampling: FeasibleSamplingConfig = Field(
        default_factory=FeasibleSamplingConfig,
        description=(
            "The settings of the sampler that draws the candidates inside the constraints "
            "of the search space: its rounds, its oversampling, the hit-and-run chain for "
            "linear constraints and the feasibility tolerance. It is read only when 'grid' "
            "is not given. The default is the sampler's own defaults, documented on "
            "'FeasibleSamplingConfig', so that this analysis samples the way the designs do."
        ),
    )
    grid: list[dict[str, LevelValue]] | None = Field(
        default=None,
        min_length=1,
        description=(
            "The candidate points to classify, instead of a sample: a list of "
            "parameterizations, each a mapping from parameter name to value on natural "
            "values, legal for the problem (every constraint included). When given, "
            "'n_candidates' and 'sampling' are not read, and the points are classified as "
            "they are, in this order, with no repeat removed: it is the caller's grid. Use "
            "it to look at the boundary on a line or a plane through the search space that "
            "the sample would cover thinly, or on a grid that is to be compared with another "
            "study's. A point that is not legal for the problem is an error that names its "
            "position in the list. The default is None: a sample of 'n_candidates' feasible "
            "points, so that no grid has to be written for the search space of a problem."
        ),
    )
    n_boundary_points: int = Field(
        default=32,
        ge=1,
        strict=True,
        description=(
            "How many candidates are reported as the boundary estimate, a count of points: "
            "the ones whose predicted value is closest to the level, nearest first. Fewer are "
            "reported if there are fewer candidates. The boundary is where the function "
            "crosses the level, so these are the candidates that the model puts nearest to "
            "it, whether or not the model is sure about them: each carries its label, and a "
            "level that the function never reaches over the candidates gives the nearest "
            "points, none of them uncertain. The default is 32, about three percent of the "
            "default 1024 candidates: enough points to outline a curve in a plane, few "
            "enough to read. It is a starting point, and a finer boundary wants more."
        ),
    )

    @field_validator("grid")
    @classmethod
    def _requireNonEmptyParameterizations(
        cls, value: list[dict[str, LevelValue]] | None
    ) -> list[dict[str, LevelValue]] | None:
        """Refuses a grid that holds an empty parameterization.

        Args:
            value: The grid, or `None`.

        Returns:
            The grid, unchanged.

        Raises:
            ValueError: naming the position, if a parameterization has no parameter.
        """
        if value is not None:
            for position, parameters in enumerate(value):
                if not parameters:
                    raise ValueError(
                        f"The grid point at position {position} has no parameter: a point "
                        "of the grid gives a value for each parameter of the search space"
                    )
        return value
