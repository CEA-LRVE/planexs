"""The configuration schema of the `loo_cross_validation_v1` analysis."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, field_validator

from planexs.core.ComponentConfig import ComponentConfig


class LooCrossValidationConfig(ComponentConfig):
    """The configuration of the `loo_cross_validation_v1` analysis: leave-one-out diagnostics
    of an exact surrogate (specification 5.10, FR8).

    It is the stored form of the analysis (what a configuration file says), and
    `LooCrossValidation.fromConfig` builds the analysis from it (specification 5.12). The
    analysis has two settings: the coverage levels it reports, and how closely the surrogate's
    training data must agree with the completed trials of the study. The surrogate is fitted by
    the study and given to the analysis on demand.

    Attributes:
        type: The registered name, always `"loo_cross_validation_v1"`.
        coverage_levels: The probabilities of the predictive intervals whose empirical
            coverage is reported.
        data_match_tolerance: How far a training value of the surrogate may be from the value
            that the trial observed, relative to the largest magnitude of the outcome.
    """

    type: Literal["loo_cross_validation_v1"] = Field(
        default="loo_cross_validation_v1",
        description=(
            "The registered name of this analysis, always 'loo_cross_validation_v1'. It "
            "selects the 'loo_cross_validation_v1' entry of the 'analysis' registry, so that "
            "a stored analysis says which one it is (specification 5.10). It is the only "
            "value the field accepts."
        ),
    )
    coverage_levels: list[Annotated[float, Field(gt=0.0, lt=1.0, allow_inf_nan=False)]] = (
        Field(
            default_factory=lambda: [0.5, 0.9, 0.95],
            min_length=1,
            description=(
                "The probabilities, each strictly between 0 and 1, of the central "
                "predictive intervals whose empirical coverage is reported. For a level p, "
                "the interval of a held-out point holds the probability p that its model "
                "gives to the observation, and the coverage is the share of the points "
                "whose observation falls inside their own interval. A model whose "
                "uncertainty is calibrated has a coverage near p; one well below p is too "
                "sure of itself, one well above it is too cautious. With n points the "
                "coverage can only be a multiple of 1/n and is a noisy estimate, so a "
                "level close to 1 says little on few points. The default is 0.5, 0.9 and "
                "0.95: the middle of the distribution, and the two interval widths that are "
                "usually quoted. They are a starting point and not a recommendation for "
                "every problem."
            ),
        )
    )
    data_match_tolerance: float = Field(
        default=1e-5,
        ge=0.0,
        allow_inf_nan=False,
        description=(
            "How far a training value of the surrogate, brought back to the units of its "
            "outcome, may be from the value that the completed trial observed, as a "
            "fraction of the largest magnitude that the outcome takes over the trials (no "
            "unit). The analysis names each held-out point after a trial, so it first "
            "checks that the surrogate was fitted to these trials, in this order, and "
            "refuses it with an error if one value is further off than this. Only rounding "
            "should separate the two: the conversion to the precision of the model and the "
            "round trip through its outcome transform. The default is 1e-5, about a hundred "
            "times the relative rounding of single precision and far larger than that of "
            "double, and small enough to tell one measurement from another in most data. "
            "Raise it if an outcome transform of your own loses more precision; 0 accepts "
            "exact values only."
        ),
    )

    @field_validator("coverage_levels")
    @classmethod
    def _requireDistinctLevels(cls, value: list[float]) -> list[float]:
        """Refuses a level given twice.

        Args:
            value: The levels.

        Returns:
            The levels, unchanged.

        Raises:
            ValueError: naming the repeated levels.
        """
        repeated = sorted({level for level in value if value.count(level) > 1})
        if repeated:
            raise ValueError(f"The coverage levels must be distinct, but {repeated} repeat")
        return value
