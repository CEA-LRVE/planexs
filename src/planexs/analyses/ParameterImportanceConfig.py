"""The configuration schema of the `parameter_importance_v1` analysis."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator

from planexs.core.ComponentConfig import ComponentConfig


class ParameterImportanceConfig(ComponentConfig):
    """The configuration of the `parameter_importance_v1` analysis: variance-based global
    sensitivity of the surrogate to each parameter (specification 5.10, FR6).

    It is the stored form of the analysis (what a configuration file says), and
    `ParameterImportance.fromConfig` builds the analysis from it (specification 5.12). The
    analysis has two settings: how large the Saltelli sample is, and which outcomes to
    analyse. The surrogate is fitted by the study and given to the analysis on demand.

    Attributes:
        type: The registered name, always `"parameter_importance_v1"`.
        n_samples: The base sample size `N` of the Saltelli scheme.
        outcomes: The outcomes to analyse, or `None` for every outcome the surrogate models.
    """

    type: Literal["parameter_importance_v1"] = Field(
        default="parameter_importance_v1",
        description=(
            "The registered name of this analysis, always 'parameter_importance_v1'. It "
            "selects the 'parameter_importance_v1' entry of the 'analysis' registry, so "
            "that a stored analysis says which one it is (specification 5.10). It is the "
            "only value the field accepts."
        ),
    )
    n_samples: int = Field(
        default=1024,
        ge=2,
        strict=True,
        description=(
            "The base sample size N of the Saltelli scheme, a count of points. The "
            "analysis draws two samples of N points of the search space and, for each "
            "searched parameter, a third made of the first with that parameter taken from the "
            "second, and evaluates the posterior mean of the surrogate at all of them: "
            "N * (d + 2) evaluations for d searched parameters, so the cost grows linearly "
            "with N and with d. The indices are estimates, and their error falls as N grows "
            "(for a scrambled Sobol sequence faster than the square root of N, but with no "
            "guarantee at a given N), so a model with strong interactions or many parameters "
            "wants a larger N, and a result from a small N is a rough ranking and not a "
            "number to quote. It must be at least 2, the least that a variance can be "
            "estimated from. The default is 1024, a power of two, which keeps the Sobol "
            "points balanced, and large enough that the indices of a three-parameter function "
            "with interactions are typically right to a few hundredths. It is a starting "
            "point and not a recommendation for every problem."
        ),
    )
    outcomes: list[str] | None = Field(
        default=None,
        min_length=1,
        description=(
            "The names of the outcomes to analyse, each of which the surrogate must model, or "
            "None for every outcome that it models. The cost does not depend on how many "
            "are analysed, because the surrogate predicts all of its outcomes at every point "
            "anyway: the setting only limits what the result reports. A name that the "
            "surrogate does not model is an error that lists the names it does. The default "
            "is None, so that the importance of every outcome is reported without the caller "
            "having to know their names."
        ),
    )

    @field_validator("outcomes")
    @classmethod
    def _requireDistinctNames(cls, value: list[str] | None) -> list[str] | None:
        """Refuses an empty name and a name given twice.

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
