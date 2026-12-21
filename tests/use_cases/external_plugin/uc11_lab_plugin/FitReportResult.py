"""The result of the `lab_fit_report_v1` analysis."""

from __future__ import annotations

from pydantic import Field

from planexs.analyses.AnalysisResult import AnalysisResult


class FitReportResult(AnalysisResult):
    """How the study has gone and what the model of it looks like.

    Attributes:
        best_so_far: The best observed value of the objective after each completed trial, in
            the order the trials were made.
        kernels: The class of the kernel of the model of each outcome, as the fitted model
            holds it.
        lengthscales: For each kernel, its fitted lengthscales; empty when the configuration
            asked for none.
    """

    best_so_far: tuple[float, ...] = Field(
        description=(
            "The best value of the goal's outcome observed up to and including each completed "
            "trial, in the order the trials were made, so the last one is the best of the "
            "study. Never worse than the one before it."
        )
    )
    kernels: tuple[str, ...] = Field(
        description=(
            "The class name of the covariance function that the fitted model holds for each "
            "of its outcomes, as the native model reports it."
        )
    )
    lengthscales: tuple[tuple[float, ...], ...] = Field(
        description=(
            "For each kernel, the lengthscales that the fit gave it, one for each encoded "
            "column; empty when the analysis was configured not to report them."
        )
    )
