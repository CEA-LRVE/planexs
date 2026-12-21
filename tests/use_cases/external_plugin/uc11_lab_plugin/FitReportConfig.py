"""The configuration schema of the `lab_fit_report_v1` analysis."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class FitReportConfig(ComponentConfig):
    """The settings of the `lab_fit_report_v1` analysis.

    Attributes:
        type: The registered name, always `"lab_fit_report_v1"`.
        lengthscales: Whether the fitted lengthscales are in the result.
    """

    type: Literal["lab_fit_report_v1"] = Field(
        default="lab_fit_report_v1",
        description=(
            "The registered name of this analysis, always 'lab_fit_report_v1'. It selects "
            "the entry of the 'analysis' registry that this plugin adds."
        ),
    )
    lengthscales: bool = Field(
        default=True,
        description=(
            "Whether the result lists the lengthscales that the fit gave each kernel: one "
            "positive number for each encoded column, in the units of the unit cube of the "
            "encoding, so a short one marks a parameter that the outcome depends on "
            "strongly. The default is true, because they are what the report is read for; "
            "false leaves the list empty."
        ),
    )
