"""The configuration schema of the `lab_rational_quadratic_v1` kernel."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class RationalQuadraticKernelConfig(ComponentConfig):
    """The settings of the `lab_rational_quadratic_v1` kernel.

    Attributes:
        type: The registered name, always `"lab_rational_quadratic_v1"`.
        alpha: The starting value of the scale-mixture parameter of the kernel.
        ard: Whether each encoded column has a lengthscale of its own.
    """

    type: Literal["lab_rational_quadratic_v1"] = Field(
        default="lab_rational_quadratic_v1",
        description=(
            "The registered name of this kernel, always 'lab_rational_quadratic_v1'. It "
            "selects the entry of the 'kernel' registry that this plugin adds."
        ),
    )
    alpha: float = Field(
        default=1.0,
        ge=0.1,
        le=100.0,
        allow_inf_nan=False,
        description=(
            "The starting value of the scale-mixture parameter of the rational quadratic "
            "kernel, a positive number without unit. The kernel is a mixture of squared "
            "exponential kernels whose lengthscales differ, and alpha says how much they "
            "differ: a small alpha allows variation at several scales at once, and as alpha "
            "grows the kernel tends to the squared exponential one. The fit moves it from "
            "this value, so it is a starting point and not a constraint, except that the fit "
            "keeps the parameter between 0.1 and 100, which must contain it. The default is "
            "1, in the middle of the range in which the kernel differs from its limit."
        ),
    )
    ard: bool = Field(
        default=True,
        description=(
            "Whether the kernel has one lengthscale for each encoded column (true) or one "
            "shared by all of them (false). The default is true, because an experiment with "
            "several parameters rarely depends on all of them alike."
        ),
    )
