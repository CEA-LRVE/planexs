"""The configuration schema of the encoding rule of the `nonlinear` constraint type."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class NonlinearConstraintEncodingConfig(ComponentConfig):
    """The configuration of the `nonlinear` constraint encoding. It has no setting of its own.

    The expression, its bound and the limits of the expression are the constraint's, and the
    tolerance with which a point counts as feasible is a setting of the sampling
    (`FeasibleSamplingConfig`).

    Attributes:
        type: The registered name, always `"nonlinear"`.
    """

    type: Literal["nonlinear"] = Field(
        default="nonlinear",
        description=(
            "The registered name of this encoding rule, always 'nonlinear': the type name of "
            "the constraints it encodes. It selects the 'nonlinear' entry of the "
            "'constraint_encoding' registry (specification 5.5). It is the only value the "
            "field accepts."
        ),
    )
