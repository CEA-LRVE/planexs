"""The configuration schema of the encoding rule of the `linear` constraint type."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class LinearConstraintEncodingConfig(ComponentConfig):
    """The configuration of the `linear` constraint encoding. It has no setting of its own.

    The coefficients and the bound are the constraint's, and the tolerance with which a point
    counts as feasible is a setting of the sampling (`FeasibleSamplingConfig`).

    Attributes:
        type: The registered name, always `"linear"`.
    """

    type: Literal["linear"] = Field(
        default="linear",
        description=(
            "The registered name of this encoding rule, always 'linear': the type name of the "
            "constraints it encodes. It selects the 'linear' entry of the "
            "'constraint_encoding' registry (specification 5.5). It is the only value the "
            "field accepts."
        ),
    )
