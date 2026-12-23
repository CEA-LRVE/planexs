"""The configuration schema of the encoding rule of the `range` parameter type."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class RangeEncodingConfig(ComponentConfig):
    """The configuration of the `range` encoding rule. It has no setting of its own.

    What a range looks like (bounds, grid, scale) is the parameter's, and the one tolerance of
    the grid arithmetic is a setting of the encoder (`EncoderConfig.grid_tolerance`).

    Attributes:
        type: The registered name, always `"range"`.
    """

    type: Literal["range"] = Field(
        default="range",
        description=(
            "The registered name of this encoding rule, always 'range': the type name of the "
            "parameters it encodes. It selects the 'range' entry of the 'parameter_encoding' "
            "registry (specification 5.5). It is the only value the field accepts."
        ),
    )
