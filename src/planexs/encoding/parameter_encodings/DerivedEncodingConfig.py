"""The configuration schema of the encoding rule of the `derived` parameter type."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class DerivedEncodingConfig(ComponentConfig):
    """The configuration of the `derived` encoding rule. It has no setting of its own.

    What a derived parameter computes (its expression and the type of the result) is the
    parameter's.

    Attributes:
        type: The registered name, always `"derived"`.
    """

    type: Literal["derived"] = Field(
        default="derived",
        description=(
            "The registered name of this encoding rule, always 'derived': the type name of "
            "the parameters it encodes. It selects the 'derived' entry of the "
            "'parameter_encoding' registry (specification 5.5). It is the only value the "
            "field accepts."
        ),
    )
