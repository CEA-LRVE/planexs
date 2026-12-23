"""The configuration schema of the encoding rule of the `choice` parameter type."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class ChoiceEncodingConfig(ComponentConfig):
    """The configuration of the `choice` encoding rule. It has no setting of its own.

    What a choice looks like (values, order) is the parameter's, and what an unset order
    means is a setting of the encoder (`EncoderConfig.unset_choice_ordering`).

    Attributes:
        type: The registered name, always `"choice"`.
    """

    type: Literal["choice"] = Field(
        default="choice",
        description=(
            "The registered name of this encoding rule, always 'choice': the type name of "
            "the parameters it encodes. It selects the 'choice' entry of the "
            "'parameter_encoding' registry (specification 5.5). It is the only value the "
            "field accepts."
        ),
    )
