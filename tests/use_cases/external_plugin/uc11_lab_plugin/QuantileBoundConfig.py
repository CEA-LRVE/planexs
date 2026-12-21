"""The configuration schema of the `lab_quantile_bound_v1` acquisition."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class QuantileBoundConfig(ComponentConfig):
    """The settings of the `lab_quantile_bound_v1` acquisition.

    Attributes:
        type: The registered name, always `"lab_quantile_bound_v1"`.
        level: The level of the quantile of the posterior that is the score.
    """

    type: Literal["lab_quantile_bound_v1"] = Field(
        default="lab_quantile_bound_v1",
        description=(
            "The registered name of this acquisition, always 'lab_quantile_bound_v1'. It "
            "selects the entry of the 'acquisition' registry that this plugin adds."
        ),
    )
    level: float = Field(
        default=0.9,
        ge=0.5,
        lt=1.0,
        allow_inf_nan=False,
        description=(
            "The level of the quantile of the objective, as the surrogate predicts it, that "
            "scores a point: a probability from 0.5 up to, and not including, 1. The score "
            "is the value that the objective stays below with this probability, with a "
            "higher value always the better one, so a point scores high when the surrogate "
            "expects a good value or is unsure about it. At 0.5 it is the predicted mean and "
            "the search only exploits; the nearer to 1, the more an unexplored point is "
            "worth. The default is 0.9, an optimistic bound that a point only reaches when "
            "the model leaves room for it, which is milder than the 0.975 of a conventional "
            "95 % interval."
        ),
    )
