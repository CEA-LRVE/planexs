"""The configuration schema of the `botorch_relaxed_v1` optimizer."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.optimizers.RelaxedSearchConfig import RelaxedSearchConfig


class BotorchRelaxedConfig(RelaxedSearchConfig):
    """The configuration of the `botorch_relaxed_v1` optimizer: the engine's gradient-based
    search on the relaxed encoding.

    It is the stored form of the optimizer (what a configuration file says), and
    `BotorchRelaxedOptimizer.fromConfig` builds the optimizer from it (specification 5.8,
    5.12). The settings are those of `RelaxedSearchConfig`, which has their descriptions and
    the reasons for their defaults; this class pins the name.

    Attributes:
        type: The registered name, always `"botorch_relaxed_v1"`.
    """

    type: Literal["botorch_relaxed_v1"] = Field(
        default="botorch_relaxed_v1",
        description=(
            "The registered name of this optimizer, always 'botorch_relaxed_v1'. It selects "
            "the 'botorch_relaxed_v1' entry of the 'acquisition_optimizer' registry, so that "
            "a stored optimizer says which one it is (specification 5.8). It is the only "
            "value the field accepts."
        ),
    )
