"""The configuration schema of the `botorch_mixed_v1` optimizer."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.optimizers.RelaxedSearchConfig import RelaxedSearchConfig


class BotorchMixedConfig(RelaxedSearchConfig):
    """The configuration of the `botorch_mixed_v1` optimizer: the gradient-based search of
    `botorch_relaxed_v1`, made for each assignment of the unordered choices.

    It is the stored form of the optimizer (what a configuration file says), and
    `BotorchMixedOptimizer.fromConfig` builds the optimizer from it (specification 5.8, 5.12).
    The settings of the search and of its fallback are those of `RelaxedSearchConfig`, which
    has their descriptions and the reasons for their defaults; they apply to each assignment.
    This class pins the name and adds the cap on the assignments.

    Attributes:
        type: The registered name, always `"botorch_mixed_v1"`.
        max_categorical_combinations: The cap on the assignments searched, in assignments.
    """

    type: Literal["botorch_mixed_v1"] = Field(
        default="botorch_mixed_v1",
        description=(
            "The registered name of this optimizer, always 'botorch_mixed_v1'. It selects "
            "the 'botorch_mixed_v1' entry of the 'acquisition_optimizer' registry, so that "
            "a stored optimizer says which one it is (specification 5.8). It is the only "
            "value the field accepts."
        ),
    )
    max_categorical_combinations: int = Field(
        default=32,
        ge=1,
        description=(
            "The largest number of assignments of the unordered choices that the search "
            "is made for, in assignments per point searched for. A search space with "
            "unordered choices has one assignment for each combination of their levels (three "
            "choices of four levels make 64), and the search is made once for each, with "
            "'num_restarts' restarts and 'raw_samples' candidates, so the time grows with "
            "the number. When the combinations are at most this many, every one is searched. "
            "When there are more, a random subset of this size is searched, drawn anew for "
            "each point of a batch from the generator of the study, so that the subset is "
            "reproducible from the study's seed and a point that the subset misses can be "
            "found by the next. A space without unordered choices has one search, and this "
            "setting does not matter. The default is 32, the value of the legacy alpha "
            "layer, kept so that a study that sets nothing searches as it did."
        ),
    )
