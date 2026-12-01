"""The configuration schema of the `bald_v1` acquisition."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class BaldConfig(ComponentConfig):
    """The configuration of the `bald_v1` acquisition: Bayesian active learning by disagreement
    (specification 5.8, FR21).

    One setting is its policy value: how many Monte Carlo samples the entropy of the mixture is
    estimated from. Everything else is read from the goal and the context: the outcome to learn
    from the explore goal, the pending points from the context.

    Attributes:
        type: The registered name, always `"bald_v1"`.
        n_samples: The number of Monte Carlo samples of the entropy estimate.
    """

    type: Literal["bald_v1"] = Field(
        default="bald_v1",
        description=(
            "The registered name of this acquisition, always 'bald_v1'. It selects the "
            "'bald_v1' entry of the 'acquisition' registry, so that a stored acquisition says "
            "which one it is (specification 5.8). It is the only value the field accepts."
        ),
    )
    n_samples: int = Field(
        default=512,
        ge=1,
        description=(
            "The number of Monte Carlo samples that the entropy of the Gaussian mixture "
            "posterior is estimated from, in samples. More samples make the estimate less "
            "noisy and cost more in proportion. The samples are a scrambled Sobol sequence "
            "seeded from the generator of the build, so a build is reproducible. It must be "
            "at least 1. The default is 512, the number that the engine's Monte Carlo "
            "acquisitions use when they are given no sampler."
        ),
    )
