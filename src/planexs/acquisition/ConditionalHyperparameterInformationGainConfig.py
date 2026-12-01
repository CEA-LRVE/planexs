"""The configuration schema of the `conditional_hyperparameter_information_gain_v1`
acquisition.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class ConditionalHyperparameterInformationGainConfig(ComponentConfig):
    """The configuration of the `conditional_hyperparameter_information_gain_v1` acquisition:
    what a candidate teaches about the hyperparameters of the model, seen at the points of a
    test set (specification 5.8, FR21).

    Two settings are its policy values: the size of the test set and the number of Monte Carlo
    samples. Everything else is read from the goal and the context.

    Attributes:
        type: The registered name, always `"conditional_hyperparameter_information_gain_v1"`.
        n_points: The number of points of the test set.
        n_samples: The number of Monte Carlo samples of the entropy estimate.
    """

    type: Literal["conditional_hyperparameter_information_gain_v1"] = Field(
        default="conditional_hyperparameter_information_gain_v1",
        description=(
            "The registered name of this acquisition, always "
            "'conditional_hyperparameter_information_gain_v1'. It selects the "
            "'conditional_hyperparameter_information_gain_v1' entry of the 'acquisition' "
            "registry, so that a stored acquisition says which one it is (specification 5.8). "
            "It is the only value the field accepts."
        ),
    )
    n_points: int = Field(
        default=512,
        ge=1,
        description=(
            "The number of points of the search space that stand for the whole space, in "
            "points: the test set over which the information about the hyperparameters is "
            "measured. A Monte Carlo estimate of an integral over the space, so more points "
            "make it more accurate and cost more in proportion, and a space with more "
            "parameters needs more points to cover it. The points are drawn from the encoder "
            "of the problem: a scrambled Sobol sequence over the search space, seeded from "
            "the generator of the build, and rounded onto the values that the parameters can "
            "take, so that they are space-filling and are the same for every candidate of one "
            "build. They are not restricted to the points that satisfy the constraints of the "
            "search space. It must be at least 1. The default is 512, the size that "
            "'neg_integrated_variance_v1' uses for the same job (to stand for the whole "
            "space), a power of two so that a Sobol sequence stays balanced; BoTorch leaves "
            "the number to the caller."
        ),
    )
    n_samples: int = Field(
        default=128,
        ge=1,
        description=(
            "The number of Monte Carlo samples that the entropy of the Gaussian mixture "
            "posterior is estimated from, in samples. More samples make the estimate less "
            "noisy and cost more in proportion. The samples are a scrambled Sobol sequence "
            "seeded from the generator of the build, so a build is reproducible. It must be "
            "at least 1. The default is 128, the number that the engine's constructor gives "
            "the sampler of this acquisition."
        ),
    )
