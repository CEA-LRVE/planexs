"""The configuration schema of the `hyperparameter_informed_predictive_exploration_v1`
acquisition.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class HyperparameterInformedPredictiveExplorationConfig(ComponentConfig):
    """The configuration of the `hyperparameter_informed_predictive_exploration_v1`
    acquisition: hyperparameter-informed predictive exploration (specification 5.8, FR21).

    Three settings are its policy values: the size of the test set, the number of Monte Carlo
    samples, and the number of points that tune the weight between its two terms. Everything
    else is read from the goal and the context.

    Attributes:
        type: The registered name, always
            `"hyperparameter_informed_predictive_exploration_v1"`.
        n_points: The number of points of the test set.
        n_samples: The number of Monte Carlo samples of the entropy estimates.
        beta_tuning_samples: The number of points that the weight of the hyperparameter term is
            tuned over.
    """

    type: Literal["hyperparameter_informed_predictive_exploration_v1"] = Field(
        default="hyperparameter_informed_predictive_exploration_v1",
        description=(
            "The registered name of this acquisition, always "
            "'hyperparameter_informed_predictive_exploration_v1'. It selects the "
            "'hyperparameter_informed_predictive_exploration_v1' entry of the 'acquisition' "
            "registry, so that a stored acquisition says which one it is (specification 5.8). "
            "It is the only value the field accepts."
        ),
    )
    n_points: int = Field(
        default=512,
        ge=1,
        description=(
            "The number of points of the search space that stand for the whole space, in "
            "points: the test set over which the predictive information gain is measured. A "
            "Monte Carlo estimate of an integral over the space, so more points make it more "
            "accurate and cost more in proportion, and a space with more parameters needs "
            "more points to cover it. The points are drawn from the encoder of the problem: a "
            "scrambled Sobol sequence over the search space, seeded from the generator of the "
            "build, and rounded onto the values that the parameters can take, so that they "
            "are space-filling and are the same for every candidate of one build. They are "
            "not restricted to the points that satisfy the constraints of the search space. "
            "It must be at least 1. The default is 512, the size that "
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
            "the sampler of the conditional hyperparameter information gain that tunes this "
            "acquisition."
        ),
    )
    beta_tuning_samples: int = Field(
        default=32,
        ge=1,
        description=(
            "The number of points of the search space over which the weight between the "
            "hyperparameter term and the predictive term is tuned, in points: the weight is "
            "the largest value that the conditional hyperparameter information gain takes "
            "over these points, so that the two terms are on the same scale. They are a Sobol "
            "sequence over the unit cube drawn by the engine, and the weight is not "
            "optimized. More points make the weight closer to the true maximum and cost more "
            "in proportion. It must be at least 1. The default is 32, the engine's default."
        ),
    )
