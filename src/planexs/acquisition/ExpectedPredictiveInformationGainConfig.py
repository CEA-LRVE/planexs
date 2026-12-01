"""The configuration schema of the `expected_predictive_information_gain_v1` acquisition."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class ExpectedPredictiveInformationGainConfig(ComponentConfig):
    """The configuration of the `expected_predictive_information_gain_v1` acquisition: the
    expected predictive information gain (specification 5.8, FR21).

    One setting is its policy value: how many points of the search space the information gain
    is measured over. Everything else is read from the goal and the context.

    Attributes:
        type: The registered name, always `"expected_predictive_information_gain_v1"`.
        n_points: The number of points of the test set.
    """

    type: Literal["expected_predictive_information_gain_v1"] = Field(
        default="expected_predictive_information_gain_v1",
        description=(
            "The registered name of this acquisition, always "
            "'expected_predictive_information_gain_v1'. It selects the "
            "'expected_predictive_information_gain_v1' entry of the 'acquisition' registry, "
            "so that a stored acquisition says which one it is (specification 5.8). It is the "
            "only value the field accepts."
        ),
    )
    n_points: int = Field(
        default=512,
        ge=1,
        description=(
            "The number of points of the search space that stand for the whole space, in "
            "points: the test set over which the entropy of the predictions of the model is "
            "compared before and after the candidate. A Monte Carlo estimate of an integral "
            "over the space, so more points make it more accurate and cost more in "
            "proportion, and a space with more parameters needs more points to cover it. The "
            "points are drawn from the encoder of the problem: a scrambled Sobol sequence "
            "over the search space, seeded from the generator of the build, and rounded onto "
            "the values that the parameters can take, so that they are space-filling and are "
            "the same for every candidate of one build. They are not restricted to the points "
            "that satisfy the constraints of the search space. It must be at least 1. The "
            "default is 512, the size that 'neg_integrated_variance_v1' uses for the same job "
            "(to stand for the whole space), a power of two so that a Sobol sequence stays "
            "balanced; BoTorch leaves the number to the caller."
        ),
    )
