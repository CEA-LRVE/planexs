"""The configuration schema of the `statistical_distance_active_learning_v1` acquisition."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class StatisticalDistanceActiveLearningConfig(ComponentConfig):
    """The configuration of the `statistical_distance_active_learning_v1` acquisition:
    statistical distance active learning (specification 5.8, FR21).

    One setting is its policy value: the distance that the disagreement between the models of
    the mixture is measured with. Everything else is read from the goal and the context.

    Attributes:
        type: The registered name, always `"statistical_distance_active_learning_v1"`.
        distance_metric: The statistical distance between the posterior of one model of the
            mixture and the posterior of the mixture.
    """

    type: Literal["statistical_distance_active_learning_v1"] = Field(
        default="statistical_distance_active_learning_v1",
        description=(
            "The registered name of this acquisition, always "
            "'statistical_distance_active_learning_v1'. It selects the "
            "'statistical_distance_active_learning_v1' entry of the 'acquisition' registry, "
            "so that a stored acquisition says which one it is (specification 5.8). It is the "
            "only value the field accepts."
        ),
    )
    distance_metric: Literal["hellinger", "kl_divergence"] = Field(
        default="hellinger",
        description=(
            "The statistical distance that the disagreement between the posterior predictive "
            "of each model of the mixture (each sample of the hyperparameters) and the "
            "posterior predictive of the mixture is measured with: 'hellinger' (the Hellinger "
            "distance, bounded between 0 and 1) or 'kl_divergence' (the Kullback-Leibler "
            "divergence, unbounded). The score of a candidate is the mean of that distance "
            "over the models, so the candidate that the models disagree about most is the "
            "best. The default is 'hellinger', the engine's default, which one model far from "
            "the others cannot dominate."
        ),
    )
