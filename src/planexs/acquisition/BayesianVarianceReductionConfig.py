"""The configuration schema of the `bayesian_variance_reduction_v1` acquisition."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class BayesianVarianceReductionConfig(ComponentConfig):
    """The configuration of the `bayesian_variance_reduction_v1` acquisition: global variance
    reduction with a fully Bayesian treatment of the hyperparameters (specification 5.8, FR21).

    It has no setting: the acquisition is an analytic function of the model, and everything it
    reads comes from the goal and the context (the outcome to learn and the pending points).

    Attributes:
        type: The registered name, always `"bayesian_variance_reduction_v1"`.
    """

    type: Literal["bayesian_variance_reduction_v1"] = Field(
        default="bayesian_variance_reduction_v1",
        description=(
            "The registered name of this acquisition, always "
            "'bayesian_variance_reduction_v1'. It selects the "
            "'bayesian_variance_reduction_v1' entry of the 'acquisition' registry, so that a "
            "stored acquisition says which one it is (specification 5.8). It is the only "
            "value the field accepts."
        ),
    )
