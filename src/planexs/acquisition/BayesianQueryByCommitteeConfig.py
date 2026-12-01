"""The configuration schema of the `bayesian_query_by_committee_v1` acquisition."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class BayesianQueryByCommitteeConfig(ComponentConfig):
    """The configuration of the `bayesian_query_by_committee_v1` acquisition: Bayesian query by
    committee (specification 5.8, FR21).

    It has no setting: the acquisition is an analytic function of the model, and everything it
    reads comes from the goal and the context (the outcome to learn and the pending points).

    Attributes:
        type: The registered name, always `"bayesian_query_by_committee_v1"`.
    """

    type: Literal["bayesian_query_by_committee_v1"] = Field(
        default="bayesian_query_by_committee_v1",
        description=(
            "The registered name of this acquisition, always "
            "'bayesian_query_by_committee_v1'. It selects the "
            "'bayesian_query_by_committee_v1' entry of the 'acquisition' registry, so that a "
            "stored acquisition says which one it is (specification 5.8). It is the only "
            "value the field accepts."
        ),
    )
