"""The configuration schema of the `log_ei_v1` acquisition."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig

#: The named rules that say how `log_ei_v1` chooses the incumbent, the value that a candidate
#: must improve on (see `LogEIConfig.incumbent`). A rule is a name selected in the
#: configuration, so that the choice is reachable by the caller and stored with the study
#: (specification 3.4).
IncumbentRule = Literal["best_observed", "best_posterior_mean"]


class LogEIConfig(ComponentConfig):
    """The configuration of the `log_ei_v1` acquisition: how the incumbent is chosen.

    It is the stored form of the acquisition (what a configuration file says), and
    `LogEIBuilder.fromConfig` builds the builder from it (specification 5.8, 5.12). The
    expected improvement of a candidate is measured against an incumbent, the best value that
    is believed to have been reached so far, and the only choice that the acquisition leaves
    to the caller is which value that is.

    Attributes:
        type: The registered name, always `"log_ei_v1"`.
        incumbent: The rule that chooses the incumbent.
    """

    type: Literal["log_ei_v1"] = Field(
        default="log_ei_v1",
        description=(
            "The registered name of this acquisition, always 'log_ei_v1'. It selects the "
            "'log_ei_v1' entry of the 'acquisition' registry, so that a stored acquisition "
            "says which one it is (specification 5.8). It is the only value the field "
            "accepts."
        ),
    )
    incumbent: IncumbentRule = Field(
        default="best_observed",
        description=(
            "The named rule that chooses the incumbent: the value that a candidate has to "
            "improve on, in the units of the objective as the goal states it (a weighted sum "
            "of the outcomes for a goal with weights). The rules are 'best_observed' (the "
            "best value among the observations, as they were reported) and "
            "'best_posterior_mean' (the best value of the posterior mean of the model at the "
            "observed points, which is a denoised estimate of the best value reached). The "
            "incumbent is the best in "
            "the direction of the goal: the largest for an outcome that is maximized, the "
            "smallest for one that is minimized. The default is 'best_observed': it is the "
            "classical definition of expected improvement and what BoTorch documents for its "
            "analytic function, whose incumbent is 'the best function value observed so far "
            "(assumed noiseless)', and it needs no evaluation of the model. Choose "
            "'best_posterior_mean' for noisy observations: the best observation is then "
            "partly a lucky measurement, an incumbent that is too good, and the acquisition "
            "would underrate every candidate and stop exploring too early."
        ),
    )
