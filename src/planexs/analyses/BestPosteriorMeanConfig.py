"""The configuration schema of the `best_posterior_mean_v1` analysis."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig


class BestPosteriorMeanConfig(ComponentConfig):
    """The configuration of the `best_posterior_mean_v1` analysis: the point with the best
    posterior mean (specification 5.10).

    It is the stored form of the analysis (what a configuration file says), and
    `BestPosteriorMean.fromConfig` builds the analysis from it (specification 5.12). What is
    best is read from the goal (the outcomes, their directions and their weights); what the
    analysis chooses among, and whether the outcome constraints count, are its own settings.
    The surrogate is fitted by the study and given to the analysis on demand.

    Attributes:
        type: The registered name, always `"best_posterior_mean_v1"`.
        respect_outcome_constraints: Whether only points whose predicted outcomes meet the
            goal's outcome constraints can be the best point.
        candidates: Which points are ranked: the observed ones, or those and a sample.
        n_candidates: The size of the sample, when one is drawn.
        sampling: The settings of the feasible sampler that draws the sample.
    """

    type: Literal["best_posterior_mean_v1"] = Field(
        default="best_posterior_mean_v1",
        description=(
            "The registered name of this analysis, always 'best_posterior_mean_v1'. It "
            "selects the 'best_posterior_mean_v1' entry of the 'analysis' registry, so that a "
            "stored analysis says which one it is (specification 5.10). It is the only value "
            "the field accepts."
        ),
    )
    respect_outcome_constraints: bool = Field(
        default=True,
        strict=True,
        description=(
            "Whether only the points whose predicted outcomes meet every outcome constraint "
            "of the goal can be the best point, a flag. The posterior mean of each "
            "constrained outcome is compared with its bound, so a point counts as feasible "
            "when the surrogate expects it to be, whatever its uncertainty. When True, a "
            "point that is expected to break a limit is passed over, and if no point is "
            "expected to meet the constraints the answer is empty. When False the "
            "constraints are ignored. It has no effect on a goal with no outcome "
            "constraints. The default is True: a best point that is expected to break a "
            "limit the caller stated is not an answer to the goal (FR15)."
        ),
    )
    candidates: Literal["observed", "observed_and_sample"] = Field(
        default="observed",
        description=(
            "Which points are ranked by their posterior mean. 'observed' ranks the points of "
            "the completed trials, so the answer is a point that was evaluated, whose "
            "predicted value is the smoothed belief about what was measured there, which is "
            "less biased by noise than the measurement itself. 'observed_and_sample' ranks "
            "those and also a sample of 'n_candidates' feasible points of the search space "
            "that were never evaluated, so the answer can be where the surrogate expects the "
            "optimum to lie: it is never worse, by the surrogate, than the observed answer. "
            "The sample is drawn from the random sources of the study, so the same study "
            "state gives the same answer. The default is 'observed': it needs no sampler, "
            "and it recommends only what has been evaluated, which is what a caller who "
            "wants to deploy a measured configuration expects."
        ),
    )
    n_candidates: int = Field(
        default=1024,
        ge=1,
        strict=True,
        description=(
            "The number of feasible points drawn from the search space to be ranked beside "
            "the observed ones, a count of points. It is read only when 'candidates' is "
            "'observed_and_sample'. The surrogate predicts every candidate in one batched "
            "call, so the cost grows linearly with it. A larger sample gets closer to the "
            "optimum and is needed in more dimensions. The default is 1024, a power of two, "
            "so that the scrambled Sobol points that the sampler draws without constraints "
            "are balanced: enough to land near the optimum of a smooth surface in a handful "
            "of dimensions at the price of one prediction of about a thousand points. It is "
            "a starting point, and the search space of a high-dimensional problem will want "
            "more."
        ),
    )
    sampling: FeasibleSamplingConfig = Field(
        default_factory=FeasibleSamplingConfig,
        description=(
            "The settings of the sampler that draws the candidate sample inside the "
            "constraints of the search space: its rounds, its oversampling, the hit-and-run "
            "chain for linear constraints and the feasibility tolerance. It is read only when "
            "'candidates' is 'observed_and_sample'. The default is the sampler's own "
            "defaults, documented on 'FeasibleSamplingConfig', so that this analysis samples "
            "the way the designs do."
        ),
    )
