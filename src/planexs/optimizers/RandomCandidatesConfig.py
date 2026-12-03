"""The configuration schema of the `random_candidates_v1` optimizer."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig


class RandomCandidatesConfig(ComponentConfig):
    """The configuration of the `random_candidates_v1` optimizer: the gradient-free search
    that scores random feasible candidates and keeps the best (specification 5.8).

    It is the stored form of the optimizer (what a configuration file says), and
    `RandomCandidatesOptimizer.fromConfig` builds the optimizer from it (specification 5.8,
    5.12). The search has three settings, and each is a policy value that changes which
    points the optimizer returns or what a search costs (specification 3.4): how many
    candidates it scores, how many it scores in one call of the acquisition, and the settings
    of the sampler that draws them. A study stores its settings in its resolved
    configuration, so a later change of a default never alters how an old study searches.

    Attributes:
        type: The registered name, always `"random_candidates_v1"`.
        n_candidates: The random feasible candidates scored for each search, in candidates.
        scoring_batch_size: The candidates scored in one call of the acquisition, in
            candidates.
        sampling: The settings of the feasible-point sampler.
    """

    type: Literal["random_candidates_v1"] = Field(
        default="random_candidates_v1",
        description=(
            "The registered name of this optimizer, always 'random_candidates_v1'. It "
            "selects the 'random_candidates_v1' entry of the 'acquisition_optimizer' "
            "registry, so that a stored optimizer says which one it is (specification 5.8). "
            "It is the only value the field accepts."
        ),
    )
    n_candidates: int = Field(
        default=1024,
        ge=1,
        description=(
            "How many random feasible candidate points are scored by the acquisition, in "
            "candidates per call of the optimizer. One pool is drawn for a call, and a batch "
            "chooses its points from it: the draw is paid once, and the pool is scored again "
            "for each point of the batch, because the pending points change. The optimizer "
            "follows no gradient, so the quality of its result is the quality of the best "
            "candidate it drew: a larger pool finds a better point, the gain shrinks as the "
            "pool grows, and the pool that a given quality needs grows quickly with the "
            "number of encoded columns, so a high-dimensional search space wants more "
            "candidates, or an optimizer that follows gradients. The cost is one evaluation "
            "of the acquisition for each candidate and for each point of the batch, plus the "
            "cost of drawing the candidates: with no constraint the draw is negligible, and "
            "under linear constraints it is the larger part of the cost, because each "
            "candidate is the end of a chain of steps inside the feasible region (see "
            "'sampling'). Candidates that are the same point after rounding onto valid values "
            "(a space of a few choices has only a few points) are scored once. It must be at "
            "least 1; a batch of more points than the pool holds distinct points repeats "
            "points, with a warning in the log. The default is 1024: a power of two, which "
            "keeps a scrambled Sobol sequence balanced, and twice the 512 candidates that the "
            "legacy alpha layer picked its restarts from and drew its fallback from, because "
            "here there is no gradient step to refine a candidate. It is a starting point and "
            "not a recommendation for every problem."
        ),
    )
    scoring_batch_size: int = Field(
        default=1024,
        ge=1,
        description=(
            "How many candidates are scored in one call of the acquisition, in candidates. "
            "The pool is scored in chunks of this size, so that the memory of the largest "
            "call is bounded whatever 'n_candidates' is: a Monte Carlo acquisition holds a "
            "set of posterior samples for each candidate of a call, and a pool of tens of "
            "thousands scored at once can exhaust the memory of the device. It changes how "
            "the work is divided and not what is found: the points returned are the same for "
            "any value, up to the rounding error of the engine's arithmetic. A smaller value "
            "uses less memory and makes more calls, each with its own overhead. It may be "
            "larger than 'n_candidates', which then scores the pool in one call. The default "
            "is 1024: the default pool is scored in one call, as the legacy fallback scored "
            "its pool, and a larger pool is divided into calls of that size."
        ),
    )
    sampling: FeasibleSamplingConfig = Field(
        default_factory=FeasibleSamplingConfig,
        description=(
            "The settings of the feasible-point sampler that draws the candidates: the "
            "rounds of candidates it draws while it looks for points that satisfy the "
            "constraints, the burn-in and thinning of the hit-and-run chain that draws them "
            "inside linear constraints (an equality included), and the tolerance with which "
            "a candidate counts as feasible, with the schema and the defaults of a study's "
            "'sampling' settings. They matter only for a search space with constraints. The "
            "optimizer keeps only the candidates that the constraints of the study accept, "
            "with their own tolerance, so a larger 'feasibility_tolerance' here than there "
            "does not let a point through."
        ),
    )
