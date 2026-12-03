"""The `random_candidates_v1` optimizer: scores random feasible candidates and keeps the
best, with no gradient.
"""

from __future__ import annotations

import logging

import torch
from botorch.utils.sampling import manual_seed
from torch import Tensor

from planexs.acquisition.drawSeed import drawSeed
from planexs.encoding.sampleFeasibleEncoded import sampleFeasibleEncoded
from planexs.optimizers.AbstractOptimizer import AbstractOptimizer
from planexs.optimizers.addPendingPoints import addPendingPoints
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.OptimizerError import OptimizerError
from planexs.optimizers.RandomCandidatesConfig import RandomCandidatesConfig
from planexs.optimizers.registerOptimizer import registerOptimizer

logger = logging.getLogger(__name__)


@registerOptimizer(
    "random_candidates_v1",
    config=RandomCandidatesConfig,
    description=(
        "Maximizes the acquisition by scoring random feasible candidates and keeping the "
        "best, with no gradient, so that any acquisition works; a batch is built one point "
        "at a time and needs an acquisition that accepts pending points."
    ),
    supports=frozenset(
        {
            "space:categorical",
            "space:conditional",
            "constraints:linear",
            "constraints:equality",
            "constraints:nonlinear",
        }
    ),
)
class RandomCandidatesOptimizer(AbstractOptimizer[RandomCandidatesConfig]):
    """Draws a pool of random feasible candidates, scores each with the acquisition, and
    returns the best (specification 5.8).

    It is the optimizer of the second family, the one that follows no gradient: it only
    evaluates the acquisition, so it works with an acquisition that is not differentiable
    (a step, a rounding, a function of a native model that breaks the chain of gradients),
    which `botorch_relaxed_v1` and `botorch_mixed_v1` refuse, and it needs no tag of the
    acquisition. What it gives up is the refinement of a candidate: its result is the best
    point that it drew, so it is as good as the pool is dense (`n_candidates`), and a
    high-dimensional search space needs far more candidates than a gradient-based search
    needs restarts. It is also the one that does not depend on the engine's solvers, so it is
    the choice for an acquisition whose maximum is better found by looking than by climbing.

    **The candidates.** They are drawn by the feasible sampler (`sampleFeasibleEncoded`),
    which is what the rest of the library calls random feasible points (the fallback pool of
    the relaxed optimizers, the reference set of an acquisition): a scrambled Sobol sequence
    seeded from the generator of the context, in the unit cube of the encoding and rounded
    onto valid values. With linear constraints, an equality included, the points come from
    the hit-and-run chain inside the polytope, and nonlinear constraints are met by
    rejection (specification 5.5). Every candidate therefore satisfies the constraints and
    decodes to a legal parameterization, whatever the space has: unordered choices, conditional
    parameters, grids, constraints of every kind (hence the tags it supports). The settings of
    the sampler are configuration (`sampling`). Candidates that are the same point once rounded
    are scored once, in the order in which they were drawn.

    **The search.** One pool is drawn for a call, and the pool is scored in chunks of
    `scoring_batch_size` candidates with the gradient off. The best candidate by the
    acquisition is the point. A batch is built one point at a time, as in
    `AbstractRelaxedOptimizer` (FR10): each point that is chosen is made pending for the next
    (`addPendingPoints`, together with the pending points of the context), the pool is scored
    again, and the best candidate that has not been chosen is the next point. A batch is
    therefore made of distinct points whenever the pool holds enough of them; when the pool
    holds fewer distinct points than the batch asks for, which only happens in a space of a few
    points, the points are repeated after all have been chosen, and a warning says so. A batch
    needs an acquisition that accepts pending points: an analytic acquisition of the engine
    does not, and the optimizer says so in an `OptimizerError` when it is asked for a batch of
    more than one, as the relaxed optimizers do. Asking for one point never needs them.

    **What it does not do.** It does not refine the best candidate, it does not look for the
    maximum between candidates, and it does not use the starting points of any engine solver.
    An acquisition that gives a score that is not a number, or an infinite one, is an error
    that names the acquisition and not a point chosen by the way the arithmetic happens to
    compare it. A score of minus infinity is the worst score, and is allowed.

    **Randomness.** Every random number comes from the generator of the context: the seed of
    the candidates is drawn from it, and so is the seed that the global random state of torch
    is set to while the acquisition is scored and put back afterwards, so that an acquisition
    that draws from the global state gives the same scores for the same generator seed. The
    same configuration, context and generator seed give the same points whatever else the
    process has drawn.

    Where the candidates come from is a choice that a reasonable user may want to make
    differently (uniform draws, points around the best observed one), and the `design` kind of
    components is where such procedures live. The layers of specification 5.1 do not let
    `optimizers` depend on `designs`, so this optimizer draws with the feasible sampler, and
    another source of candidates is another optimizer, registered under its own name.
    """

    def maximize(self, context: OptimizerContext, n: int) -> Tensor:
        """Searches for `n` points that maximize the acquisition, one after the other, among
        a pool of random feasible candidates.

        Args:
            context: The acquisition, the encoder, the constraints, the pending points and the
                generator. The acquisition must accept pending points if `n` is more than 1.
            n: The number of points, one or more.

        Returns:
            A tensor of shape `(n, d)` of encoded points, snapped onto valid values, that
            satisfy the constraints.

        Raises:
            OptimizerError: if `n` is more than 1 and the acquisition does not accept pending
                points, or the acquisition gives a score that is not a number or is
                infinite, or does not give one score for each candidate.
            RuntimeError: if the constraints leave no feasible candidate.
        """
        component = f"acquisition_optimizer {self.config.type!r}"
        with manual_seed(drawSeed(context.generator)):
            pool = self._drawPool(context)
            if n > pool.shape[0]:
                logger.warning(
                    "%s: the pool holds %d distinct feasible points, fewer than the %d "
                    "asked for, so points are repeated after every one has been chosen. "
                    "The space has few points: ask for fewer, or check the constraints.",
                    self.config.type,
                    pool.shape[0],
                    n,
                )
            available = torch.ones(pool.shape[0], dtype=torch.bool, device=pool.device)
            chosen: list[Tensor] = []
            for position in range(n):
                scores = self._score(context, pool, component)
                if not bool(available.any()):
                    # Only when the batch is larger than the pool, which has been reported.
                    available = torch.ones_like(available)
                candidates = available.nonzero().reshape(-1)
                best = candidates[int(scores[candidates].argmax())]
                available[best] = False
                chosen.append(pool[best])
                if position + 1 < n:
                    addPendingPoints(context, chosen, component=component)
        return torch.stack(chosen)

    def _drawPool(self, context: OptimizerContext) -> Tensor:
        """Draws the candidates: distinct feasible points, snapped onto valid values.

        Args:
            context: The encoder, the constraints and the generator.

        Returns:
            A tensor of shape `(m, d)` with `m` at most `n_candidates`: the candidates that
            the constraints of the context accept, without the repeats, in the order in which
            they were drawn.

        Raises:
            RuntimeError: if no feasible candidate can be drawn.
        """
        constraints = context.constraints
        pool = sampleFeasibleEncoded(
            context.encoder,
            constraints,
            self.config.n_candidates,
            seed=drawSeed(context.generator),
            snap=True,
            config=self.config.sampling,
        )
        # The sampler accepts a point with the tolerance of its own settings, and the
        # constraints of the context may be stricter: only what they accept is a candidate.
        pool = pool[constraints.isFeasible(pool)]
        if pool.shape[0] == 0:
            raise RuntimeError(
                "Found no point satisfying the search space's constraints, with the tolerance "
                "of the constraints, among the random feasible candidates: the feasible "
                "region may be empty or very small, or the tolerance of the sampling "
                "settings looser than that of the constraints."
            )
        return _distinct(pool)

    def _score(self, context: OptimizerContext, pool: Tensor, component: str) -> Tensor:
        """Scores every candidate with the acquisition, with the gradient off.

        Args:
            context: The acquisition.
            pool: The candidates, shape `(m, d)`.
            component: Who an error is about.

        Returns:
            One score for each candidate, shape `(m,)`.

        Raises:
            OptimizerError: if the acquisition does not give one score for each candidate, or
                gives one that is not a number or is plus infinity.
        """
        size = self.config.scoring_batch_size
        chunks: list[Tensor] = []
        with torch.no_grad():
            for start in range(0, pool.shape[0], size):
                points = pool[start : start + size]
                scores = context.acquisition(points.unsqueeze(1))
                if scores.shape != (points.shape[0],):
                    raise OptimizerError(
                        f"The acquisition must give one score for each candidate: a tensor "
                        f"of shape ({points.shape[0]},) for {points.shape[0]} candidates of "
                        f"one point each; got {tuple(scores.shape)}.",
                        component=component,
                        field_path="acquisition",
                        suggestion="use an acquisition built for candidates of one point "
                        "(q = 1)",
                    )
                chunks.append(scores)
        scores = torch.cat(chunks)
        if bool((torch.isnan(scores) | (scores == torch.inf)).any()):
            raise OptimizerError(
                "The acquisition scored a candidate with a value that is not a number, or "
                "with plus infinity, so the best candidate cannot be told.",
                component=component,
                field_path="acquisition",
                suggestion="check the acquisition and the surrogate it was built from at "
                "the candidates of the search",
            )
        return scores


def _distinct(points: Tensor) -> Tensor:
    """The distinct rows of a set of points, in the order of their first occurrence.

    Args:
        points: A tensor of shape `(m, d)`.

    Returns:
        The rows that are not repeats of an earlier row, shape `(k, d)` with `k` at most `m`.
    """
    unique, inverse = torch.unique(points, dim=0, return_inverse=True)
    positions = torch.arange(points.shape[0], device=points.device)
    first = torch.full(
        (unique.shape[0],), points.shape[0], dtype=positions.dtype, device=points.device
    )
    first = first.scatter_reduce(0, inverse, positions, reduce="amin")
    return points[first.sort().values]
