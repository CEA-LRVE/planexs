"""The base of the optimizers that search the relaxed encoding with the engine's gradient-based
search.
"""

from __future__ import annotations

import logging
from abc import abstractmethod
from functools import partial
from typing import Any, TypeVar

import torch
from botorch.exceptions.errors import UnsupportedError
from botorch.optim.initializers import gen_batch_initial_conditions
from botorch.utils.sampling import manual_seed
from torch import Tensor

from planexs.acquisition.drawSeed import drawSeed
from planexs.encoding.sampleFeasibleEncoded import sampleFeasibleEncoded
from planexs.optimizers.AbstractOptimizer import AbstractOptimizer
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.OptimizerError import OptimizerError
from planexs.optimizers.RelaxedSearchConfig import RelaxedSearchConfig

logger = logging.getLogger(__name__)

SearchConfigT = TypeVar("SearchConfigT", bound=RelaxedSearchConfig)


class AbstractRelaxedOptimizer(AbstractOptimizer[SearchConfigT]):
    """Follows the gradient of the acquisition from several starting points, in the unit cube
    of the encoding, and rounds the best result onto valid values (specification 5.8).

    It is what `botorch_relaxed_v1` and `botorch_mixed_v1` have in common: they differ in one
    call of the engine, which is the one thing that a subclass provides (`_search`), and the
    rest is written once here: the arguments of the call, the batch, the rounding and the
    fallback.

    The search is the engine's on the relaxed encoding: every column is a continuous variable
    in `[0, 1]`, including the columns of an integer, of a grid and of an ordered choice, which
    the search treats as continuous and which are rounded afterwards. Linear inequalities and
    equalities are given to the engine as they are, and so are nonlinear inequalities, for
    which the starting points are drawn by the feasible sampler (`sampleFeasibleEncoded`),
    because the engine cannot draw them by itself. The restarts, the raw candidates they are
    picked from and the iteration cap are configuration (`RelaxedSearchConfig`).

    What a rounded result may do, and what the optimizer does about it, in this order:

    1. The result is snapped (`SearchSpaceEncoder.snapColumns`). If it satisfies the
       constraints, it is the point.
    2. If rounding broke a constraint, the neighbouring roundings (every way of rounding the
       relaxed grid and ordered columns down or up, `SearchSpaceEncoder.roundingNeighbors`)
       are examined, and the feasible one nearest to the relaxed result is the point.
    3. If none is feasible, the optimizer falls back to the best of a pool of random feasible
       points, scored by the acquisition, and logs a warning (specification 8). The size of the
       pool and the settings of the sampler that draws it are configuration.

    A batch is built sequentially: the points are searched for one after the other, and each
    point that is chosen is added to the pending points for the search of the next
    (specification FR10), through `set_X_pending` of the acquisition, together with the
    pending points that the context holds, which the acquisition was built with. The
    acquisition therefore ends a batch of `n` points with the first `n - 1` of them pending:
    it belongs to one call (see `AbstractOptimizer`). A batch of more than one point needs an
    acquisition that accepts pending points; an analytic one does not, and the optimizer says
    so in an `OptimizerError` when it is asked for a batch.

    Conditional parameters are optimized as if all of them were active, and the inactive ones
    are dropped when the point is decoded (`SearchSpaceEncoder.decode`), which is why a
    subclass can support `space:conditional`.

    Every random number comes from the generator of the context: the seeds of the engine's
    starting points, of the feasible sampler and of the fallback pool are drawn from it, and
    the global random state of torch is seeded from it for the duration of the search and
    restored afterwards, so that the same generator seed gives the same points whatever else
    the process has drawn. A subclass draws its own seeds from it too.
    """

    @abstractmethod
    def _search(self, context: OptimizerContext, arguments: dict[str, Any]) -> Tensor:
        """Runs the engine's search for one point.

        This is where the optimizers of the family differ. Every random number must come from
        `context.generator`.

        Args:
            context: The acquisition, the encoder, the constraints and the generator.
            arguments: The keyword arguments of the engine's `optimize_acqf` for one point
                (`q` is 1): the acquisition, the unit bounds, the restarts and raw candidates,
                the options (with the iteration cap and the seed), the constraints, and the
                generator of feasible starting points when there is a nonlinear constraint.

        Returns:
            The best candidate of the restarts, as the engine returns it: a tensor of `d`
            values, or of shape `(1, d)`, in the unit cube.
        """

    def maximize(self, context: OptimizerContext, n: int) -> Tensor:
        """Searches for `n` points that maximize the acquisition, one after the other.

        Args:
            context: The acquisition, the encoder, the constraints, the pending points and the
                generator. The acquisition must be differentiable, and must accept pending
                points if `n` is more than 1.
            n: The number of points, one or more.

        Returns:
            A tensor of shape `(n, d)` of encoded points, snapped onto valid values, that
            satisfy the constraints.

        Raises:
            OptimizerError: if `n` is more than 1 and the acquisition does not accept pending
                points.
            RuntimeError: if the fallback is taken and the constraints leave no feasible point
                to draw.
        """
        chosen: list[Tensor] = []
        with manual_seed(drawSeed(context.generator)):
            for position in range(n):
                relaxed = self._maximizeRelaxed(context)
                chosen.append(self._resolveCandidate(context, relaxed))
                if position + 1 < n:
                    self._addPending(context, chosen)
        return torch.stack(chosen)

    def _maximizeRelaxed(self, context: OptimizerContext) -> Tensor:
        """Maximizes the acquisition on the relaxed encoding, for one point.

        Args:
            context: The acquisition, the encoder, the constraints and the generator.

        Returns:
            The best relaxed point of the restarts, a tensor of shape `(d,)` in the unit cube,
            which is not yet rounded and may break a constraint once it is.
        """
        encoder = context.encoder
        constraints = context.constraints
        sampling = self.config.sampling
        options: dict[str, bool | float | int | str] = {
            "maxiter": self.config.max_iterations,
            "seed": drawSeed(context.generator),
        }
        if constraints.inequality is not None or constraints.equality is not None:
            # BoTorch's defaults for sampling the starting points inside a linear polytope
            # are far more than a small problem needs and dominate the run time: the values
            # are the sampler's settings (specification 3.4).
            options["n_burnin"] = sampling.polytope_burn_in
            options["n_thinning"] = sampling.polytope_thinning
        arguments: dict[str, Any] = {
            "acq_function": context.acquisition,
            "bounds": encoder.unit_bounds,
            "q": 1,
            "num_restarts": self.config.num_restarts,
            "raw_samples": self.config.raw_samples,
            "options": options,
            "inequality_constraints": constraints.inequality,
            "equality_constraints": constraints.equality,
            "nonlinear_inequality_constraints": constraints.nonlinear,
        }
        if constraints.nonlinear is not None:
            # BoTorch cannot draw feasible starting points for a nonlinear constraint by
            # itself: it needs a generator that only proposes them.
            def feasibleStarts(count: int, q: int, generator_seed: int | None) -> Tensor:
                draws = sampleFeasibleEncoded(
                    encoder,
                    constraints,
                    count * q,
                    seed=generator_seed,
                    snap=False,
                    config=sampling,
                )
                return draws.reshape(count, q, -1)

            arguments["ic_generator"] = partial(
                gen_batch_initial_conditions, generator=feasibleStarts
            )
        return self._search(context, arguments).detach().reshape(-1)

    def _resolveCandidate(self, context: OptimizerContext, relaxed: Tensor) -> Tensor:
        """Turns a relaxed result into a valid point that satisfies the constraints.

        Args:
            context: The acquisition, the encoder, the constraints and the generator.
            relaxed: The relaxed result of the search, a tensor of shape `(d,)`.

        Returns:
            The point, a tensor of shape `(d,)`: the rounded result if it is feasible, else the
            feasible neighbouring rounding nearest to it, else the best of the fallback pool.

        Raises:
            RuntimeError: if the fallback is taken and no feasible point can be drawn.
        """
        encoder = context.encoder
        constraints = context.constraints
        snapped = encoder.snapColumns(relaxed)
        if not constraints.has_constraints or bool(constraints.isFeasible(snapped)):
            return snapped

        neighbors = encoder.roundingNeighbors(relaxed)
        feasible = constraints.isFeasible(neighbors)
        if bool(feasible.any()):
            candidates = neighbors[feasible]
            distance = (candidates - relaxed).pow(2).sum(dim=-1)
            return candidates[int(distance.argmin())]

        size = self.config.fallback_pool_size
        logger.warning(
            "%s: the candidate of the search does not satisfy the constraints of the search "
            "space after rounding, and no neighbouring rounding does; falling back to the "
            "best of %d random feasible points.",
            self.config.type,
            size,
        )
        pool = sampleFeasibleEncoded(
            encoder,
            constraints,
            size,
            seed=drawSeed(context.generator),
            snap=True,
            config=self.config.sampling,
        )
        # The sampler accepts a point with the tolerance of its own settings, and the
        # constraints of the context may be stricter: only what they accept is returned.
        pool = pool[constraints.isFeasible(pool)]
        if pool.shape[0] == 0:
            raise RuntimeError(
                "Found no point satisfying the search space's constraints, with the tolerance "
                "of the constraints, among the random feasible points of the fallback: the "
                "feasible region may be empty or very small, or the tolerance of the "
                "sampling settings looser than that of the constraints."
            )
        with torch.no_grad():
            values = context.acquisition(pool.unsqueeze(1))
        return pool[int(values.argmax())]

    def _addPending(self, context: OptimizerContext, chosen: list[Tensor]) -> None:
        """Makes the points chosen so far pending for the search of the next one.

        The pending points of the context are kept: the acquisition was built with them, and
        `set_X_pending` replaces what it holds.

        Args:
            context: The acquisition and the pending points.
            chosen: The points of the batch chosen so far, each a tensor of shape `(d,)`.

        Raises:
            OptimizerError: if the acquisition does not accept pending points.
        """
        pending = torch.stack(chosen)
        if context.pending_points is not None:
            pending = torch.cat([context.pending_points, pending])
        try:
            context.acquisition.set_X_pending(pending)
        except UnsupportedError as error:
            raise OptimizerError(
                "The acquisition does not take pending points into account, so a batch of "
                "more than one point cannot be built from it: each point that is chosen must "
                "be pending for the search of the next.",
                component=f"acquisition_optimizer {self.config.type!r}",
                field_path="acquisition",
                suggestion="ask for one point at a time, or use an acquisition that supports "
                "pending points (the pending:supported tag)",
            ) from error
