"""The `botorch_mixed_v1` optimizer: the gradient-based search, made for each assignment of the
unordered choices.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, cast

from botorch.exceptions.errors import CandidateGenerationError
from botorch.optim.initializers import gen_batch_initial_conditions
from botorch.optim.optimize import optimize_acqf, optimize_acqf_mixed
from torch import Tensor

from planexs.acquisition.drawSeed import drawSeed
from planexs.optimizers.AbstractRelaxedOptimizer import AbstractRelaxedOptimizer
from planexs.optimizers.BotorchMixedConfig import BotorchMixedConfig
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.registerOptimizer import registerOptimizer


@registerOptimizer(
    "botorch_mixed_v1",
    config=BotorchMixedConfig,
    description=(
        "Maximizes the acquisition with the engine's mixed search: the gradient-based search "
        "of botorch_relaxed_v1 for each assignment of the unordered choices, or for a random "
        "subset of them; a batch is built one point at a time and needs an acquisition that "
        "accepts pending points."
    ),
    needs=frozenset({"acquisition:differentiable"}),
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
class BotorchMixedOptimizer(AbstractRelaxedOptimizer[BotorchMixedConfig]):
    """The engine's `optimize_acqf_mixed`: the search of `botorch_relaxed_v1` with the
    unordered choices fixed to each of their assignments in turn (specification 5.8, FR1).

    A search space with unordered choices (categorical and boolean parameters) has, for each of
    them, a block of one-hot columns, and a gradient cannot move from one level to another:
    relaxing the block and rounding it afterwards finds a poor point. This optimizer instead
    fixes the columns of every block to one level, so that the search is continuous in
    everything else, makes the search of `AbstractRelaxedOptimizer` once for each assignment,
    and returns the best result by the acquisition. The assignments are all the combinations of
    the levels when there are at most `max_categorical_combinations` of them, and otherwise a
    uniform random subset of that size (`SearchSpaceEncoder.categoricalFixedFeatures`), drawn
    from the generator of the context and drawn again for each point of a batch. The seed makes
    the subset reproducible, and the draws stop after a bounded number of attempts (the
    `categorical_subset_attempts_factor` of the encoder's configuration), so that a subset can
    be a little smaller than the cap. A search space without unordered choices has no
    assignment to enumerate, and the search is then that of `botorch_relaxed_v1`.

    Everything else is as in `AbstractRelaxedOptimizer`: the rounding, the neighbouring
    roundings and the fallback, the batch built point after point with each chosen point made
    pending for the next, and every random number from the generator. The restarts and raw
    candidates of the configuration are those of each assignment, so the time of a search is
    about that of the relaxed optimizer times the number of assignments.

    Conditional parameters are supported as in the relaxed optimizer: they are optimized as if
    all were active, and the inactive ones are dropped when the point is decoded, whatever the
    assignment of the choice that switches them on.

    With a nonlinear constraint, the assignments are not given to `optimize_acqf_mixed` but
    searched one by one by this class: when the engine (BoTorch 0.18) fixes columns and has a
    nonlinear constraint, it hands the constraint a vector in the wrong layout, so that the
    constraint sees the wrong values, is ignored by the solver, and every candidate ends
    infeasible (`CandidateGenerationError`). The search of each assignment fixes the columns
    through the bounds instead, which the engine handles correctly, and is the engine's own
    loop otherwise: the best candidate by the acquisition, the assignments the engine cannot
    find a candidate for being skipped.
    """

    def _search(self, context: OptimizerContext, arguments: dict[str, Any]) -> Tensor:
        """Runs the engine's search for one point, for each assignment of the unordered
        choices.

        Args:
            context: The acquisition, the encoder, the constraints and the generator.
            arguments: The keyword arguments of the engine's `optimize_acqf`.

        Returns:
            The best candidate of the assignments, of shape `(1, d)`, with the columns of each
            unordered choice at a level.
        """
        assignments = context.encoder.categoricalFixedFeatures(
            self.config.max_categorical_combinations, drawSeed(context.generator)
        )
        if not assignments:
            candidate, _ = optimize_acqf(**arguments)
        elif arguments["nonlinear_inequality_constraints"] is not None:
            candidate = self._searchEach(assignments, arguments)
        else:
            candidate, _ = optimize_acqf_mixed(fixed_features_list=assignments, **arguments)
        return candidate

    @staticmethod
    def _searchEach(assignments: list[dict[int, float]], arguments: dict[str, Any]) -> Tensor:
        """Runs the engine's search once for each assignment, the columns of the choices being
        fixed through the bounds, and keeps the best candidate.

        This is `optimize_acqf_mixed` for the case in which that function cannot be used: see
        the class docstring.

        Args:
            assignments: The level of each unordered choice to search for, as the value of
                each of its columns.
            arguments: The keyword arguments of the engine's `optimize_acqf`, with the
                feasible starting points generator of the nonlinear constraints.

        Returns:
            The best candidate by the acquisition, of shape `(1, d)`.

        Raises:
            CandidateGenerationError: if the engine finds no candidate for any assignment.
        """
        starts = arguments["ic_generator"].keywords["generator"]
        best: tuple[Tensor, float] | None = None
        for assignment in assignments:
            bounds = arguments["bounds"].clone()
            for column, level in assignment.items():
                bounds[:, column] = level
            try:
                candidate, value = optimize_acqf(
                    **{
                        **arguments,
                        "bounds": bounds,
                        "ic_generator": partial(
                            gen_batch_initial_conditions,
                            generator=_withColumns(starts, assignment),
                        ),
                    }
                )
            except CandidateGenerationError:
                continue
            score = float(cast(Tensor, value))  # the engine returns it unless told not to
            if best is None or score > best[1]:
                best = (candidate, score)
        if best is None:
            raise CandidateGenerationError(
                "Candidate generation failed for all the assignments of the unordered choices."
            )
        return best[0]


def _withColumns(
    starts: Callable[[int, int, int | None], Tensor], assignment: dict[int, float]
) -> Callable[[int, int, int | None], Tensor]:
    """The starting points generator, with the columns of one assignment set.

    Args:
        starts: The generator of feasible starting points, which takes the count, `q` and a
            seed.
        assignment: The value of each column to fix.

    Returns:
        A generator of the same points with those columns at the assignment, so that the
        engine picks its starting points by the acquisition at the assignment.
    """

    def fixedStarts(count: int, q: int, seed: int | None) -> Tensor:
        points = starts(count, q, seed).clone()
        for column, level in assignment.items():
            points[..., column] = level
        return points

    return fixedStarts
