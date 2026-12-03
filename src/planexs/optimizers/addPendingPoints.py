"""Makes the points of a batch chosen so far pending for the choice of the next one."""

from __future__ import annotations

import torch
from botorch.exceptions.errors import UnsupportedError
from torch import Tensor

from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.OptimizerError import OptimizerError


def addPendingPoints(
    context: OptimizerContext, chosen: list[Tensor], *, component: str
) -> None:
    """Makes the points of a batch chosen so far pending for the choice of the next one
    (specification FR10), through `set_X_pending` of the acquisition.

    It is what an optimizer that builds a batch one point at a time does between two points,
    so that the points of a batch complement each other, and it is written once for all of
    them (`AbstractRelaxedOptimizer` and `RandomCandidatesOptimizer`). The pending points of
    the context are kept: the acquisition was built with them, and `set_X_pending` replaces
    what it holds. The acquisition ends up with the points chosen so far pending, so it belongs
    to one call (see `AbstractOptimizer`).

    Args:
        context: The acquisition and the pending points.
        chosen: The points of the batch chosen so far, each a tensor of shape `(d,)`.
        component: Who the error is about, for example `acquisition_optimizer
            'random_candidates_v1'`.

    Raises:
        OptimizerError: if the acquisition does not accept pending points (an analytic
            acquisition of the engine refuses them altogether), so that a batch of more than
            one point cannot be built from it.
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
            component=component,
            field_path="acquisition",
            suggestion="ask for one point at a time, or use an acquisition that supports "
            "pending points (the pending:supported tag)",
        ) from error
