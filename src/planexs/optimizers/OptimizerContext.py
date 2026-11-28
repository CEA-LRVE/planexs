"""The read-only information an acquisition optimizer receives."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from torch import Tensor

from planexs.encoding.EncodedConstraints import EncodedConstraints
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.optimizers.checkedPoints import checkedPoints
from planexs.optimizers.OptimizerError import OptimizerError

#: Who the errors of this module are about.
_COMPONENT = "optimizer context"


@dataclass(frozen=True, eq=False, kw_only=True)
class OptimizerContext:
    """Everything an acquisition optimizer is given to search for points (specification 5.8,
    6).

    An acquisition optimizer looks for the point or the batch that maximizes an acquisition
    under the constraints (specification 4, "Acquisition optimizer"). The context holds what
    that needs: the function to maximize (`acquisition`), the space it is maximized in
    (`encoder`), the constraints every point must satisfy (`constraints`), the points that are
    taken already (`pending_points`) and a source of randomness (`generator`). It is built
    with keywords, `OptimizerContext(acquisition=..., encoder=..., ...)`, and the number of
    points is not in it: that is asked for in each call (`AbstractOptimizer.optimize`), as it
    is for a design.

    **What it holds.** `n` is the number of points of a set, and `d` the number of encoded
    columns of the encoder.

    - `acquisition` is the native acquisition function of the engine (a BoTorch
      `AcquisitionFunction`), already built by the acquisition builder from the surrogate, the
      goal and the pending points. The optimizer only calls it, and does not rebuild it.
    - `encoder` is the encoder of the problem's search space. The points an optimizer returns
      are points of its unit cube (`unit_bounds`), and it is how the optimizer snaps a relaxed
      point onto valid values and tells the columns of a parameter apart.
    - `constraints` are the constraints of the search space, rewritten on the encoded columns
      (specification 5.5), in the formats the engine's optimizers take, with a feasibility
      check on encoded points. An optimizer returns only points that satisfy them.
    - `pending_points` has shape `(n, d)`, in the unit cube: the points that were chosen for
      the current batch, or suggested earlier and not reported yet (specification 5.2, FR10).
      The acquisition was built with them, so they weigh on its value already, and the
      optimizer needs them in order to add each point it chooses to them, so that the points
      of a batch complement each other. It is `None` when there are none. An empty set of
      shape `(0, d)`, which a caller that collects the pending points into a tensor gets when
      none is pending, is read as `None`, so that "no pending point" has one representation
      (as in `AcquisitionBuildContext`).
    - `generator` is the seeded generator that every random choice of the search draws from:
      the starting points, the random candidates, the subset of an enumeration. Drawing from it
      advances it. The study gives each call a generator of its own, derived for the ask and
      the component (specification 3.7, 5.11), so that no optimizer disturbs the stream of
      another and the same seed gives the same points.

    **Checked when it is built.** The acquisition must be a native one, and the pending points
    are checked once, here, so that an optimizer can rely on them and a mistake surfaces with
    the name of the field and not as a shape error inside the engine (specification 3.6). The
    rules for the points are those of `checkedPoints`: a tensor of shape `(n, d)`, in the
    precision of the encoder, with finite values in `[0, 1]`.

    **Read-only.** The context is frozen: no field can be assigned, deleted or added. The
    tensors are shared with the caller and not copied, which is cheap and which a frozen
    dataclass cannot prevent from being abused, so an optimizer must not modify them in place.
    The generator is meant to change, and so is the pending set of the acquisition, which a
    batch builds up (see `AbstractOptimizer`).

    Contexts are compared by identity (`eq=False`): the acquisition, the encoder and the
    constraints are not values to compare.

    Attributes:
        acquisition: The native acquisition function to maximize.
        encoder: The encoder of the problem's search space.
        constraints: The constraints of the search space, on the encoded columns.
        generator: The seeded generator that every random choice of the search draws from.
        pending_points: The encoded points chosen but not evaluated yet, shape `(n, d)`, or
            `None`.

    Raises:
        OptimizerError: if the acquisition is not a BoTorch `AcquisitionFunction`, or the
            pending points are malformed in any of the ways above. The message names the
            field and says how to fix it.
    """

    acquisition: AcquisitionFunction
    encoder: SearchSpaceEncoder
    constraints: EncodedConstraints
    generator: torch.Generator
    pending_points: Tensor | None = None

    def __post_init__(self) -> None:
        """Checks the acquisition and the pending points, and reads an empty set of pending
        points as `None`.

        Raises:
            OptimizerError: if the acquisition is not a native one or the pending points are
                malformed.
        """
        if not isinstance(self.acquisition, AcquisitionFunction):
            raise OptimizerError(
                "acquisition must be a BoTorch AcquisitionFunction, the native function that "
                f"an acquisition builder returns; got {type(self.acquisition).__name__}.",
                component=_COMPONENT,
                field_path="acquisition",
                suggestion="pass the function that the build of the acquisition returned",
            )
        pending = self.pending_points
        if pending is not None:
            pending = checkedPoints(
                "pending_points", pending, self.encoder, component=_COMPONENT
            )
            if pending.shape[0] == 0:
                pending = None
        # Frozen dataclass: `object.__setattr__` is the sanctioned way to normalize.
        object.__setattr__(self, "pending_points", pending)
