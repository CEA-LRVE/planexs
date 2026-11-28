"""The contract of the `acquisition_optimizer` kind of components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, Self, TypeVar

import torch
from torch import Tensor

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.optimizers.checkedPoints import checkedPoints
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.OptimizerError import OptimizerError

ConfigT = TypeVar("ConfigT", bound=ComponentConfig)


class AbstractOptimizer(ABC, Generic[ConfigT]):
    """Searches the encoded space for the points that maximize an acquisition, under the
    constraints (specification 5.8, 6).

    An acquisition is a score over candidate points, and an optimizer is what turns it into a
    choice: the point, or the batch of points, worth evaluating next (specification 4). How the
    search is made is chosen by name in configuration (specification 3.3), so each way is a
    component of this kind: a concrete subclass, registered under a permanent name with
    `registerOptimizer`, together with the configuration schema that holds its settings. The
    engine's gradient-based search on the relaxed encoding, the enumeration of the categorical
    assignments, and the scoring of random feasible candidates are three of them, and the
    catalogue is open (specification 1.3).

    What every optimizer guarantees, and a plugin's must too:

    - **Constraints.** It returns only points that satisfy the constraints of the context
      (specification 5.8). `optimize` checks it, so a point that breaks a constraint is an
      `OptimizerError` that names the optimizer and the point, and is never suggested.
    - **Valid values.** Every point is a point of the unit cube, snapped onto valid values
      (`SearchSpaceEncoder.snapColumns`), so that `SearchSpaceEncoder.decode` turns it into a
      legal parameterization. A search that relaxes the grids and the ordered choices snaps at
      the end, and what to do when the snapping breaks a constraint is its configuration.
    - **Fallbacks are configuration.** What to do when the search fails (how many random
      candidates to try, which roundings to examine) is a field of the schema with a
      documented default, and never a code path that is not in the configuration
      (specification 3.4, 5.8). A fallback that is taken logs a warning (specification 8).
    - **Pending points.** The acquisition was built with the pending points of the context,
      and a batch is built so that its points complement each other (FR10): each point that is
      chosen is made pending for the next one. An optimizer that does so does it through the
      acquisition (`set_X_pending`), which changes the acquisition it was handed, so the
      acquisition belongs to one call and must not be used for another. The tensors of the
      context are never modified. The engine's classes differ in what they accept (an analytic
      acquisition refuses `set_X_pending` altogether, and an acquisition that did not set one
      has no `X_pending` attribute), so the contract does not put the pending set back for the
      optimizer: that is why an optimizer says in its description what it does with them, and
      declares truthfully what it supports.
    - **Reproducibility.** It draws every random number from the generator of the context, and
      from nowhere else. The same configuration, context and generator seed give the same
      points (specification 3.7, 6). It has no side effect at import or registration time.
    - **Truthful tags.** It declares the features of a problem that it handles as `supports`
      (`space:categorical`, `space:conditional`, `constraints:linear`, `constraints:equality`,
      `constraints:nonlinear`) and what it asks of the acquisition as `needs`
      (`acquisition:differentiable` for a search that follows gradients), so that the
      compatibility check can refuse a problem that the optimizer cannot handle with a message
      that says so (specification 5.12).

    A subclass provides one thing: `maximize`, which searches for a given number of points.
    `optimize` is the one entry point, and it is not overridden: it settles how many points are
    asked for, so that every optimizer reads a count in the same way, and it checks what comes
    back, so that every optimizer is held to the same contract, as `AbstractDesign.propose`
    and `AbstractFitter.fit` do for their kinds.

    The registry entry's builder is `fromConfig`, as for every kind that makes an object from a
    validated configuration: it makes the optimizer object, which keeps its configuration. An
    optimizer is configured once and then optimizes as often as it is asked, each time from a
    context alone.

    The class is generic in the schema of its configuration, so that a subclass reads the
    fields of its own settings with their types::

        @registerOptimizer(
            "my_search_v1",
            config=MySearchConfig,
            description="A search that scores random feasible candidates.",
            supports=frozenset({"constraints:linear", "constraints:nonlinear"}),
        )
        class MySearch(AbstractOptimizer[MySearchConfig]):
            def maximize(self, context: OptimizerContext, n: int) -> Tensor:
                ...  # read self.config.<field> and the context, return n feasible points

    Args:
        config: The validated configuration of the optimizer, an instance of the schema it is
            registered with.

    Attributes:
        config: The configuration the optimizer was made with. It is a read-only attribute.
    """

    def __init__(self, config: ConfigT) -> None:
        """Keeps the validated configuration."""
        self._config = config

    @property
    def config(self) -> ConfigT:
        """The configuration this optimizer was made with (a stored value: cheap,
        snake_case).
        """
        return self._config

    @classmethod
    def fromConfig(cls, config: ConfigT) -> Self:
        """The builder of a registered optimizer: makes the optimizer object that a validated
        configuration describes.

        This is what the registry entry stores as its builder, so
        `resolveComponent(registry, {...})` followed by `entry.builder(config)` gives the
        optimizer.

        Args:
            config: The configuration, an instance of the schema that the optimizer is
                registered with.

        Returns:
            The optimizer, an instance of the class this is called on.
        """
        return cls(config)

    @abstractmethod
    def maximize(self, context: OptimizerContext, n: int) -> Tensor:
        """Searches for exactly `n` points that maximize the acquisition, with `n` at least 1.

        This is where an optimizer differs from another. Each point must satisfy the
        constraints of the context and be snapped onto valid values, a batch must be built so
        that its points complement each other, and every random number must come from
        `context.generator`. Do not call it directly: call `optimize`, which has settled what
        `n` is and checks what comes back.

        Args:
            context: The acquisition, the encoder, the constraints, the pending points and the
                generator.
            n: The number of points, one or more.

        Returns:
            A tensor of shape `(n, d)` of encoded points, `d` being the number of encoded
            columns of the encoder, of the dtype of the encoder, in the unit cube.

        Raises:
            RuntimeError: if the constraints leave no point to return.
        """

    def optimize(self, context: OptimizerContext, count: int) -> Tensor:
        """Searches for the encoded points that maximize the acquisition of the context.

        Args:
            context: The acquisition, the encoder, the constraints, the pending points and the
                generator.
            count: How many points to return: a batch of one or more, or zero, which is a
                count like another and gives no point.

        Returns:
            A tensor of shape `(count, d)` of encoded points: `d` is the number of encoded
            columns of the encoder. Every point is in the unit cube and satisfies the
            constraints.

        Raises:
            ConfigError: if `count` is negative, or is not a whole number.
            OptimizerError: if what `maximize` returned breaks the contract: it is not a tensor
                of shape `(count, d)` in the precision of the encoder, a value is not finite
                or lies outside the unit cube, or a point does not satisfy the constraints.
            RuntimeError: if the constraints leave no point to return.
        """
        component = f"acquisition_optimizer {self._config.type!r}"
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ConfigError(
                f"The number of points to optimize for must be a whole number of zero or "
                f"more; got {count!r}.",
                component=component,
                field_path="count",
                suggestion="ask for zero or more points",
            )
        encoder = context.encoder
        if count == 0:
            return torch.empty(0, encoder.n_columns, dtype=encoder.dtype)
        points = checkedPoints(
            "points", self.maximize(context, count), encoder, component=component
        )
        if points.shape[0] != count:
            raise OptimizerError(
                f"The optimizer returned {points.shape[0]} points, and {count} were asked "
                "for.",
                component=component,
                field_path="points",
                suggestion="return exactly the number of points that maximize receives",
            )
        feasible = context.constraints.isFeasible(points)
        if not bool(feasible.all()):
            first = int((~feasible).nonzero()[0])
            raise OptimizerError(
                f"The optimizer returned a point that breaks a constraint: point {first} of "
                f"{count} is infeasible.",
                component=component,
                field_path="points",
                suggestion="return only points that satisfy the constraints: try the "
                "neighbouring roundings, then fall back to the best of a pool of random "
                "feasible points (sampleFeasibleEncoded)",
            )
        return points
