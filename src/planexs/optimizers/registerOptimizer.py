"""The registration decorator of the `acquisition_optimizer` kind."""

from __future__ import annotations

from collections.abc import Callable
from operator import attrgetter
from typing import Any, TypeVar

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.registerComponentClass import registerComponentClass
from planexs.optimizers.AbstractOptimizer import AbstractOptimizer
from planexs.optimizers.optimizerRegistry import optimizerRegistry

OptimizerT = TypeVar("OptimizerT", bound=AbstractOptimizer[Any])


def registerOptimizer(
    name: str,
    *,
    config: type[ComponentConfig],
    description: str,
    needs: frozenset[str] = frozenset(),
    supports: frozenset[str] = frozenset(),
) -> Callable[[type[OptimizerT]], type[OptimizerT]]:
    """Registers an `AbstractOptimizer` subclass as an acquisition optimizer, under a
    permanent name.

    Used as a class decorator, at import time (specification 5.12)::

        @registerOptimizer(
            "botorch_relaxed_v1",
            config=BotorchRelaxedConfig,
            description="Gradient-based maximization on the relaxed encoding, then snapping.",
            needs=frozenset({"acquisition:differentiable"}),
            supports=frozenset({"constraints:linear", "constraints:nonlinear"}),
        )
        class BotorchRelaxedOptimizer(AbstractOptimizer[BotorchRelaxedConfig]):
            ...

    The registry entry holds the name, the configuration schema (the settings of the
    optimizer), the one-line description, the capability tags and the builder, which is the
    `fromConfig` of the class. The class is returned unchanged. The module that holds the
    decorated class must be imported by the `__init__` of its package, or the optimizer is
    silently unregistered (specification 5.12, 10.6).

    The `type` field of the schema must be pinned to the registered name
    (`Literal["botorch_relaxed_v1"] = "botorch_relaxed_v1"`), so that a configuration that says
    which optimizer it is can only be read by the schema of that optimizer.

    Needs and supports must be truthful (specification 10.6): an optimizer that supports a tag
    works with it, and one that does not declare it fails the compatibility check with a clear
    message. The tags it supports are the features of a problem that it handles
    (`space:categorical`, `space:conditional`, `constraints:linear`, `constraints:equality`,
    `constraints:nonlinear`), and the tags it needs are what it asks of the acquisition
    (`acquisition:differentiable` for a search that follows gradients, and no tag for one that
    only scores candidates). An optimizer that does not declare a feature is not offered a
    problem that has it.

    Args:
        name: The registered name: lowercase snake_case with an optional `_vN` suffix. It is
            permanent: a change that alters results gets a new name (specification 3.7).
        config: The configuration schema of the optimizer, a `ComponentConfig` whose `type`
            field defaults to `name`.
        description: One line saying what the optimizer is.
        needs: The capability tags that the optimizer needs some participant to support.
        supports: The capability tags that the optimizer supports.

    Returns:
        The decorator.

    Raises:
        RegistryError: when the decorator is applied, if the class is not an
            `AbstractOptimizer` subclass, the `type` field of the schema is not pinned to
            `name`, or the entry is refused by the registry (an invalid or already taken name,
            a tag that is not in the vocabulary). Nothing is registered then.
    """

    def decorate(cls: type[OptimizerT]) -> type[OptimizerT]:
        """Registers `cls` and returns it unchanged."""
        registerComponentClass(
            optimizerRegistry(),
            cls,
            base=AbstractOptimizer,
            name=name,
            config=config,
            description=description,
            needs=needs,
            supports=supports,
            builder_of=attrgetter("fromConfig"),
        )
        return cls

    return decorate
