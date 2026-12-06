"""The registration decorator of the `stopping` kind."""

from __future__ import annotations

from collections.abc import Callable
from operator import attrgetter
from typing import Any, TypeVar

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.registerComponentClass import registerComponentClass
from planexs.stopping.AbstractStoppingCriterion import AbstractStoppingCriterion
from planexs.stopping.stoppingRegistry import stoppingRegistry

CriterionT = TypeVar("CriterionT", bound=AbstractStoppingCriterion[Any])


def registerStopping(
    name: str,
    *,
    config: type[ComponentConfig],
    description: str,
    needs: frozenset[str] = frozenset(),
    supports: frozenset[str] = frozenset(),
) -> Callable[[type[CriterionT]], type[CriterionT]]:
    """Registers an `AbstractStoppingCriterion` subclass as a stopping criterion type, under a
    permanent name.

    Used as a class decorator, at import time (specification 5.12)::

        @registerStopping(
            "max_trials_v1",
            config=MaxTrialsConfig,
            description="Stop when the completed trials reach a configured count.",
        )
        class MaxTrials(AbstractStoppingCriterion[MaxTrialsConfig]):
            ...

    The registry entry holds the name, the configuration schema, the one-line description, the
    capability tags and the builder, which is the `fromConfig` of the class: it takes the
    validated configuration and, by keyword, the problem, the goal and the runtime settings of
    the study. The class is returned unchanged. The module that holds the decorated class must
    be imported by the `__init__` of its package, or the criterion is silently unregistered
    (specification 5.12, 10.6).

    The `type` field of the schema must be pinned to the registered name
    (`Literal["max_trials_v1"] = "max_trials_v1"`), so that a configuration that says which
    criterion it is can only be read by the schema of that criterion.

    The tags declared here describe the criterion *type*: what any configuration of it can
    state. A criterion narrows them to its own configuration through its `needs` and
    `supports` properties (see `AbstractStoppingCriterion`). Declarations must be truthful
    (specification 10.6): a criterion that reads a level-set estimate says so, and a test
    checks each tag.

    Args:
        name: The registered name: lowercase snake_case with an optional `_vN` suffix. It is
            permanent: a change that alters results gets a new name (specification 3.7).
        config: The configuration schema of the criterion, a `ComponentConfig` whose `type`
            field defaults to `name`.
        description: One line saying when the criterion stops.
        needs: The capability tags that some configuration of the criterion needs some
            participant to support.
        supports: The capability tags that some configuration of the criterion supports.

    Returns:
        The decorator.

    Raises:
        RegistryError: when the decorator is applied, if the class is not an
            `AbstractStoppingCriterion` subclass, the `type` field of the schema is not pinned
            to `name`, or the entry is refused by the registry (an invalid or already taken
            name, a tag that is not in the vocabulary). Nothing is registered then.
    """

    def decorate(cls: type[CriterionT]) -> type[CriterionT]:
        """Registers `cls` and returns it unchanged."""
        registerComponentClass(
            stoppingRegistry(),
            cls,
            base=AbstractStoppingCriterion,
            name=name,
            config=config,
            description=description,
            needs=needs,
            supports=supports,
            builder_of=attrgetter("fromConfig"),
        )
        return cls

    return decorate
