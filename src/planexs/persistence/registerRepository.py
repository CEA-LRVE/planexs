"""The registration decorator of the `repository` kind."""

from __future__ import annotations

from collections.abc import Callable
from operator import attrgetter
from typing import Any, TypeVar

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.registerComponentClass import registerComponentClass
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.repositoryRegistry import repositoryRegistry

RepositoryT = TypeVar("RepositoryT", bound=AbstractRepository[Any])


def registerRepository(
    name: str,
    *,
    config: type[ComponentConfig],
    description: str,
    needs: frozenset[str] = frozenset(),
    supports: frozenset[str] = frozenset(),
) -> Callable[[type[RepositoryT]], type[RepositoryT]]:
    """Registers an `AbstractRepository` subclass as a repository, under a permanent name.

    Used as a class decorator, at import time (specification 5.12)::

        @registerRepository(
            "json_v1",
            config=JsonRepositoryConfig,
            description="One pretty-printed UTF-8 JSON file, replaced atomically.",
        )
        class JsonRepository(AbstractRepository[JsonRepositoryConfig]):
            ...

    The registry entry holds the name, the configuration schema (the settings of the
    repository), the one-line description, the capability tags and the builder, which is the
    `fromConfig` of the class. The class is returned unchanged. The module that holds the
    decorated class must be imported by the `__init__` of its package, or the repository is
    silently unregistered (specification 5.12, 10.6).

    The `type` field of the schema must be pinned to the registered name
    (`Literal["json_v1"] = "json_v1"`), so that a configuration that says which repository it
    is can only be read by the schema of that repository.

    A repository stores a document and has no part in what the study computes, so it needs
    nothing from a study and supports nothing for it. `needs` and `supports` exist for a
    repository that does need something. They must be truthful (specification 10.6).

    Args:
        name: The registered name: lowercase snake_case with an optional `_vN` suffix. It is
            permanent: a change that alters what is stored gets a new name (specification
            3.7).
        config: The configuration schema of the repository, a `ComponentConfig` whose `type`
            field defaults to `name`.
        description: One line saying what the repository is.
        needs: The capability tags that the repository needs some participant to support.
        supports: The capability tags that the repository supports.

    Returns:
        The decorator.

    Raises:
        RegistryError: when the decorator is applied, if the class is not an
            `AbstractRepository` subclass, the `type` field of the schema is not pinned to
            `name`, or the entry is refused by the registry (an invalid or already taken name,
            a tag that is not in the vocabulary). Nothing is registered then.
    """

    def decorate(cls: type[RepositoryT]) -> type[RepositoryT]:
        """Registers `cls` and returns it unchanged."""
        registerComponentClass(
            repositoryRegistry(),
            cls,
            base=AbstractRepository,
            name=name,
            config=config,
            description=description,
            needs=needs,
            supports=supports,
            builder_of=attrgetter("fromConfig"),
        )
        return cls

    return decorate
