"""Resolves the repository that a caller gave a study to save to or load from."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.repositoryRegistry import repositoryRegistry
from planexs.study.resolveGivenComponent import resolveGivenComponent


def resolveRepository(
    given: AbstractRepository[Any] | Mapping[str, Any] | ComponentConfig,
) -> AbstractRepository[Any]:
    """Makes the repository that a caller gave a study (specification 3.3, 5.11, 5.12).

    A repository is a registered component, selected by configuration like every other
    choice, so the study asks for one and never picks a medium on its own: there is no default
    medium and a path is not a repository. It is given as a repository object that exists
    already, as a mapping whose `type` is the registered name of a repository, as a
    configuration file gives it (`{"type": "json_v1", "path": "study.json"}`), or as a
    configuration object that was validated earlier. The mapping and the configuration are
    resolved as `resolveGivenComponent` resolves any component, so a mistake is reported with
    the path of its field (`repository.path`).

    Args:
        given: The repository, or the configuration of one.

    Returns:
        The repository. A repository object is returned as it is.

    Raises:
        ConfigError: if `given` is a path, which names a place and no medium, or anything
            that is neither a repository nor a configuration, or if the configuration names
            no registered repository or does not validate.
    """
    if isinstance(given, AbstractRepository):
        return given
    if isinstance(given, str | os.PathLike):
        raise ConfigError(
            f"A repository is a registered component, and {str(given)!r} is a path, which "
            "names a place and no medium: the study does not pick one for it.",
            component="study",
            field_path="repository",
            suggestion="name the medium, for example "
            f"{{'type': 'json_v1', 'path': {str(given)!r}}}",
        )
    resolved = resolveGivenComponent(repositoryRegistry(), given, path="repository")
    repository: AbstractRepository[Any] = resolved.entry.builder(resolved.config)
    return repository
