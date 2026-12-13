"""Resolves one component configuration that a caller gave a study."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.ConfigError import ConfigError
from planexs.core.Registry import Registry
from planexs.core.resolveComponent import resolveComponent
from planexs.core.ResolvedComponent import ResolvedComponent
from planexs.core.toResolvedConfig import toResolvedConfig


def resolveGivenComponent(
    registry: Registry[ComponentEntry],
    given: Mapping[str, Any] | ComponentConfig,
    *,
    path: str,
) -> ResolvedComponent[ComponentEntry]:
    """Resolves one component that a caller gave a study, and names where it came from if it
    is wrong (specification 5.12, FR18).

    The configuration is a mapping whose `type` is the registered name of a component of the
    kind, as a configuration file gives it, or a configuration object that was validated
    earlier. Either way it is resolved as `resolveComponent` does: the entry is looked up by
    name, every field is validated, every default is filled in, and a component nested in it is
    resolved in turn. A configuration object is written out in full and validated again, so a
    field that was changed on it after it was built is checked, and the argument is never
    modified.

    A mistake is reported with `path` in front of the path of the field, so that the caller
    learns which of the things it gave is wrong (`stopping[1].n_trials`, `analysis.type`).

    Args:
        registry: The registry of the kind of component that is expected.
        given: The configuration.
        path: Where the configuration came from, as the start of the path of an error: the
            name of the argument, or of the list and the position in it.

    Returns:
        The registry entry whose builder makes the component, and its validated configuration.

    Raises:
        ConfigError: if `given` is neither a mapping nor a configuration, names no registered
            component of the kind, or does not validate. The error carries the path.
    """
    if isinstance(given, ComponentConfig):
        data: Mapping[str, Any] = toResolvedConfig(given)
    elif isinstance(given, Mapping):
        data = given
    else:
        raise ConfigError(
            f"{path} of a study must be a mapping with a 'type' or a validated "
            f"configuration, but got {type(given).__name__}.",
            component="study",
            field_path=path,
            suggestion=f"give {path} as a mapping such as {{'type': 'a_registered_name'}}",
        )
    try:
        return resolveComponent(registry, data)
    except ConfigError as error:
        inner = error.field_path
        raise ConfigError(
            error.message,
            component=error.component,
            field_path=path if inner is None else f"{path}.{inner}",
            suggestion=error.suggestion,
        ) from error
