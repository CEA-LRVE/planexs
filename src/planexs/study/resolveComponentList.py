"""Resolves a list of component configurations against the registry of their kind."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.ConfigError import ConfigError
from planexs.core.Registry import Registry
from planexs.core.ResolvedComponent import ResolvedComponent
from planexs.study.resolveGivenComponent import resolveGivenComponent


def resolveComponentList(
    registry: Registry[ComponentEntry],
    given: Sequence[Mapping[str, Any] | ComponentConfig],
    *,
    field: str,
) -> tuple[ResolvedComponent[ComponentEntry], ...]:
    """Resolves the components that a study is configured with, one list at a time: its
    analyses, or its stopping criteria (specification 5.10, 5.12, FR18).

    Each item is resolved by `resolveGivenComponent`: a mapping whose `type` is the registered
    name of a component of the kind, as a configuration file gives it, or a configuration
    object that was validated earlier.

    A mistake is reported with the position of the item in the list in front of the path of
    the field, so that a study configuration with two criteria says which one is wrong
    (`stopping[1].n_trials`).

    Args:
        registry: The registry of the kind of component the list holds.
        given: The configurations, in the order they are to be kept. An empty sequence is a
            list of nothing, and is allowed.
        field: The name of the study setting that holds the list, which is the start of the
            path of an error: `analyses` or `stopping`.

    Returns:
        The resolved components, in the order given: each the registry entry whose builder
        makes the component and its validated configuration.

    Raises:
        ConfigError: if `given` is not a list of mappings and configurations (a single
            mapping or a string is refused, so that a forgotten list is not read as a list of
            keys), or an item names no registered component or does not validate. The error
            carries the path of the field, starting with `field` and the position of the item.
    """
    if isinstance(given, str | bytes | Mapping) or not isinstance(given, Sequence):
        raise ConfigError(
            f"The {field} of a study must be a list of configurations, each a mapping with a "
            f"'type', but got {type(given).__name__}.",
            component="study",
            field_path=field,
            suggestion=f"write the {field} as a list of mappings, each with a 'type'",
        )
    return tuple(
        resolveGivenComponent(registry, item, path=f"{field}[{position}]")
        for position, item in enumerate(given)
    )
