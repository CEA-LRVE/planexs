"""Gives the opaque states of a snapshot back to the components of a study."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from pydantic import JsonValue

from planexs.core.ConfigError import ConfigError
from planexs.policies.AbstractPolicy import AbstractPolicy


def importComponentStates(
    components: Mapping[str, AbstractPolicy[Any]], states: Mapping[str, JsonValue]
) -> None:
    """Gives each state of a snapshot back to the component at its path (specification 5.9,
    5.11; ADR-0014 decision 6).

    It is the reverse of `exportComponentStates`, for components that were just built. A
    component with no entry in `states` exported nothing and is not called: it stays as it was
    built. The others are given their state through their own `importState`, which validates
    it, as a copy, so that what a component does with it does not change the document.

    Every path and the shape of every state are checked before the first component is given
    anything, so a document that is refused here changes none of them. A path that names no
    component is an error and is never skipped: a state that is silently dropped would give a
    study that no longer continues as the saved one would have.

    Args:
        components: The components of the study that can hold a state, each under its dotted
            path.
        states: The states by path, as the `component_states` field of a snapshot holds them.

    Raises:
        ConfigError: if `states` is not a mapping, a path names no component, the state at a
            path is not a mapping, or a component refuses its state. The message names the
            path.
    """
    if not isinstance(states, Mapping):
        raise ConfigError(
            f"The component states must be a mapping from path to state, but got "
            f"{type(states).__name__}.",
            component="study",
            field_path="component_states",
            suggestion="give the component_states of a snapshot",
        )
    unknown = [path for path in states if path not in components]
    if unknown:
        raise ConfigError(
            f"The component states name {', '.join(map(repr, unknown))}, but no component of "
            f"the study is at such a path. Its paths are {', '.join(map(repr, components))}.",
            component="study",
            field_path=f"component_states.{unknown[0]}",
            suggestion="load the document into a study built from the same document, and do "
            "not edit the paths: a state is never dropped",
        )
    checked: dict[str, dict[str, JsonValue]] = {}
    for path, state in states.items():
        if not isinstance(state, Mapping):
            raise ConfigError(
                f"The state at {path!r} is a {type(state).__name__}, and a component is given "
                "back the dictionary that it exported.",
                component=components[path].label,
                field_path=f"component_states.{path}",
                suggestion="restore the document: its component states are not edited by hand",
            )
        checked[path] = dict(state)
    for path, component in components.items():
        if path in checked:
            component.importState(copy.deepcopy(checked[path]))
