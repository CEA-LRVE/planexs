"""Collects the opaque states of the components of a study, for the snapshot."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import JsonValue

from planexs.core.ConfigError import ConfigError
from planexs.persistence.dumpDocument import dumpDocument
from planexs.persistence.parseDocument import parseDocument
from planexs.policies.AbstractPolicy import AbstractPolicy


def exportComponentStates(
    components: Mapping[str, AbstractPolicy[Any]],
) -> dict[str, JsonValue]:
    """Asks each component for its state and files it under its path, which is what the
    `component_states` field of a snapshot holds (specification 5.9, 5.11; ADR-0014,
    decision 6).

    A state is opaque: nothing here reads what it says. A component whose export is an empty
    dictionary has nothing to keep and is left out, so a component without state stores
    nothing.

    What is kept must survive the document that stores it, so each state is checked here and
    not at a later save: a dictionary with text keys at every depth, holding only plain JSON
    data with finite numbers. What is returned is the state as a repository reads it back (a
    tuple has become a list) and shares nothing with the component.

    The components that have a state are the ones whose contract has the two operations, which
    today is the `policy` kind alone.

    Args:
        components: The components of the study that can hold a state, each under its dotted
            path, the same path that keys its random stream (`policy`).

    Returns:
        A new dictionary from path to state, with an entry for each component that has one, in
        the order of `components`. Empty when none has.

    Raises:
        ConfigError: if a component exports something that is not such a state. The message
            names the component and the path of the offending value.
    """
    states: dict[str, JsonValue] = {}
    for path, component in components.items():
        state: object = component.exportState()
        field_path = f"component_states.{path}"
        if not isinstance(state, dict):
            raise ConfigError(
                f"The {component.label} exported a {type(state).__name__} as its state, and a "
                "state is a dictionary.",
                component=component.label,
                field_path=field_path,
                suggestion="return a new dictionary from exportState, empty for no state",
            )
        if not state:
            continue
        states[path] = _asStored(state, path=path, label=component.label)
    return states


def _asStored(state: dict[Any, Any], *, path: str, label: str) -> JsonValue:
    """One state as the document of a snapshot would give it back.

    It goes through the writer and the reader that the repositories use, so that what the study
    holds and what a repository stores cannot differ.

    Args:
        state: A state that is a non-empty dictionary.
        path: The path of the component, for the error.
        label: Who the component is, for the error.

    Returns:
        A new plain copy of the state.

    Raises:
        ConfigError: if the state holds a number that is not finite, a value that is not plain
            data, or a key that is not text.
    """
    where = f"the state of the {label}"
    text = dumpDocument({"component_states": {path: state}}, where=where, component=label)
    # JSON writes a key such as 1 as the text "1" without complaint, so the component would be
    # given back other keys than it exported. The text was written, so the state has no cycle.
    _requireTextKeys(state, field_path=f"component_states.{path}", label=label)
    stored: JsonValue = parseDocument(text, where=where, component=label)["component_states"][
        path
    ]
    return stored


def _requireTextKeys(value: object, *, field_path: str, label: str) -> None:
    """Checks that every key of every dictionary inside a state is text.

    Args:
        value: A value of the state, which holds no cycle.
        field_path: The path of `value` in the document, for the error.
        label: Who exported the state, for the error.

    Raises:
        ConfigError: if a key is not text.
    """
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ConfigError(
                    f"The state of the {label} has the key {key!r}, and the keys of a JSON "
                    "object are text: it would be given back as another key.",
                    component=label,
                    field_path=field_path,
                    suggestion="use text keys, or export a list of pairs",
                )
            _requireTextKeys(item, field_path=f"{field_path}.{key}", label=label)
    elif isinstance(value, list | tuple):
        for position, item in enumerate(value):
            _requireTextKeys(item, field_path=f"{field_path}[{position}]", label=label)
