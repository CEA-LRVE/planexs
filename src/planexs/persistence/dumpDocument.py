"""Writes a snapshot document as JSON text, for the repositories that store text."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from planexs.core.ConfigError import ConfigError


def dumpDocument(document: Mapping[str, Any], *, where: str, component: str) -> str:
    """Writes a snapshot document as pretty-printed JSON text (ADR-0014, decision 9).

    The text is indented by two spaces, keeps the keys in the order of the document, writes
    non-ASCII characters as they are (the file is UTF-8) and ends with a newline. It is always
    valid JSON: a number that JSON cannot hold (not a number, or infinity) is refused here, at
    the save, and never written as the `NaN` or `Infinity` that Python's `json` would write by
    default and that other readers refuse. An integer of any size is written exactly, which a
    128-bit seed entropy needs.

    Args:
        document: The document, as `Snapshot.model_dump(mode="json")` gives it: plain values
            only (mappings with text keys, lists, text, numbers, booleans and `None`).
        where: What is being written, for the error, for example `snapshot file 'study.json'`.
        component: The repository that is writing, for the error, for example
            `repository 'json_v1'`.

    Returns:
        The text.

    Raises:
        ConfigError: if the document holds a number that JSON cannot hold (the message gives
            where) or a value that is not plain data.
    """
    try:
        text = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False)
    except ValueError as error:
        place = _nonFinitePath(document, "")
        reason = (
            f"{place} is not a finite number, and JSON cannot hold it"
            if place is not None
            else str(error)
        )
        raise ConfigError(
            f"Cannot write {where}: {reason}.",
            component=component,
            field_path=place or None,
            suggestion="a snapshot holds finite numbers only; find where the value is made",
        ) from error
    except TypeError as error:
        raise ConfigError(
            f"Cannot write {where}: the document holds a value that is not plain data "
            f"({error}).",
            component=component,
        ) from error
    return text + "\n"


def _nonFinitePath(value: object, path: str, ancestors: tuple[int, ...] = ()) -> str | None:
    """The path of the first number in `value` that is not finite, or `None` if all are.

    Args:
        value: A plain value.
        path: The path of `value`, written as a field path: `trials[3].outcomes.cost`.
        ancestors: The identity of each container that `value` is inside, so that a document
            that holds itself is not walked for ever.

    Returns:
        The path, or `None`.
    """
    if isinstance(value, float):
        return None if math.isfinite(value) else path
    if not isinstance(value, Mapping | list | tuple) or id(value) in ancestors:
        return None
    inside = (*ancestors, id(value))
    if isinstance(value, Mapping):
        for key, item in value.items():
            found = _nonFinitePath(item, f"{path}.{key}" if path else str(key), inside)
            if found is not None:
                return found
    else:
        for position, item in enumerate(value):
            found = _nonFinitePath(item, f"{path}[{position}]", inside)
            if found is not None:
                return found
    return None
