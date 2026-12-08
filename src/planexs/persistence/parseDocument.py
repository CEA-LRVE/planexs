"""Reads a snapshot document from JSON text, for the repositories that store text."""

from __future__ import annotations

import json
from typing import Any

from planexs.core.ConfigError import ConfigError


def parseDocument(text: str, *, where: str, component: str) -> dict[str, Any]:
    """Reads a snapshot document from JSON text, and only plain data (ADR-0014, decision 9).

    The text is read with a JSON parser and nothing else: there is no pickle, no `eval` and no
    lookup of a class by path, so reading a file never runs code from it. Three things that
    Python's `json` accepts by default are refused, because each one would silently change
    what the document says:

    - a key written twice in one object, which would drop one of the two values (the loader of
      configuration files refuses it too);
    - the constants `NaN`, `Infinity` and `-Infinity`, which are not JSON;
    - a top-level value that is not an object.

    Whether the object is a valid snapshot is not decided here: that is the schema's job.

    Args:
        text: The JSON text.
        where: What is being read, for the error, for example `snapshot file 'study.json'`.
        component: The repository that is reading, for the error, for example
            `repository 'json_v1'`.

    Returns:
        The top-level object of the text.

    Raises:
        ConfigError: if the text is not valid JSON (the message gives the line and column
            when the parser does), repeats a key, holds `NaN` or an infinity, is nested too
            deeply for the parser, or is not an object.
    """

    def fail(problem: str, suggestion: str | None = None) -> ConfigError:
        """The error for a text that cannot be read as a document."""
        return ConfigError(
            f"Cannot read {where}: {problem}.", component=component, suggestion=suggestion
        )

    def rejectDuplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        """Builds an object from its key and value pairs, as `json` does by default."""
        entries: dict[str, Any] = {}
        for key, value in pairs:
            if key in entries:
                raise fail(
                    f"the key {key!r} is written twice in one object",
                    "keep one of the two values: the file may have been edited by hand or "
                    "merged badly",
                )
            entries[key] = value
        return entries

    def rejectConstant(name: str) -> object:
        """Refuses `NaN`, `Infinity` and `-Infinity`."""
        raise fail(f"it holds {name}, which is not valid JSON")

    try:
        value = json.loads(
            text, object_pairs_hook=rejectDuplicates, parse_constant=rejectConstant
        )
    except json.JSONDecodeError as error:
        raise fail(
            f"it is not valid JSON ({error.msg}, line {error.lineno}, column {error.colno})",
            "the file may be truncated or edited by hand; restore it from a backup",
        ) from error
    except (ValueError, RecursionError) as error:
        # An integer with too many digits for the parser, or nesting too deep for it.
        raise fail(f"it cannot be parsed ({error})") from error
    if not isinstance(value, dict):
        raise fail(f"it holds a JSON {_describe(value)}, and a snapshot is an object")
    return value


def _describe(value: object) -> str:
    """The name of a JSON value's type, as a reader of JSON says it."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, str):
        return "string"
    return "array"
