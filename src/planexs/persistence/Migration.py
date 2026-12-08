"""One step of migration: a document of one format version, rewritten as the next."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Migration:
    """The rewrite of a snapshot document from format version N to N + 1 (ADR-0014 decision 7).

    A migration deals in plain data, the JSON form of the document as a repository reads it,
    and not in the `Snapshot` model: the model describes the current layout only, so it cannot
    read the document that a migration has not yet made current. It runs before the document is
    validated, and it never touches the stored copy, because loading does not rewrite the
    medium and the next save writes the current version.

    Attributes:
        from_version: The format version of the document that `apply` accepts. The document
            that it returns has the next one.
        apply: Takes the document at `from_version` and returns it at `from_version + 1`. It
            may change the dictionary that it is given and return it, or build a new one: the
            registry hands it a copy. It does not set `format_version`, which the registry sets
            after each step, so that a step cannot forget it or set it wrongly. When the
            document is not what the step expects (a key that is missing, a value of the wrong
            type), it lets the `KeyError`, `TypeError`, `ValueError`, `AttributeError` or
            `IndexError` that it meets rise: the registry reports it as a document that cannot
            be loaded, with the step named.
        description: One sentence on what the step changes, written for a person who reads a
            message or a log. It is part of the error when the step fails.
    """

    from_version: int
    apply: Callable[[dict[str, Any]], dict[str, Any]]
    description: str
