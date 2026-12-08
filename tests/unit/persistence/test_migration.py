"""Unit tests for `Migration` (roadmap task P8-05, ADR-0014 decision 7): one step of the
rewrite of a snapshot document from a format version to the next."""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from planexs.persistence.Migration import Migration


def identity(document: dict[str, Any]) -> dict[str, Any]:
    return document


class TestAStep:
    def test_it_holds_the_version_it_reads_the_function_and_the_description(self) -> None:
        step = Migration(from_version=3, apply=identity, description="Renames a key.")

        assert (step.from_version, step.apply, step.description) == (
            3,
            identity,
            "Renames a key.",
        )

    def test_it_is_immutable(self) -> None:
        step = Migration(from_version=3, apply=identity, description="Renames a key.")

        with pytest.raises(dataclasses.FrozenInstanceError):
            step.from_version = 4  # type: ignore[misc]

    def test_two_steps_with_the_same_parts_are_equal(self) -> None:
        assert Migration(1, identity, "Same.") == Migration(1, identity, "Same.")

    def test_it_is_applied_by_calling_the_function_on_a_document(self) -> None:
        step = Migration(
            from_version=1,
            apply=lambda document: {**document, "added": True},
            description="Adds a key.",
        )

        assert step.apply({"a": 1}) == {"a": 1, "added": True}
