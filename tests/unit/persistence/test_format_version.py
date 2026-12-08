"""Unit tests for `CURRENT_FORMAT_VERSION` (roadmap task P8-05, ADR-0014 decision 7)."""

from __future__ import annotations

from snapshot_cases import loadableSnapshot

from planexs.persistence.formatVersion import CURRENT_FORMAT_VERSION


class TestTheCurrentVersion:
    def test_it_is_a_positive_integer(self) -> None:
        assert isinstance(CURRENT_FORMAT_VERSION, int)
        assert not isinstance(CURRENT_FORMAT_VERSION, bool)
        assert CURRENT_FORMAT_VERSION >= 1

    def test_a_snapshot_built_with_it_is_valid_and_keeps_it_through_a_dump(self) -> None:
        snapshot = loadableSnapshot(format_version=CURRENT_FORMAT_VERSION)

        assert snapshot.model_dump(mode="json")["format_version"] == CURRENT_FORMAT_VERSION
