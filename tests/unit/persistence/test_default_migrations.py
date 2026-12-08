"""Unit tests for `defaultMigrations` (roadmap task P8-05, ADR-0014 decision 7): the migrations
that ship with planexs. The rule they check is the one that keeps a format change from shipping
without its migration: every version before the current one that is read has a step."""

from __future__ import annotations

from planexs.persistence.defaultMigrations import defaultMigrations
from planexs.persistence.formatVersion import CURRENT_FORMAT_VERSION
from planexs.persistence.MigrationRegistry import MigrationRegistry


class TestTheDefaultRegistry:
    def test_it_is_a_migration_registry_that_ends_at_the_current_format_version(self) -> None:
        registry = defaultMigrations()

        assert isinstance(registry, MigrationRegistry)
        assert registry.current == CURRENT_FORMAT_VERSION

    def test_it_is_the_same_registry_every_time(self) -> None:
        assert defaultMigrations() is defaultMigrations()

    def test_every_step_from_the_oldest_to_the_current_version_has_a_migration(self) -> None:
        # Raising `CURRENT_FORMAT_VERSION` without registering the step from the version
        # before leaves a gap, and this is the test that fails for it.
        registered = defaultMigrations().versions()

        if registered:
            assert registered == list(range(registered[0], CURRENT_FORMAT_VERSION))

    def test_no_step_reads_the_current_version_or_a_later_one(self) -> None:
        assert all(
            version < CURRENT_FORMAT_VERSION for version in defaultMigrations().versions()
        )
