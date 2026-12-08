"""The migrations of the snapshot format, and what loading does with a document's version."""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping
from typing import Any

from planexs.core.ConfigError import ConfigError
from planexs.core.RegistryError import RegistryError
from planexs.persistence.Migration import Migration

logger = logging.getLogger(__name__)

#: The keys that a snapshot of planexs 0.1.0 has and a current one does not. A 0.1.0 document
#: has no `format_version`, so these are how it is told from a damaged current one.
_LEGACY_KEYS = ("search_space", "backend_state")


class MigrationRegistry:
    """The migrations that bring an older snapshot document to the current format, and the
    rule that decides what is done with a document of a given version (specification 5.11;
    ADR-0014 decision 7).

    There is one migration for each step from a version N to N + 1, registered under N, and a
    document is brought to the current version by applying them in sequence, from its own
    version up. The document is plain data and is migrated before it is validated, in memory:
    the stored document is not rewritten, and the next save writes the current version.

    What `migrate` does with a document, by its `format_version`:

    - **The current version:** nothing. It is returned as it is (a new dictionary over the
      same values).
    - **An older version that has its migrations:** the steps are applied in order, each one
      on the result of the one before.
    - **An older version than the oldest that is registered:** refused. A format that this
      release no longer migrates is not guessed at.
    - **A newer version than the current:** refused, with both versions named. A document that
      a later release wrote may hold what this one cannot interpret, and reading it as if it
      were current could silently drop part of the study.
    - **No `format_version`:** refused, by the schema, like any missing field. When the
      document holds the keys of a planexs 0.1.0 snapshot, the error says so, and that those
      are not read (specification 11, D-2).
    - **A version that is not an integer:** left to the schema, which says what is wrong with
      the field and where.

    A registry holds the current version because the rule needs it. The process-wide one is
    `defaultMigrations()`, and it holds the migrations that ship with planexs. A new format
    version is added by raising `CURRENT_FORMAT_VERSION` and registering the migration from the
    version before, in the same change; a test checks that the chain has no gap.

    Args:
        current: The version that a migrated document ends at.
    """

    def __init__(self, *, current: int) -> None:
        """Creates a registry with no migration."""
        self._current = current
        self._migrations: dict[int, Migration] = {}

    @property
    def current(self) -> int:
        """The format version that a migrated document ends at."""
        return self._current

    def versions(self) -> list[int]:
        """The versions that have a migration, from the oldest.

        Returns:
            The `from_version` of every registered migration, in increasing order.
        """
        return sorted(self._migrations)

    def register(self, migration: Migration) -> None:
        """Registers the migration from a version to the next.

        Args:
            migration: The step. Its `from_version` is below the current version and has no
                migration yet.

        Raises:
            RegistryError: if the version is not a non-negative integer below the current
                version, if the step has no description, or if the version already has a
                migration. A migration is part of the format, so one that is registered is not
                replaced.
        """
        version = migration.from_version
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise RegistryError(
                f"A migration is registered under the format version it reads, which is a "
                f"non-negative integer; got {version!r}.",
                component="migration",
            )
        if version >= self._current:
            raise RegistryError(
                f"Cannot register a migration from format version {version}: the current "
                f"version is {self._current}, and a migration leads to the next version, so "
                f"it can read {self._current - 1} at most.",
                component="migration",
                suggestion="raise the current format version together with the migration",
            )
        if not migration.description.strip():
            raise RegistryError(
                f"The migration from format version {version} has no description.",
                component="migration",
                suggestion="say in one sentence what the step changes: the message of a step "
                "that fails quotes it",
            )
        if version in self._migrations:
            raise RegistryError(
                f"A migration from format version {version} is already registered "
                f"({self._migrations[version].description!r}).",
                component="migration",
                suggestion="a migration is part of the format and is not replaced: write "
                "the change as a step from the next version instead",
            )
        self._migrations[version] = migration

    def migrate(self, document: Mapping[str, Any], *, where: str) -> dict[str, Any]:
        """Brings a document, as plain data, to the current format version.

        The document that is given is never changed: a document that needs migrating is copied
        whole before the first step, and one that does not comes back as a new dictionary over
        the same values, which nothing in loading changes.

        Args:
            document: The JSON form of a snapshot, as a repository read it.
            where: What the document was read from, for the messages, for example
                `snapshot file 'study.json'`.

        Returns:
            The document at the current version. A document whose `format_version` is missing
            or is not an integer comes back as it is, for the schema to report.

        Raises:
            ConfigError: if the document is of a newer version than the current, of an older
                one than any that is migrated, a planexs 0.1.0 snapshot, or if a step cannot
                migrate it.
        """
        if "format_version" not in document:
            self._refuseLegacy(document, where)
            return dict(document)
        version = document["format_version"]
        if isinstance(version, bool) or not isinstance(version, int):
            return dict(document)
        if version > self._current:
            raise ConfigError(
                f"Cannot load {where}: it has format version {version}, and this version of "
                f"planexs reads format versions up to {self._current}.",
                field_path="format_version",
                suggestion="use a newer version of planexs, one that reads this format",
            )
        oldest = min(self._migrations, default=self._current)
        if version < oldest:
            raise ConfigError(
                f"Cannot load {where}: it has format version {version}, older than the oldest "
                f"that this version of planexs reads ({oldest}).",
                field_path="format_version",
                suggestion="use the version of planexs that saved it, or an older one that "
                "reads this format",
            )
        if version == self._current:
            return dict(document)
        migrated = copy.deepcopy(dict(document))
        for step in range(version, self._current):
            migrated = self._applyStep(step, migrated, version=version, where=where)
        logger.info(
            "Migrated %s from format version %d to %d in memory; the stored document is not "
            "changed.",
            where,
            version,
            self._current,
        )
        return migrated

    def _refuseLegacy(self, document: Mapping[str, Any], where: str) -> None:
        """Raises the error for a snapshot of planexs 0.1.0, which has no format version.

        Args:
            document: A document with no `format_version`.
            where: What it was read from.

        Raises:
            ConfigError: if the document holds the keys of a 0.1.0 snapshot. Nothing is raised
                for any other document, which the schema reports.
        """
        found = [key for key in _LEGACY_KEYS if key in document]
        if found:
            raise ConfigError(
                f"Cannot load {where}: it is a snapshot of planexs 0.1.0, which this version "
                f"does not read (it has no format_version and holds "
                f"{', '.join(repr(key) for key in found)}).",
                suggestion="build a new study and attach the observations of the old one",
            )

    def _applyStep(
        self, step: int, document: dict[str, Any], *, version: int, where: str
    ) -> dict[str, Any]:
        """Applies the migration from one version to the next, and sets the new version.

        Args:
            step: The version that the document has now.
            document: The document at `step`, which the step may change.
            version: The version that the document had when loading began, for the message.
            where: What the document was read from.

        Returns:
            The document at `step + 1`.

        Raises:
            ConfigError: if there is no migration from `step`, or the migration cannot read the
                document.
            TypeError: if the migration does not return a dictionary, which is a defect of the
                migration.
        """
        migration = self._migrations.get(step)
        if migration is None:
            raise ConfigError(
                f"Cannot load {where}: this version of planexs has no migration from format "
                f"version {step} to {step + 1}, so it cannot bring format version {version} "
                f"to {self._current}.",
                field_path="format_version",
                suggestion="this is a defect of this version of planexs: report it",
            )
        try:
            result = migration.apply(document)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
            raise ConfigError(
                f"Cannot load {where}: migrating it from format version {step} to "
                f"{step + 1} failed ({migration.description}): "
                f"{type(error).__name__}: {error}.",
                suggestion="the document may be damaged or edited by hand: restore it from a "
                "copy, and if planexs wrote it as it is, report this",
            ) from error
        if not isinstance(result, dict):
            raise TypeError(
                f"The migration from format version {step} ({migration.description}) must "
                f"return a dictionary, not {type(result).__name__}."
            )
        result["format_version"] = step + 1
        return result
