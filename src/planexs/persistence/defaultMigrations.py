"""The migrations that ship with planexs."""

from __future__ import annotations

from planexs.persistence.formatVersion import CURRENT_FORMAT_VERSION
from planexs.persistence.MigrationRegistry import MigrationRegistry

_DEFAULT = MigrationRegistry(current=CURRENT_FORMAT_VERSION)


def defaultMigrations() -> MigrationRegistry:
    """The registry of the migrations of the snapshot format that this release carries.

    There is no migration yet: the format is at its first version. The first one is registered
    here, in the change that raises `CURRENT_FORMAT_VERSION` to 2, as a step from version 1.

    Returns:
        The process-wide registry, which every repository uses on load.
    """
    return _DEFAULT
