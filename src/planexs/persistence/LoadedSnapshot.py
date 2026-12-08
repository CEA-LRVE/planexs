"""A snapshot that was loaded, with what the load found out about the environment."""

from __future__ import annotations

from dataclasses import dataclass

from planexs.persistence.EnvironmentDifference import EnvironmentDifference
from planexs.persistence.Snapshot import Snapshot


@dataclass(frozen=True)
class LoadedSnapshot:
    """What `AbstractRepository.loadWithReport` returns: the snapshot and the report on it.

    The snapshot is what was stored. The report is what loading it found out and could not
    say by failing: a version of a library or of a plugin that is not the one the study was
    created with (specification 5.11, ADR-0014 decision 4). Each difference was also logged at
    `WARNING` when the snapshot was loaded.

    Args:
        snapshot: The validated snapshot.
        environment_differences: The packages whose installed version differs from the one the
            study was created with, as `EnvironmentDifference` objects. Empty when the
            environment is the same.

    Attributes:
        snapshot: The validated snapshot.
        environment_differences: The differences, as a tuple.
    """

    snapshot: Snapshot
    environment_differences: tuple[EnvironmentDifference, ...]
