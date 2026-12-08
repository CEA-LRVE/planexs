"""Compares the environment that created a study with the one it is loaded in."""

from __future__ import annotations

import logging

from planexs.persistence.EnvironmentDifference import EnvironmentDifference
from planexs.persistence.installedVersion import installedVersion
from planexs.persistence.Snapshot import Snapshot

logger = logging.getLogger(__name__)


def checkEnvironment(snapshot: Snapshot) -> tuple[EnvironmentDifference, ...]:
    """Compares the versions a snapshot was created with to the installed ones.

    The versions that are compared are those the document records: every package of its
    reproducibility record (`planexs` among them) and every plugin distribution that the
    manifest names with a version. A package that the record does not mention is not compared,
    since nothing was recorded about it. The comparison is of the version strings, and a
    package that is absent is `"not installed"` on either side (ADR-0014 decision 4).

    Each difference is logged at `WARNING`, once, by the logger of this module, and is returned
    as data. Nothing is raised: a difference is reported and never fatal, because an
    environment change is often harmless, and a study that is continued in another
    environment is the user's decision to make.

    Args:
        snapshot: The validated snapshot that was loaded.

    Returns:
        The differences, in the order of the record (its packages first, then the plugins in
        the order of the manifest, each distribution once). Empty when the environment is the
        same.
    """
    record = snapshot.reproducibility
    saved: dict[str, str] = {**record.library_versions, "planexs": record.planexs_version}
    for entry in snapshot.manifest:
        origin = entry.plugin
        if (
            origin is not None
            and origin.distribution is not None
            and origin.version is not None
        ):
            saved.setdefault(origin.distribution, origin.version)

    differences: list[EnvironmentDifference] = []
    for package, version in saved.items():
        installed = installedVersion(package)
        if installed != version:
            difference = EnvironmentDifference(
                package=package, saved=version, installed=installed
            )
            logger.warning("%s.", difference.describe())
            differences.append(difference)
    return tuple(differences)
