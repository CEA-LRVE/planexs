"""The installed version of a package, as a snapshot records and compares it."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

#: What a snapshot records for a package that is not installed, in place of a version. It is
#: part of the format (ADR-0014 decision 4): a document written with it is read with it.
NOT_INSTALLED = "not installed"


def installedVersion(package: str) -> str:
    """The version of a package that is installed in this environment.

    The one place that asks the environment for a version, so that what a snapshot records
    when it is created and what it is compared with when it is loaded are read the same way
    (ADR-0014 decision 4).

    Args:
        package: The name of the distribution, as `pip` knows it (`ax-platform`, and not the
            name of the module that it provides). Any text is accepted, since a document read
            from a file may hold one: a name that no distribution has is a package that is
            not installed.

    Returns:
        The installed version string, or `NOT_INSTALLED` when the package is absent, or its
        name is not one that a distribution can have.
    """
    try:
        return version(package)
    except (PackageNotFoundError, ValueError):
        return NOT_INSTALLED
