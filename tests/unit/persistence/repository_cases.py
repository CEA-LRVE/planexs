"""The two repositories of planexs, built the way a study builds them (roadmap tasks P8-03 and
P8-04), shared by the tests that run on both of them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from planexs.core.resolveComponent import resolveComponent
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.repositoryRegistry import repositoryRegistry

KINDS = ["json_v1", "memory_v1"]


def build(kind: str, directory: Path) -> AbstractRepository[Any]:
    """The repository of `kind`, made from its configuration through the registry."""
    settings: dict[str, Any] = {"type": kind}
    if kind == "json_v1":
        settings["path"] = str(directory / "study.json")
    resolved = resolveComponent(repositoryRegistry(), settings)
    repository: AbstractRepository[Any] = resolved.entry.builder(resolved.config)
    return repository
