"""The configuration schema of the `memory_v1` repository."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class MemoryRepositoryConfig(ComponentConfig):
    """The configuration of the `memory_v1` repository: a snapshot held in memory.

    It has no setting besides its registered name: the medium is the repository object itself,
    so two repositories built from the same configuration do not share a document.

    Attributes:
        type: The registered name, always `"memory_v1"`.
    """

    type: Literal["memory_v1"] = Field(
        default="memory_v1",
        description=(
            "The registered name of this repository, always 'memory_v1'. It selects the "
            "'memory_v1' entry of the 'repository' registry, so that a stored repository says "
            "which one it is (specification 5.11). It is the only value the field accepts."
        ),
    )
