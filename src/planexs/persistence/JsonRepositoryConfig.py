"""The configuration schema of the `json_v1` repository."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig


class JsonRepositoryConfig(ComponentConfig):
    """The configuration of the `json_v1` repository: one pretty-printed UTF-8 JSON file.

    It is the stored form of the repository (what a configuration file says), and
    `JsonRepository.fromConfig` builds the repository from it (specification 5.11, 5.12).

    Attributes:
        type: The registered name, always `"json_v1"`.
        path: The file that holds the snapshot.
    """

    type: Literal["json_v1"] = Field(
        default="json_v1",
        description=(
            "The registered name of this repository, always 'json_v1'. It selects the "
            "'json_v1' entry of the 'repository' registry, so that a stored repository says "
            "which one it is (specification 5.11). It is the only value the field accepts."
        ),
    )
    path: str = Field(
        min_length=1,
        description=(
            "The file that holds the snapshot, as text. A save writes the whole snapshot to "
            "it, replacing what it held, and a load reads it. A relative path is relative to "
            "the working directory of the process at the time of the call. The directory must "
            "exist: the repository does not create it. There is no default: the caller says "
            "where the snapshot lives."
        ),
    )
