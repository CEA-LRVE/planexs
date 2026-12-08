"""A repository that keeps the snapshot in memory."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from planexs.core.ConfigError import ConfigError
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.dumpDocument import dumpDocument
from planexs.persistence.MemoryRepositoryConfig import MemoryRepositoryConfig
from planexs.persistence.parseDocument import parseDocument
from planexs.persistence.registerRepository import registerRepository

_COMPONENT = "repository 'memory_v1'"


@registerRepository(
    "memory_v1",
    config=MemoryRepositoryConfig,
    description="The snapshot kept in memory, as the JSON text of json_v1; for tests.",
)
class MemoryRepository(AbstractRepository[MemoryRepositoryConfig]):
    """Holds one snapshot in memory: the second repository, and the test double of the first.

    The document is kept as the JSON text that `json_v1` would write to a file, and parsed
    again at each load. That is on purpose: what a test sees is then what a file would have
    given it. A tuple comes back as a list that the snapshot model turns into a tuple again, an
    integer of any size is exact, a number that JSON cannot hold is refused at the save, and
    nothing is shared between what was saved and what is loaded (a snapshot that the caller
    changes afterwards does not change the stored one, and a loaded snapshot that is changed
    does not either).

    The document lives in this object. Two repositories built from the same configuration are
    two empty media, and nothing survives the object. A save that is refused leaves the
    document that was stored before it.
    """

    def __init__(self, config: MemoryRepositoryConfig) -> None:
        """Makes an empty repository: nothing has been saved to it yet."""
        super().__init__(config)
        self._text: str | None = None

    @property
    def location(self) -> str:
        """What the medium is, written for a message."""
        return "memory repository"

    def writeDocument(self, document: Mapping[str, Any]) -> None:
        """Stores the document as JSON text, replacing the one that is stored.

        Args:
            document: The JSON form of a snapshot.

        Raises:
            ConfigError: if the document holds a number that JSON cannot hold or a value that
                is not plain data. The stored document is then unchanged.
        """
        # The text is made before it replaces the old one, so a refused document leaves the
        # stored one in place.
        self._text = dumpDocument(document, where=self.location, component=_COMPONENT)

    def readDocument(self) -> dict[str, Any]:
        """The stored document, parsed.

        Returns:
            The JSON form of the snapshot that was saved last.

        Raises:
            ConfigError: if nothing has been saved to this repository.
        """
        if self._text is None:
            raise ConfigError(
                f"Cannot read the {self.location}: nothing has been saved to it.",
                component=_COMPONENT,
                suggestion="call save first; a memory repository starts empty",
            )
        return parseDocument(self._text, where=self.location, component=_COMPONENT)
