"""A fake repository that stands for a plugin's, so that the contract of the kind is tested on
its own (roadmap task P8-03).

The fake keeps the plain document that it is given, as a dictionary, and records which of its
steps were called. It does not serialize anything, so a test sees exactly what `save` hands to
`writeDocument`, and can hand `load` any document it likes.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import Field, create_model

from planexs.core.ComponentConfig import ComponentConfig
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.registerRepository import registerRepository


def fakeConfig(name: str = "fake_repository_v1") -> type[ComponentConfig]:
    """A configuration schema for a fake repository, its `type` pinned to `name`."""
    return create_model(  # type: ignore[call-overload,no-any-return]
        "FakeRepositoryConfig",
        __base__=ComponentConfig,
        type=(
            Literal[name],  # type: ignore[valid-type]
            Field(default=name, description="The registered name of the fake repository."),
        ),
        label=(str, Field(default="fake", description="A label that the tests read back.")),
    )


class RecordingRepository(AbstractRepository[Any]):
    """A repository that keeps the last document it was given, and records its calls."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.stored: dict[str, Any] | None = None
        self.calls: list[str] = []

    @property
    def location(self) -> str:
        return "recording repository"

    def writeDocument(self, document: Mapping[str, Any]) -> None:
        self.calls.append("writeDocument")
        self.stored = dict(document)

    def readDocument(self) -> dict[str, Any]:
        self.calls.append("readDocument")
        assert self.stored is not None, "the test stored no document"
        return dict(self.stored)


def defineFake(
    name: str = "fake_repository_v1",
    *,
    description: str = "A fake repository for tests.",
    needs: frozenset[str] = frozenset(),
    supports: frozenset[str] = frozenset(),
) -> type[RecordingRepository]:
    """Registers a subclass of `RecordingRepository` under `name`, in the current table."""

    class FakeRepository(RecordingRepository):
        """A fake repository."""

    registerRepository(
        name, config=fakeConfig(name), description=description, needs=needs, supports=supports
    )(FakeRepository)
    return FakeRepository
