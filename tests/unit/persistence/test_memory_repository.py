"""Unit tests for the `memory_v1` repository (roadmap task P8-03, specification 5.11).

What both repositories do is tested in `test_repository_contract.py`. Here is what only the
memory repository does, and what makes it the test double of the file one: it keeps the text
that the file would hold, so that a test sees what a file would have given it.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from snapshot_cases import loadableSnapshot

from planexs.core.ConfigError import ConfigError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.persistence.JsonRepository import JsonRepository
from planexs.persistence.JsonRepositoryConfig import JsonRepositoryConfig
from planexs.persistence.MemoryRepository import MemoryRepository
from planexs.persistence.MemoryRepositoryConfig import MemoryRepositoryConfig
from planexs.persistence.repositoryRegistry import repositoryRegistry


def memory() -> MemoryRepository:
    return MemoryRepository(MemoryRepositoryConfig())


class TestTheMedium:
    def test_it_starts_empty(self) -> None:
        with pytest.raises(ConfigError) as caught:
            memory().load()

        assert "nothing has been saved" in caught.value.message
        assert "memory repository" in caught.value.message
        assert caught.value.component == "repository 'memory_v1'"
        assert caught.value.suggestion is not None

    def test_two_repositories_made_from_the_same_configuration_share_nothing(self) -> None:
        config = MemoryRepositoryConfig()
        first, second = MemoryRepository(config), MemoryRepository(config)

        first.save(loadableSnapshot())

        assert first.load().name == "reactor study"
        with pytest.raises(ConfigError, match="nothing has been saved"):
            second.load()

    def test_the_location_is_written_for_a_message(self) -> None:
        assert memory().location == "memory repository"

    def test_a_refused_save_leaves_the_document_that_was_stored(self) -> None:
        repository = memory()
        repository.save(loadableSnapshot(name="before"))
        broken = loadableSnapshot(name="after")
        broken.goal["objectives"][0]["weight"] = math.inf  # type: ignore[index]

        with pytest.raises(ConfigError, match="not a finite number"):
            repository.save(broken)

        assert repository.load().name == "before"


class TestItIsTheTestDoubleOfTheFile:
    """What the memory repository gives back is what the file repository gives back."""

    def sameSnapshotThroughBoth(self, tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        file = JsonRepository(JsonRepositoryConfig(path=str(tmp_path / "study.json")))
        kept = memory()
        for repository in (file, kept):
            repository.save(loadableSnapshot())
        return file.readDocument(), kept.readDocument()

    def test_the_plain_documents_are_equal(self, tmp_path: Path) -> None:
        fromFile, fromMemory = self.sameSnapshotThroughBoth(tmp_path)

        assert fromMemory == fromFile

    def test_the_loaded_snapshots_are_equal(self, tmp_path: Path) -> None:
        file = JsonRepository(JsonRepositoryConfig(path=str(tmp_path / "study.json")))
        kept = memory()
        file.save(loadableSnapshot())
        kept.save(loadableSnapshot())

        assert kept.load() == file.load()

    def test_a_128_bit_integer_is_exact_in_both(self, tmp_path: Path) -> None:
        fromFile, fromMemory = self.sameSnapshotThroughBoth(tmp_path)

        expected = 2**127 + 987654321
        assert fromFile["reproducibility"]["seed_entropy"] == expected
        assert fromMemory["reproducibility"]["seed_entropy"] == expected

    def test_a_tuple_comes_back_as_a_list_in_the_plain_document_and_a_tuple_in_the_model(
        self,
    ) -> None:
        # The snapshot holds `trials` as a tuple. A file turns every tuple into a list, so the
        # memory repository does as well: a test that kept the tuple would pass where a file
        # fails.
        repository = memory()
        repository.save(loadableSnapshot())

        assert isinstance(repository.readDocument()["trials"], list)
        assert isinstance(repository.load().trials, tuple)

    def test_a_number_that_is_not_finite_is_refused_as_the_file_refuses_it(
        self, tmp_path: Path
    ) -> None:
        bad = loadableSnapshot()
        bad.goal["objectives"][0]["weight"] = math.nan  # type: ignore[index]
        file = JsonRepository(JsonRepositoryConfig(path=str(tmp_path / "study.json")))
        errors = []
        for repository in (file, memory()):
            with pytest.raises(ConfigError) as caught:
                repository.save(bad)
            errors.append(caught.value)

        assert [error.field_path for error in errors] == ["goal.objectives[0].weight"] * 2
        assert errors[0].message.replace(file.location, "X") == errors[1].message.replace(
            "memory repository", "X"
        )

    def test_a_document_that_the_model_refuses_is_refused_with_the_same_field_path(
        self, tmp_path: Path
    ) -> None:
        document = loadableSnapshot().model_dump(mode="json")
        document["trials"][1]["state"] = "finished"

        class Seeded(MemoryRepository):
            def readDocument(self) -> dict[str, Any]:
                return document

        with pytest.raises(ConfigError) as caught:
            Seeded(MemoryRepositoryConfig()).load()

        assert caught.value.field_path is not None
        assert caught.value.field_path.startswith("trials[1]")


class TestTheConfiguration:
    def test_the_registered_name_is_the_default_of_type_and_the_only_field(self) -> None:
        config = MemoryRepositoryConfig()

        assert config.type == "memory_v1"
        assert list(MemoryRepositoryConfig.model_fields) == ["type"]

    def test_another_registered_name_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="type"):
            MemoryRepositoryConfig(type="json_v1")  # type: ignore[arg-type]

    def test_a_setting_that_belongs_to_the_file_repository_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="path"):
            MemoryRepositoryConfig(path="study.json")  # type: ignore[call-arg]

    def test_a_mapping_resolves_to_this_repository_and_is_resolved_in_full(self) -> None:
        resolved = resolveComponent(repositoryRegistry(), {"type": "memory_v1"})

        assert resolved.entry.name == "memory_v1"
        assert toResolvedConfig(resolved.config) == {"type": "memory_v1"}

    def test_the_builder_makes_an_empty_memory_repository(self) -> None:
        resolved = resolveComponent(repositoryRegistry(), {"type": "memory_v1"})

        repository = resolved.entry.builder(resolved.config)

        assert isinstance(repository, MemoryRepository)
        with pytest.raises(ConfigError, match="nothing has been saved"):
            repository.load()
