"""Unit tests for `resolveRepository` (roadmap task P8-07, specification 3.3, 5.11, 5.12).

What is tested: a repository object is used as it is; a mapping with the registered type, as a
configuration file writes it, and a validated configuration both make the repository; a path is
refused, because the study picks no medium of its own, and the error says what to give; and
everything else that is not a repository is refused with the field named.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from planexs.core.ConfigError import ConfigError
from planexs.persistence.JsonRepository import JsonRepository
from planexs.persistence.JsonRepositoryConfig import JsonRepositoryConfig
from planexs.persistence.MemoryRepository import MemoryRepository
from planexs.persistence.MemoryRepositoryConfig import MemoryRepositoryConfig
from planexs.study.resolveRepository import resolveRepository


class TestWhatMakesARepository:
    """A repository, or the configuration of one."""

    def test_a_repository_is_used_as_it_is(self) -> None:
        repository = MemoryRepository(MemoryRepositoryConfig())
        assert resolveRepository(repository) is repository

    def test_a_mapping_makes_the_registered_repository(self, tmp_path: Path) -> None:
        repository = resolveRepository({"type": "json_v1", "path": str(tmp_path / "s.json")})
        assert isinstance(repository, JsonRepository)
        assert "s.json" in repository.location

    def test_a_mapping_without_settings_makes_the_memory_repository(self) -> None:
        assert isinstance(resolveRepository({"type": "memory_v1"}), MemoryRepository)

    def test_a_validated_configuration_makes_the_repository(self, tmp_path: Path) -> None:
        repository = resolveRepository(JsonRepositoryConfig(path=str(tmp_path / "s.json")))
        assert isinstance(repository, JsonRepository)

    def test_each_call_with_a_mapping_makes_a_new_repository(self) -> None:
        a, b = (
            resolveRepository({"type": "memory_v1"}),
            resolveRepository({"type": "memory_v1"}),
        )
        assert a is not b


class TestAPathIsNotARepository:
    """The study does not pick a medium for a path."""

    @pytest.mark.parametrize("path", ["study.json", Path("study.json"), "dir/study.yaml"])
    def test_a_path_is_refused_with_the_field_and_what_to_give(self, path: object) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveRepository(path)  # type: ignore[arg-type]
        assert caught.value.field_path == "repository"
        assert "names a place and no medium" in str(caught.value)
        assert f"{{'type': 'json_v1', 'path': {str(path)!r}}}" in str(caught.value)


class TestWhatIsRefused:
    """Anything else, with the path of the field."""

    @pytest.mark.parametrize("bad", [None, 3, 2.5, ["json_v1"], ("memory_v1",)])
    def test_what_is_neither_a_repository_nor_a_configuration(self, bad: object) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveRepository(bad)  # type: ignore[arg-type]
        assert "repository" in str(caught.value)

    def test_an_unknown_type_lists_the_registered_names(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveRepository({"type": "sql_v1"})
        assert "json_v1" in str(caught.value)
        assert "memory_v1" in str(caught.value)

    def test_a_missing_type_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="type"):
            resolveRepository({"path": "study.json"})

    def test_a_missing_setting_is_reported_with_its_path(self) -> None:
        with pytest.raises(ConfigError, match=r"repository\.path"):
            resolveRepository({"type": "json_v1"})

    def test_an_unknown_setting_is_reported_with_its_path(self) -> None:
        with pytest.raises(ConfigError, match=r"repository\.compress"):
            resolveRepository({"type": "memory_v1", "compress": True})
