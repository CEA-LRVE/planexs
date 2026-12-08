"""Unit tests for `registerRepository` (roadmap task P8-03, specification 5.12, 6, 10.6).

A fake repository stands for a plugin's: the decorator is tested on its own. Every test that
registers one uses `isolatedRepositoryKind`, because a registered name is permanent and must
never reach the real registry.

The tags used are those that exist today (`outcome_kind:*`, registered by the domain).
"""

from __future__ import annotations

from typing import Any, Literal

import pytest
from pydantic import Field
from repository_fakes import RecordingRepository, defineFake, fakeConfig
from snapshot_cases import loadableSnapshot

import planexs.persistence  # noqa: F401
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.registerRepository import registerRepository
from planexs.persistence.repositoryRegistry import repositoryRegistry


class TestRegistering:
    def test_the_entry_holds_everything_the_decorator_was_given(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        repository = defineFake(
            "plugin_v1",
            needs=frozenset({"outcome_kind:continuous"}),
            supports=frozenset({"outcome_kind:binary"}),
            description="A plugin repository for tests.",
        )

        entry = repositoryRegistry().lookup("plugin_v1")

        assert entry.name == "plugin_v1"
        assert entry.description == "A plugin repository for tests."
        assert entry.needs == {"outcome_kind:continuous"}
        assert entry.supports == {"outcome_kind:binary"}
        assert entry.config_schema.model_fields["type"].default == "plugin_v1"
        assert entry.builder == repository.fromConfig

    def test_the_class_is_returned_unchanged(self, isolatedRepositoryKind: KindTable) -> None:
        repository = defineFake()

        assert issubclass(repository, AbstractRepository)
        assert repository.__name__ == "FakeRepository"

    def test_a_repository_that_declares_no_tag_is_the_normal_case(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        # A repository stores a document: it needs nothing from a study and supports nothing
        # for it.
        defineFake()

        entry = repositoryRegistry().lookup("fake_repository_v1")

        assert entry.needs == frozenset()
        assert entry.supports == frozenset()

    def test_a_plugin_repository_lives_next_to_the_built_in_ones(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        defineFake("sql_v1")

        assert repositoryRegistry().names() == ["json_v1", "memory_v1", "sql_v1"]

    def test_registering_builds_nothing(self, isolatedRepositoryKind: KindTable) -> None:
        # A builder is free of side effects at import and registration time (specification 6).
        calls: list[str] = []

        @registerRepository("lazy_v1", config=fakeConfig("lazy_v1"), description="Lazy.")
        class Lazy(RecordingRepository):
            def __init__(self, config: Any) -> None:
                calls.append("init")
                super().__init__(config)

        assert calls == []

    def test_the_entry_passes_the_contract_of_specification_6(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        defineFake("plugin_v1", supports=frozenset({"outcome_kind:binary"}))
        entry = repositoryRegistry().lookup("plugin_v1")
        vocabulary = isolatedRepositoryKind.vocabulary

        assert repositoryRegistry().isValidName(entry.name)
        assert issubclass(entry.config_schema, ComponentConfig)
        assert all(
            field.description and field.description.strip()
            for field in entry.config_schema.model_fields.values()
        )
        assert all(tag in vocabulary for tag in entry.needs | entry.supports)
        assert callable(entry.builder)
        assert entry.description.splitlines() == [entry.description]


class TestFromAConfigurationToARepository:
    """The path that a study will take: a mapping, the registry, a repository, a snapshot."""

    def test_a_mapping_resolves_to_the_entry_and_a_validated_configuration(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        defineFake("plugin_v1")

        resolved = resolveComponent(
            repositoryRegistry(), {"type": "plugin_v1", "label": "mine"}
        )

        assert resolved.entry.name == "plugin_v1"
        assert resolved.config.model_dump() == {"type": "plugin_v1", "label": "mine"}

    def test_the_entry_builder_makes_the_repository_and_the_repository_stores(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        defineFake("plugin_v1")
        resolved = resolveComponent(repositoryRegistry(), {"type": "plugin_v1"})

        repository = resolved.entry.builder(resolved.config)
        repository.save(loadableSnapshot())

        assert isinstance(repository, AbstractRepository)
        assert repository.config is resolved.config
        assert repository.load().model_dump(mode="json") == (
            loadableSnapshot().model_dump(mode="json")
        )

    def test_the_resolved_configuration_has_every_default_written_out(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        defineFake("plugin_v1")

        resolved = resolveComponent(repositoryRegistry(), {"type": "plugin_v1"})

        assert toResolvedConfig(resolved.config) == {"type": "plugin_v1", "label": "fake"}

    def test_an_unknown_field_is_refused_with_its_name(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        defineFake("plugin_v1")

        with pytest.raises(ConfigError, match="lable") as caught:
            resolveComponent(repositoryRegistry(), {"type": "plugin_v1", "lable": "x"})

        assert "repository 'plugin_v1'" in caught.value.message

    def test_an_unknown_repository_lists_the_registered_ones(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        defineFake("sql_v1")

        with pytest.raises(
            ConfigError, match="Registered names: json_v1, memory_v1, sql_v1"
        ) as caught:
            resolveComponent(repositoryRegistry(), {"type": "csv_v1"})

        assert caught.value.field_path == "type"


class TestARegistrationThatIsRefused:
    def assertNothingWasAdded(self, table: KindTable) -> None:
        assert table.registry("repository").names() == ["json_v1", "memory_v1"]

    @pytest.mark.parametrize(
        "name", ["Upper", "1st_v1", "with space", "trailing_", "", "a__b"]
    )
    def test_an_invalid_name(self, isolatedRepositoryKind: KindTable, name: str) -> None:
        with pytest.raises(RegistryError, match="not a valid component name"):
            defineFake(name)

        self.assertNothingWasAdded(isolatedRepositoryKind)

    @pytest.mark.parametrize("name", ["json_v1", "memory_v1"])
    def test_a_name_that_is_taken_is_never_replaced(
        self, isolatedRepositoryKind: KindTable, name: str
    ) -> None:
        with pytest.raises(RegistryError, match="already registered") as caught:
            defineFake(name, description="An imposter.")

        assert "permanent identifier" in str(caught.value)
        assert repositoryRegistry().lookup(name).description != "An imposter."

    def test_a_class_that_is_not_a_repository(self, isolatedRepositoryKind: KindTable) -> None:
        class NotARepository:
            """Not a subclass of the contract."""

        with pytest.raises(
            RegistryError, match="not a subclass of AbstractRepository"
        ) as caught:
            registerRepository(
                "plain_v1", config=fakeConfig("plain_v1"), description="Plain."
            )(NotARepository)  # type: ignore[type-var]

        assert caught.value.component == "repository 'plain_v1'"
        self.assertNothingWasAdded(isolatedRepositoryKind)

    def test_a_schema_whose_type_is_not_pinned_to_the_name(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        class OtherConfig(ComponentConfig):
            """A schema pinned to another name."""

            type: Literal["other_v1"] = Field(default="other_v1", description="The name.")

        with pytest.raises(RegistryError, match="pinned to the registered name") as caught:
            registerRepository("plugin_v1", config=OtherConfig, description="Mismatch.")(
                RecordingRepository
            )

        assert caught.value.field_path == "type"
        self.assertNothingWasAdded(isolatedRepositoryKind)

    @pytest.mark.parametrize("description", ["", "   ", "Two\nlines."])
    def test_a_description_that_is_not_one_line(
        self, isolatedRepositoryKind: KindTable, description: str
    ) -> None:
        with pytest.raises(RegistryError, match="description"):
            defineFake(description=description)

        self.assertNothingWasAdded(isolatedRepositoryKind)

    def test_a_tag_that_is_not_in_the_vocabulary(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        with pytest.raises(RegistryError, match="Unknown capability tag") as caught:
            defineFake(supports=frozenset({"outcome_kind:continous"}))

        assert caught.value.field_path == "supports"
        assert "outcome_kind:continuous" in caught.value.message
        self.assertNothingWasAdded(isolatedRepositoryKind)

    def test_a_needs_that_is_a_single_string_and_not_a_collection(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        with pytest.raises(RegistryError, match="needs"):
            defineFake(needs="outcome_kind:continuous")  # type: ignore[arg-type]

        self.assertNothingWasAdded(isolatedRepositoryKind)
