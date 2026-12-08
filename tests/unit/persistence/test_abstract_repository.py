"""Unit tests for `AbstractRepository`, the contract of the `repository` kind (roadmap task
P8-03, specification 5.11, 6, ADR-0014 decision 9).

What is tested is what every repository shares and none redefines: that the class is abstract
and configured once, and how `save` and `load` convert between the `Snapshot` model and the
plain document that a subclass stores. The fake repository keeps the document it is given, so
the tests see exactly what `save` hands over and can hand `load` any document they like.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from pydantic import ValidationError
from repository_fakes import RecordingRepository, fakeConfig
from snapshot_cases import canonicalSnapshot, loadableSnapshot

from planexs.core.ConfigError import ConfigError
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.Snapshot import Snapshot

CONFIG = fakeConfig("recording_v1")


def repository() -> RecordingRepository:
    """A recording repository with nothing stored."""
    return RecordingRepository(CONFIG())


def storedDocument() -> dict[str, Any]:
    """The JSON document of the full snapshot, as plain data: what a medium holds."""
    return copy.deepcopy(json.loads(loadableSnapshot().model_dump_json()))  # type: ignore[no-any-return]


class TestTheContract:
    def test_the_abstract_class_cannot_be_instantiated(self) -> None:
        with pytest.raises(TypeError, match="abstract"):
            AbstractRepository(CONFIG())  # type: ignore[abstract]

    @pytest.mark.parametrize("missing", ["location", "writeDocument", "readDocument"])
    def test_a_subclass_must_define_the_three_abstract_members(self, missing: str) -> None:
        members: dict[str, Any] = {
            "location": property(lambda self: "somewhere"),
            "writeDocument": lambda self, document: None,
            "readDocument": lambda self: {},
        }
        del members[missing]
        Incomplete = type("Incomplete", (AbstractRepository,), members)

        with pytest.raises(TypeError, match=missing):
            Incomplete(CONFIG())

    @pytest.mark.parametrize("name", ["save", "load"])
    def test_save_and_load_are_the_entry_points_and_are_not_abstract(self, name: str) -> None:
        assert name not in AbstractRepository.__abstractmethods__


class TestTheConfiguration:
    def test_a_repository_keeps_the_configuration_it_was_made_with(self) -> None:
        config = CONFIG(label="mine")

        assert RecordingRepository(config).config is config

    def test_the_configuration_is_read_only(self) -> None:
        with pytest.raises(AttributeError):
            repository().config = CONFIG()  # type: ignore[misc]

    def test_from_config_makes_the_class_it_is_called_on(self) -> None:
        config = CONFIG(label="mine")

        built = RecordingRepository.fromConfig(config)

        assert type(built) is RecordingRepository
        assert built.config is config

    def test_from_config_makes_the_subclass_and_not_the_base(self) -> None:
        class Sub(RecordingRepository):
            """A subclass."""

        assert type(Sub.fromConfig(CONFIG())) is Sub

    def test_making_a_repository_touches_the_medium_not_at_all(self) -> None:
        # The medium is first used by `save` or `load`.
        assert repository().calls == []


class TestSave:
    def test_it_hands_the_plain_json_form_of_the_snapshot_to_the_medium(self) -> None:
        snapshot = loadableSnapshot()
        medium = repository()

        medium.save(snapshot)

        assert medium.calls == ["writeDocument"]
        assert medium.stored == json.loads(snapshot.model_dump_json())

    def test_what_it_hands_over_is_plain_data_and_not_models(self) -> None:
        medium = repository()

        medium.save(loadableSnapshot())

        # `json.dumps` takes plain values only: a model or a datetime would make it fail.
        json.dumps(medium.stored, allow_nan=False)
        assert isinstance(medium.stored, dict)

    def test_a_128_bit_entropy_is_handed_over_as_an_exact_integer(self) -> None:
        medium = repository()

        medium.save(loadableSnapshot())

        assert medium.stored is not None
        assert medium.stored["reproducibility"]["seed_entropy"] == 2**127 + 987654321

    def test_it_does_not_read_the_medium(self) -> None:
        medium = repository()

        medium.save(loadableSnapshot())

        assert "readDocument" not in medium.calls

    def test_an_error_of_the_medium_is_not_caught(self) -> None:
        class Refusing(RecordingRepository):
            def writeDocument(self, document: Any) -> None:
                raise ConfigError("Cannot write the refusing repository: no space left.")

        with pytest.raises(ConfigError, match="no space left"):
            Refusing(CONFIG()).save(loadableSnapshot())


class TestLoad:
    def test_a_saved_snapshot_is_loaded_back_as_the_same_document(self) -> None:
        snapshot = loadableSnapshot()
        medium = repository()
        medium.save(snapshot)

        assert medium.load().model_dump(mode="json") == snapshot.model_dump(mode="json")

    def test_a_snapshot_that_was_loaded_once_is_loaded_back_equal(self) -> None:
        # The snapshot uses the `Real` convenience class, which reads back as a `Range`: the
        # first load is the same document, and from then on the models are equal too.
        medium = repository()
        medium.save(loadableSnapshot())
        loaded = medium.load()

        medium.save(loaded)

        assert medium.load() == loaded == canonicalSnapshot()

    def test_what_is_loaded_is_a_snapshot(self) -> None:
        medium = repository()
        medium.stored = storedDocument()

        assert isinstance(medium.load(), Snapshot)

    def test_it_does_not_write_the_medium(self) -> None:
        medium = repository()
        medium.stored = storedDocument()

        medium.load()

        assert medium.calls == ["readDocument"]

    def test_an_error_of_the_medium_is_not_caught(self) -> None:
        class Empty(RecordingRepository):
            def readDocument(self) -> dict[str, Any]:
                raise ConfigError("Cannot read the empty repository: nothing is stored.")

        with pytest.raises(ConfigError, match="nothing is stored"):
            Empty(CONFIG()).load()


class TestAnInvalidDocument:
    """A medium gives back plain data that may be anything: the model decides what is valid,
    and the error names the medium and the field.
    """

    def loadError(self, document: dict[str, Any]) -> ConfigError:
        medium = repository()
        medium.stored = document
        with pytest.raises(ConfigError) as caught:
            medium.load()
        return caught.value

    def test_an_unknown_field_is_refused_with_its_name_and_the_medium(self) -> None:
        error = self.loadError({**storedDocument(), "surprise": 1})

        assert "surprise" in error.message
        assert "recording repository" in error.message
        assert error.component == "recording repository"

    def test_a_missing_format_version_is_refused(self) -> None:
        document = storedDocument()
        del document["format_version"]

        error = self.loadError(document)

        assert "format_version" in error.message
        assert error.field_path == "format_version"

    def test_the_path_of_a_field_deep_in_the_document_is_given(self) -> None:
        document = storedDocument()
        document["trials"][1]["state"] = "finished"

        error = self.loadError(document)

        assert error.field_path is not None
        assert error.field_path.startswith("trials[1]")

    def test_every_problem_is_listed_and_not_only_the_first(self) -> None:
        document = storedDocument()
        document["ask_count"] = -1
        document["surprise"] = 1

        error = self.loadError(document)

        assert "2 problems" in error.message
        assert "ask_count" in error.message and "surprise" in error.message

    def test_a_document_that_breaks_a_rule_across_fields_is_refused(self) -> None:
        # The ids of the trials must be 0, 1, 2 ...: a rule of the model, not of one field.
        document = storedDocument()
        document["trials"][0]["id"] = 7

        error = self.loadError(document)

        assert "trials" in error.message

    def test_the_validation_error_is_kept_as_the_cause(self) -> None:
        error = self.loadError({**storedDocument(), "surprise": 1})

        assert isinstance(error.__cause__, ValidationError)

    def test_a_document_that_is_empty_is_refused_and_names_what_is_missing(self) -> None:
        error = self.loadError({})

        assert "format_version" in error.message
        assert "recording repository" in error.message
