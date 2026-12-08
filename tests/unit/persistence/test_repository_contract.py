"""What every repository does, run on both of them (roadmap task P8-03, specification 5.11,
ADR-0014 decision 9).

Each test builds the repository as a study will, from a configuration mapping through the
registry, and runs on `json_v1` and on `memory_v1`: the second is the test double of the first,
so what holds for one has to hold for the other. What only one of them does (the file, its
atomic replacement, its permissions) is tested beside it, in `test_json_repository.py` and
`test_memory_repository.py`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
from snapshot_cases import canonicalSnapshot, fullSnapshot

from planexs.core.ConfigError import ConfigError
from planexs.core.resolveComponent import resolveComponent
from planexs.domain.Observation import Observation
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.repositoryRegistry import repositoryRegistry
from planexs.persistence.Snapshot import Snapshot

KINDS = ["json_v1", "memory_v1"]


def build(kind: str, directory: Path) -> AbstractRepository[Any]:
    """The repository of `kind`, made from its configuration through the registry."""
    settings: dict[str, Any] = {"type": kind}
    if kind == "json_v1":
        settings["path"] = str(directory / "study.json")
    resolved = resolveComponent(repositoryRegistry(), settings)
    repository: AbstractRepository[Any] = resolved.entry.builder(resolved.config)
    return repository


@pytest.fixture(params=KINDS)
def repository(request: pytest.FixtureRequest, tmp_path: Path) -> AbstractRepository[Any]:
    return build(request.param, tmp_path)


def documentOf(snapshot: Snapshot) -> dict[str, Any]:
    return snapshot.model_dump(mode="json")


def smallestSnapshot() -> Snapshot:
    """A snapshot with every optional thing absent and every collection empty."""
    return fullSnapshot(
        name=None,
        analyses=(),
        stopping=(),
        recipe_position=None,
        trials=(),
        history_version=0,
        ask_count=0,
        component_states={},
        manifest=[],
    )


class TestARoundTrip:
    def test_a_full_snapshot_is_loaded_back_as_the_same_document(
        self, repository: AbstractRepository[Any]
    ) -> None:
        snapshot = fullSnapshot()

        repository.save(snapshot)

        assert documentOf(repository.load()) == documentOf(snapshot)

    def test_what_is_loaded_is_equal_to_the_snapshot_that_validation_builds(
        self, repository: AbstractRepository[Any]
    ) -> None:
        repository.save(fullSnapshot())

        assert repository.load() == canonicalSnapshot()

    def test_a_snapshot_that_was_loaded_is_loaded_back_equal(
        self, repository: AbstractRepository[Any]
    ) -> None:
        repository.save(fullSnapshot())
        first = repository.load()

        repository.save(first)

        assert repository.load() == first

    @pytest.mark.parametrize("name", list(Snapshot.model_fields))
    def test_every_field_of_the_document_survives(
        self, repository: AbstractRepository[Any], name: str
    ) -> None:
        repository.save(fullSnapshot())

        assert getattr(repository.load(), name) == getattr(canonicalSnapshot(), name)

    def test_a_snapshot_with_nothing_optional_survives(
        self, repository: AbstractRepository[Any]
    ) -> None:
        snapshot = smallestSnapshot()

        repository.save(snapshot)

        loaded = repository.load()
        assert documentOf(loaded) == documentOf(snapshot)
        assert loaded.name is None and loaded.recipe_position is None
        assert loaded.trials == ()

    def test_a_128_bit_seed_entropy_is_exact(
        self, repository: AbstractRepository[Any]
    ) -> None:
        repository.save(fullSnapshot())

        assert repository.load().reproducibility.seed_entropy == 2**127 + 987654321

    def test_the_time_of_creation_is_the_same_instant_in_utc(
        self, repository: AbstractRepository[Any]
    ) -> None:
        snapshot = fullSnapshot()

        repository.save(snapshot)

        loaded = repository.load().reproducibility.created_at
        assert loaded == snapshot.reproducibility.created_at
        assert loaded.utcoffset() == snapshot.reproducibility.created_at.utcoffset()

    def test_text_that_is_not_ascii_survives(
        self, repository: AbstractRepository[Any]
    ) -> None:
        snapshot = fullSnapshot(name="réacteur Å, 反応 °C")

        repository.save(snapshot)

        assert repository.load().name == "réacteur Å, 反応 °C"

    def test_a_float_is_exact(self, repository: AbstractRepository[Any]) -> None:
        # Repeated saving must not drift a number: the shortest text that reads back exactly.
        value = 0.1 + 0.2
        snapshot = fullSnapshot(
            trials=(
                Trial(
                    id=0,
                    parameters={"temperature": value, "rate": 0.1, "cycles": 5, "model": "x"},
                    state=TrialState.completed,
                    observation=Observation(values={"yield": 1 / 3, "phase": 1e-9}),
                ),
            ),
            history_version=1,
        )

        repository.save(snapshot)
        repository.save(repository.load())

        trial = repository.load().trials[0]
        assert trial.parameters["temperature"] == value
        assert trial.observation is not None
        assert trial.observation.values == {"yield": 1 / 3, "phase": 1e-9}

    def test_a_long_history_keeps_its_order(self, repository: AbstractRepository[Any]) -> None:
        count = 300
        parameters = {"temperature": 50.0, "rate": 0.1, "cycles": 5, "model": "linear"}
        trials = tuple(
            Trial(
                id=position,
                parameters={**parameters, "temperature": 20.0 + position / 10},
                state=TrialState.completed,
                observation=Observation(values={"yield": position / count, "phase": 1.0}),
            )
            for position in range(count)
        )
        snapshot = fullSnapshot(trials=trials, history_version=count, ask_count=count)

        repository.save(snapshot)

        loaded = repository.load()
        assert [trial.id for trial in loaded.trials] == list(range(count))
        assert documentOf(loaded) == documentOf(snapshot)


class TestSavingAgain:
    def test_a_second_save_replaces_the_first(
        self, repository: AbstractRepository[Any]
    ) -> None:
        repository.save(fullSnapshot(name="first", ask_count=6))
        repository.save(fullSnapshot(name="second", ask_count=9))

        loaded = repository.load()

        assert loaded.name == "second" and loaded.ask_count == 9

    def test_a_smaller_snapshot_leaves_nothing_of_a_larger_one(
        self, repository: AbstractRepository[Any]
    ) -> None:
        repository.save(fullSnapshot())
        repository.save(smallestSnapshot())

        loaded = repository.load()

        assert loaded.trials == () and loaded.manifest == ()
        assert documentOf(loaded) == documentOf(smallestSnapshot())

    def test_saving_the_same_snapshot_twice_changes_nothing(
        self, repository: AbstractRepository[Any]
    ) -> None:
        repository.save(fullSnapshot())
        first = documentOf(repository.load())

        repository.save(fullSnapshot())

        assert documentOf(repository.load()) == first

    def test_loading_does_not_change_what_is_stored(
        self, repository: AbstractRepository[Any]
    ) -> None:
        repository.save(fullSnapshot())

        first = documentOf(repository.load())
        second = documentOf(repository.load())

        assert first == second == documentOf(fullSnapshot())


class TestNothingIsShared:
    def test_changing_the_snapshot_after_the_save_does_not_change_what_is_stored(
        self, repository: AbstractRepository[Any]
    ) -> None:
        snapshot = fullSnapshot()
        repository.save(snapshot)

        snapshot.goal["type"] = "changed after the save"
        snapshot.component_states["policy"] = "changed after the save"

        stored = repository.load()
        assert stored.goal["type"] == "optimize"
        assert stored.component_states["policy"] != "changed after the save"

    def test_changing_a_loaded_snapshot_does_not_change_the_next_load(
        self, repository: AbstractRepository[Any]
    ) -> None:
        repository.save(fullSnapshot())
        loaded = repository.load()

        loaded.goal["type"] = "changed after the load"

        assert repository.load().goal["type"] == "optimize"

    def test_two_loads_are_two_objects(self, repository: AbstractRepository[Any]) -> None:
        repository.save(fullSnapshot())

        assert repository.load() is not repository.load()
        assert repository.load().goal is not repository.load().goal


class TestNothingSavedYet:
    def test_loading_is_an_error_that_says_so_and_names_the_medium(
        self, repository: AbstractRepository[Any]
    ) -> None:
        with pytest.raises(ConfigError) as caught:
            repository.load()

        assert repository.location in caught.value.message
        assert caught.value.component == f"repository '{repository.config.type}'"
        assert caught.value.suggestion is not None

    def test_reading_the_plain_document_is_an_error_too(
        self, repository: AbstractRepository[Any]
    ) -> None:
        with pytest.raises(ConfigError, match="Cannot read"):
            repository.readDocument()


class TestANumberThatJsonCannotHold:
    """It fails at the save, so that what is stored is always valid and the old document is
    never replaced by a half of a new one.
    """

    def withNonFinite(self, value: float) -> Snapshot:
        snapshot = fullSnapshot()
        # The model refuses the number when it is built, so it is put in after, as a bug in the
        # code that made the snapshot would put it there.
        snapshot.goal["objectives"][0]["weight"] = value  # type: ignore[index]
        return snapshot

    @pytest.mark.parametrize(
        "bad", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"]
    )
    def test_the_save_is_refused_with_the_place_of_the_number(
        self, repository: AbstractRepository[Any], bad: float
    ) -> None:
        with pytest.raises(ConfigError) as caught:
            repository.save(self.withNonFinite(bad))

        assert caught.value.field_path == "goal.objectives[0].weight"
        assert repository.location in caught.value.message
        assert "not a finite number" in caught.value.message

    def test_the_document_that_was_stored_before_is_still_there(
        self, repository: AbstractRepository[Any]
    ) -> None:
        repository.save(fullSnapshot(name="before"))

        with pytest.raises(ConfigError):
            repository.save(self.withNonFinite(math.nan))

        assert repository.load().name == "before"
        assert repository.load().goal["objectives"][0]["weight"] == 1.0  # type: ignore[index]

    def test_nothing_is_stored_when_nothing_was_before(
        self, repository: AbstractRepository[Any]
    ) -> None:
        with pytest.raises(ConfigError):
            repository.save(self.withNonFinite(math.inf))

        with pytest.raises(ConfigError, match="Cannot read"):
            repository.load()


class TestBuilding:
    def test_making_a_repository_stores_nothing(
        self, repository: AbstractRepository[Any]
    ) -> None:
        with pytest.raises(ConfigError, match="Cannot read"):
            repository.load()

    def test_the_repository_keeps_the_resolved_configuration(
        self, repository: AbstractRepository[Any]
    ) -> None:
        assert repository.config.type in KINDS

    def test_each_kind_is_built_as_its_own_class(self, tmp_path: Path) -> None:
        classes = {kind: type(build(kind, tmp_path)).__name__ for kind in KINDS}

        assert classes == {"json_v1": "JsonRepository", "memory_v1": "MemoryRepository"}
