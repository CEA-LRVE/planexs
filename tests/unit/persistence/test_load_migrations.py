"""What loading does with the format version of a stored document, on both repositories
(roadmap task P8-05, specification 5.11, ADR-0014 decision 7).

An older document is migrated in memory before it is validated, and the stored copy is not
rewritten. A document of a newer version, or of one that is no longer migrated, or a snapshot
of planexs 0.1.0, is refused with an error that says why.

The artificial version-0 document below has a layout that no release ever wrote: it calls the
name `title`, the number of asks `asks`, keeps its manifest under `components` and has no
`stopping` list. The step that migrates it is registered, for the test, in a registry of the
test's own, which replaces the one that ships with planexs.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import pytest
from repository_cases import KINDS, build
from snapshot_cases import canonicalSnapshot, loadableSnapshot

from planexs.core.ConfigError import ConfigError
from planexs.core.RegistryError import RegistryError
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.formatVersion import CURRENT_FORMAT_VERSION
from planexs.persistence.ManifestEntry import ManifestEntry
from planexs.persistence.Migration import Migration
from planexs.persistence.MigrationRegistry import MigrationRegistry
from planexs.persistence.Snapshot import Snapshot

LOGGER = "planexs.persistence.MigrationRegistry"


def migrationRecords(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """What the registry logged: the records of its logger, and not the environment's."""
    return [record for record in caplog.records if record.name == LOGGER]


def migrateVersion0(document: dict[str, Any]) -> dict[str, Any]:
    """The step from the artificial version 0 to the first version: it names the fields as
    version 1 does and adds what version 0 did not have."""
    migrated = {key: value for key, value in document.items() if key not in _RENAMED}
    migrated["name"] = document["title"]
    migrated["ask_count"] = document["asks"]
    migrated["manifest"] = document["components"]
    migrated["stopping"] = []
    return migrated


_RENAMED = ("title", "asks", "components")


def snapshotOfVersion0(**changes: Any) -> Snapshot:
    """A snapshot that version 0 could describe: one with no stopping criteria, since version 0
    has no `stopping` list and its step adds an empty one."""
    return loadableSnapshot(stopping=[], **changes)


def expected() -> Snapshot:
    """The snapshot that loading the version-0 document gives: the one it stands for, read
    back through a document, as validation builds it."""
    return Snapshot.model_validate_json(snapshotOfVersion0().model_dump_json())


def version0Document(snapshot: Snapshot | None = None) -> dict[str, Any]:
    """The artificial document of version 0 for a snapshot: what `migrateVersion0` reads."""
    current = (snapshot or snapshotOfVersion0()).model_dump(mode="json")
    old = {key: value for key, value in current.items() if key not in ("name", "ask_count")}
    del old["manifest"]
    del old["stopping"]
    old["format_version"] = 0
    old["title"] = current["name"]
    old["asks"] = current["ask_count"]
    old["components"] = current["manifest"]
    return old


@pytest.fixture(params=KINDS)
def repository(request: pytest.FixtureRequest, tmp_path: Path) -> AbstractRepository[Any]:
    return build(request.param, tmp_path)


@pytest.fixture
def withVersion0(monkeypatch: pytest.MonkeyPatch) -> MigrationRegistry:
    """The registry that loading uses, swapped for one that migrates artificial version 0."""
    registry = MigrationRegistry(current=CURRENT_FORMAT_VERSION)
    registry.register(
        Migration(0, migrateVersion0, "Renames three fields and adds `stopping`.")
    )
    monkeypatch.setattr(
        "planexs.persistence.AbstractRepository.defaultMigrations", lambda: registry
    )
    return registry


class TestTheArtificialVersion0Document:
    def test_it_is_not_a_valid_snapshot_as_it_is(self) -> None:
        with pytest.raises(ValueError, match="format_version"):
            Snapshot.model_validate(version0Document())

    def test_it_is_migrated_to_the_current_version_and_loads_as_the_snapshot_it_stands_for(
        self, repository: AbstractRepository[Any], withVersion0: MigrationRegistry
    ) -> None:
        repository.writeDocument(version0Document())

        loaded = repository.load()

        assert loaded.format_version == CURRENT_FORMAT_VERSION
        assert loaded == expected()

    def test_load_with_report_migrates_in_the_same_way(
        self, repository: AbstractRepository[Any], withVersion0: MigrationRegistry
    ) -> None:
        repository.writeDocument(version0Document())

        loaded = repository.loadWithReport()

        assert loaded.snapshot == expected()

    def test_the_migration_is_logged_at_info(
        self,
        repository: AbstractRepository[Any],
        withVersion0: MigrationRegistry,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        repository.writeDocument(version0Document())

        with caplog.at_level(logging.INFO, logger=LOGGER):
            repository.load()

        assert [(r.levelno, r.getMessage()) for r in migrationRecords(caplog)] == [
            (
                logging.INFO,
                f"Migrated {repository.location} from format version 0 to "
                f"{CURRENT_FORMAT_VERSION} in memory; the stored document is not changed.",
            )
        ]

    def test_the_stored_document_is_not_rewritten_by_loading(
        self, repository: AbstractRepository[Any], withVersion0: MigrationRegistry
    ) -> None:
        stored = version0Document()
        repository.writeDocument(stored)
        before = repository.readDocument()

        repository.load()
        repository.loadWithReport()

        assert repository.readDocument() == before
        assert repository.readDocument()["format_version"] == 0
        assert "title" in repository.readDocument()

    def test_saving_what_was_loaded_writes_the_current_version_and_the_current_layout(
        self, repository: AbstractRepository[Any], withVersion0: MigrationRegistry
    ) -> None:
        repository.writeDocument(version0Document())

        repository.save(repository.load())

        written = repository.readDocument()
        assert written["format_version"] == CURRENT_FORMAT_VERSION
        assert {"title", "asks", "components"}.isdisjoint(written)
        assert written == expected().model_dump(mode="json")

    def test_the_next_load_of_the_saved_document_migrates_nothing(
        self,
        repository: AbstractRepository[Any],
        withVersion0: MigrationRegistry,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        repository.writeDocument(version0Document())
        repository.save(repository.load())

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            reloaded = repository.load()

        assert reloaded == expected()
        assert migrationRecords(caplog) == []

    def test_a_document_that_is_already_current_is_not_migrated(
        self,
        repository: AbstractRepository[Any],
        withVersion0: MigrationRegistry,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        repository.save(loadableSnapshot())

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            loaded = repository.load()

        assert loaded == canonicalSnapshot()
        assert migrationRecords(caplog) == []

    def test_a_step_that_cannot_read_the_document_is_reported_with_the_medium_named(
        self, repository: AbstractRepository[Any], withVersion0: MigrationRegistry
    ) -> None:
        damaged = version0Document()
        del damaged["title"]
        repository.writeDocument(damaged)

        with pytest.raises(ConfigError) as raised:
            repository.load()

        assert raised.value.message == (
            f"Cannot load {repository.location}: migrating it from format version 0 to "
            f"{CURRENT_FORMAT_VERSION} failed (Renames three fields and adds `stopping`.): "
            "KeyError: 'title'."
        )


class TestTheOrderOfLoading:
    def test_the_migration_comes_before_the_check_of_the_manifest(
        self, repository: AbstractRepository[Any], withVersion0: MigrationRegistry
    ) -> None:
        # The manifest of the version-0 document is under `components`, and names a component
        # that is not registered. Only a manifest that was migrated first can be found there.
        ghost = ManifestEntry(kind="parameter", name="ghost_v1", plugin=None)
        stored = version0Document(snapshotOfVersion0(manifest=[ghost]))
        repository.writeDocument(stored)

        with pytest.raises(RegistryError, match="parameter 'ghost_v1'"):
            repository.load()

    def test_the_version_comes_before_the_check_of_the_manifest(
        self, repository: AbstractRepository[Any]
    ) -> None:
        # A document of a newer format may keep its manifest in another layout: it is refused
        # for its version, and no component is reported missing from a layout not understood.
        ghost = ManifestEntry(kind="parameter", name="ghost_v1", plugin=None)
        stored = loadableSnapshot(manifest=[ghost]).model_dump(mode="json")
        stored["format_version"] = CURRENT_FORMAT_VERSION + 1
        repository.writeDocument(stored)

        with pytest.raises(ConfigError, match="it has format version"):
            repository.load()

    def test_the_migration_comes_before_the_validation_of_the_schema(
        self, repository: AbstractRepository[Any], withVersion0: MigrationRegistry
    ) -> None:
        # Validated as it is, this document has unknown fields and lacks required ones.
        repository.writeDocument(version0Document())

        assert repository.load() == expected()


class TestADocumentOfANewerVersion:
    @pytest.fixture
    def newer(self, repository: AbstractRepository[Any]) -> AbstractRepository[Any]:
        stored = loadableSnapshot().model_dump(mode="json")
        stored["format_version"] = CURRENT_FORMAT_VERSION + 1
        repository.writeDocument(stored)
        return repository

    def test_it_is_refused_with_both_versions_and_the_medium_named(
        self, newer: AbstractRepository[Any]
    ) -> None:
        with pytest.raises(ConfigError) as raised:
            newer.load()

        assert raised.value.message == (
            f"Cannot load {newer.location}: it has format version "
            f"{CURRENT_FORMAT_VERSION + 1}, and this version of planexs reads format versions "
            f"up to {CURRENT_FORMAT_VERSION}."
        )
        assert raised.value.field_path == "format_version"

    def test_load_with_report_refuses_it_too(self, newer: AbstractRepository[Any]) -> None:
        with pytest.raises(ConfigError, match="reads format versions up to"):
            newer.loadWithReport()

    def test_it_is_refused_whatever_else_is_wrong_with_it(
        self, repository: AbstractRepository[Any]
    ) -> None:
        # A later release may have added fields: the version is what is reported, and not each
        # of the fields that this release does not know.
        stored = loadableSnapshot().model_dump(mode="json")
        stored["format_version"] = CURRENT_FORMAT_VERSION + 1
        stored["a_field_of_a_later_release"] = 1
        del stored["policy"]
        repository.writeDocument(stored)

        with pytest.raises(ConfigError) as raised:
            repository.load()

        assert "it has format version" in raised.value.message
        assert "a_field_of_a_later_release" not in str(raised.value)

    def test_the_stored_document_is_left_as_it_was(
        self, newer: AbstractRepository[Any]
    ) -> None:
        before = copy.deepcopy(newer.readDocument())

        with pytest.raises(ConfigError):
            newer.load()

        assert newer.readDocument() == before


class TestADocumentOfAnOlderVersionThatIsNotMigrated:
    def test_it_is_refused_with_the_oldest_version_that_is_read(
        self, repository: AbstractRepository[Any]
    ) -> None:
        # With the registry that ships with planexs, which has no migration yet, a document
        # of version 0 is older than anything that is read.
        repository.writeDocument(version0Document())

        with pytest.raises(ConfigError) as raised:
            repository.load()

        assert raised.value.message == (
            f"Cannot load {repository.location}: it has format version 0, older than the "
            f"oldest that this version of planexs reads ({CURRENT_FORMAT_VERSION})."
        )


class TestASnapshotOfPlanexs010:
    def test_it_is_refused_and_the_error_says_to_build_a_new_study(
        self, repository: AbstractRepository[Any]
    ) -> None:
        repository.writeDocument(
            {
                "name": "old",
                "search_space": {},
                "objective": {},
                "trials": [],
                "backend_state": {},
            }
        )

        with pytest.raises(ConfigError) as raised:
            repository.load()

        assert raised.value.message == (
            f"Cannot load {repository.location}: it is a snapshot of planexs 0.1.0, "
            "which this version does not read (it has no format_version and holds "
            "'search_space', 'backend_state')."
        )
        assert raised.value.suggestion == (
            "build a new study and attach the observations of the old one"
        )

    def test_a_document_with_no_version_that_is_not_a_0_1_0_one_is_reported_by_the_schema(
        self, repository: AbstractRepository[Any]
    ) -> None:
        stored = loadableSnapshot().model_dump(mode="json")
        del stored["format_version"]
        repository.writeDocument(stored)

        with pytest.raises(ConfigError) as raised:
            repository.load()

        assert raised.value.field_path == "format_version"
        assert "0.1.0" not in str(raised.value)
