"""What loading does with the manifest and the versions of a snapshot, on both repositories
(roadmap task P8-04, specification 5.11 and 3.7, ADR-0014 decisions 4 and 5).

A component that is not registered refuses the load, with the error naming it and the plugin
that provided it. A version that is not the one the study was created with does not: it is
logged at WARNING, once for each difference, and is returned with the snapshot as data.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from repository_cases import KINDS, build
from repository_fakes import defineFake
from snapshot_cases import canonicalSnapshot, loadableSnapshot

from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.EnvironmentDifference import EnvironmentDifference
from planexs.persistence.LoadedSnapshot import LoadedSnapshot
from planexs.persistence.ManifestEntry import ManifestEntry
from planexs.persistence.PluginOrigin import PluginOrigin
from planexs.persistence.Snapshot import Snapshot

LOGGER = "planexs.persistence.checkEnvironment"


@pytest.fixture(params=KINDS)
def repository(request: pytest.FixtureRequest, tmp_path: Path) -> AbstractRepository[Any]:
    return build(request.param, tmp_path)


@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The installed versions, as `fullSnapshot` recorded them (planexs 0.2.0, torch 2.6.0,
    botorch absent). The test changes the table to make the environment another one."""
    table = {"planexs": "0.2.0", "torch": "2.6.0"}
    monkeypatch.setattr(
        "planexs.persistence.checkEnvironment.installedVersion",
        lambda package: table.get(package, "not installed"),
    )
    return table


def ghost(plugin: PluginOrigin | None = None) -> ManifestEntry:
    """A component that no registry holds."""
    return ManifestEntry(kind="parameter", name="ghost_v1", plugin=plugin)


class TestTheSameEnvironment:
    def test_nothing_is_logged_and_nothing_is_returned(
        self,
        repository: AbstractRepository[Any],
        installed: dict[str, str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        repository.save(loadableSnapshot())

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            loaded = repository.loadWithReport()

        assert loaded.environment_differences == ()
        assert caplog.records == []

    def test_the_snapshot_is_the_one_that_was_saved(
        self, repository: AbstractRepository[Any], installed: dict[str, str]
    ) -> None:
        repository.save(loadableSnapshot())

        loaded = repository.loadWithReport()

        assert isinstance(loaded, LoadedSnapshot)
        assert loaded.snapshot == canonicalSnapshot()


class TestAnotherVersion:
    def test_the_difference_is_returned_with_the_snapshot(
        self, repository: AbstractRepository[Any], installed: dict[str, str]
    ) -> None:
        installed["torch"] = "2.7.1"
        repository.save(loadableSnapshot())

        loaded = repository.loadWithReport()

        assert loaded.snapshot == canonicalSnapshot()
        assert loaded.environment_differences == (
            EnvironmentDifference(package="torch", saved="2.6.0", installed="2.7.1"),
        )

    def test_the_difference_is_logged_at_warning(
        self,
        repository: AbstractRepository[Any],
        installed: dict[str, str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        installed["torch"] = "2.7.1"
        repository.save(loadableSnapshot())

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            repository.loadWithReport()

        assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
            (
                logging.WARNING,
                "torch was version 2.6.0 when the study was created and is version 2.7.1 now.",
            )
        ]

    def test_load_logs_it_too_and_returns_the_snapshot_alone(
        self,
        repository: AbstractRepository[Any],
        installed: dict[str, str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        installed["torch"] = "2.7.1"
        repository.save(loadableSnapshot())

        with caplog.at_level(logging.WARNING, logger=LOGGER):
            snapshot = repository.load()

        assert isinstance(snapshot, Snapshot)
        assert snapshot == canonicalSnapshot()
        assert [r.levelno for r in caplog.records] == [logging.WARNING]

    def test_a_version_of_planexs_that_is_not_the_saved_one_is_not_fatal(
        self, repository: AbstractRepository[Any], installed: dict[str, str]
    ) -> None:
        installed["planexs"] = "9.9.9"
        repository.save(loadableSnapshot())

        loaded = repository.loadWithReport()

        assert [d.package for d in loaded.environment_differences] == ["planexs"]
        assert loaded.snapshot == canonicalSnapshot()

    def test_a_missing_library_is_a_difference_and_not_an_error(
        self, repository: AbstractRepository[Any], installed: dict[str, str]
    ) -> None:
        del installed["torch"]
        repository.save(loadableSnapshot())

        loaded = repository.loadWithReport()

        assert loaded.environment_differences == (
            EnvironmentDifference(package="torch", saved="2.6.0", installed="not installed"),
        )


class TestThePluginsOfTheManifest:
    @pytest.fixture
    def extras(self, isolatedRepositoryKind: KindTable) -> ManifestEntry:
        """A component of a plugin that is registered here, in the manifest."""
        defineFake("fake_repository_v1")
        return ManifestEntry(
            kind="repository",
            name="fake_repository_v1",
            plugin=PluginOrigin(distribution="planexs-extras", version="1.4.0"),
        )

    def test_a_plugin_that_is_not_installed_is_a_difference_and_the_load_succeeds(
        self,
        extras: ManifestEntry,
        installed: dict[str, str],
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        repository = build("memory_v1", tmp_path)
        repository.save(loadableSnapshot(manifest=[extras]))

        with caplog.at_level(logging.WARNING, logger=LOGGER):
            loaded = repository.loadWithReport()

        assert loaded.environment_differences == (
            EnvironmentDifference(
                package="planexs-extras", saved="1.4.0", installed="not installed"
            ),
        )
        assert [r.getMessage() for r in caplog.records] == [
            "planexs-extras was version 1.4.0 when the study was created and is not "
            "installed now."
        ]

    def test_a_plugin_that_has_another_version_is_a_difference(
        self, extras: ManifestEntry, installed: dict[str, str], tmp_path: Path
    ) -> None:
        installed["planexs-extras"] = "1.5.0"
        repository = build("memory_v1", tmp_path)
        repository.save(loadableSnapshot(manifest=[extras]))

        loaded = repository.loadWithReport()

        assert loaded.environment_differences == (
            EnvironmentDifference(package="planexs-extras", saved="1.4.0", installed="1.5.0"),
        )


class TestAMissingComponent:
    def test_the_load_is_refused_and_the_error_names_the_component(
        self, repository: AbstractRepository[Any], installed: dict[str, str]
    ) -> None:
        repository.save(loadableSnapshot(manifest=[ghost()]))

        with pytest.raises(RegistryError) as raised:
            repository.loadWithReport()

        assert str(raised.value).startswith(
            f"Cannot load {repository.location}: the study uses a component that is not "
            "registered here.\n  - parameter 'ghost_v1': a component of planexs"
        )
        assert raised.value.component == "parameter 'ghost_v1'"

    def test_load_is_refused_in_the_same_way(
        self, repository: AbstractRepository[Any], installed: dict[str, str]
    ) -> None:
        repository.save(loadableSnapshot(manifest=[ghost()]))

        with pytest.raises(RegistryError, match="parameter 'ghost_v1'"):
            repository.load()

    def test_the_plugin_is_named_when_the_manifest_knows_it(
        self, repository: AbstractRepository[Any], installed: dict[str, str]
    ) -> None:
        origin = PluginOrigin(distribution="planexs-surely-not-installed", version="1.4.0")
        repository.save(loadableSnapshot(manifest=[ghost(origin)]))

        with pytest.raises(RegistryError) as raised:
            repository.load()

        assert (
            "  - parameter 'ghost_v1': provided by the plugin planexs-surely-not-installed "
            "1.4.0, which is not installed here" in raised.value.message
        )
        assert raised.value.suggestion == (
            "install the plugins named above and load them with loadPlugins()"
        )

    def test_the_environment_is_not_reported_for_a_study_that_is_refused(
        self,
        repository: AbstractRepository[Any],
        installed: dict[str, str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        installed["torch"] = "2.7.1"
        repository.save(loadableSnapshot(manifest=[ghost()]))

        with caplog.at_level(logging.DEBUG, logger=LOGGER), pytest.raises(RegistryError):
            repository.load()

        assert caplog.records == []

    def test_every_missing_component_is_reported_together(
        self, repository: AbstractRepository[Any], installed: dict[str, str]
    ) -> None:
        other = ManifestEntry(kind="constraint", name="phantom_v1", plugin=None)
        repository.save(loadableSnapshot(manifest=[ghost(), other]))

        with pytest.raises(RegistryError) as raised:
            repository.load()

        assert (
            "the study uses 2 components that are not registered here." in raised.value.message
        )
        assert "parameter 'ghost_v1'" in raised.value.message
        assert "constraint 'phantom_v1'" in raised.value.message


class TestTheCheckComesBeforeTheSchema:
    """On a document that is wrong in two ways, the missing component is what is reported."""

    @pytest.fixture
    def fake(self, isolatedRepositoryKind: KindTable) -> Any:
        return defineFake("fake_repository_v1")

    def stored(self, fake: Any, tmp_path: Path, **changes: Any) -> Any:
        repository = build("fake_repository_v1", tmp_path)
        repository.save(loadableSnapshot(manifest=[ghost()]))
        repository.stored.update(changes)  # type: ignore[attr-defined]
        return repository

    def test_a_missing_component_is_reported_before_a_field_that_is_not_valid(
        self, fake: Any, tmp_path: Path, installed: dict[str, str]
    ) -> None:
        repository = self.stored(fake, tmp_path, trials="not a list of trials")

        with pytest.raises(RegistryError, match="parameter 'ghost_v1'"):
            repository.load()

    def test_the_schema_still_reports_what_the_manifest_does_not(
        self, fake: Any, tmp_path: Path, installed: dict[str, str]
    ) -> None:
        repository = self.stored(fake, tmp_path, manifest=[], trials="not a list of trials")

        with pytest.raises(ConfigError, match="trials"):
            repository.load()
