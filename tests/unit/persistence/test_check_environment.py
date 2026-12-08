"""Unit tests for `checkEnvironment` (roadmap task P8-04, specification 5.11, ADR-0014
decision 4): the comparison of the versions a study was created with to the installed ones.

The installed versions are replaced by a table, so that no test depends on the packages of the
machine that runs it.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import pytest
from snapshot_cases import loadableSnapshot

from planexs.persistence.checkEnvironment import checkEnvironment
from planexs.persistence.EnvironmentDifference import EnvironmentDifference
from planexs.persistence.ManifestEntry import ManifestEntry
from planexs.persistence.PluginOrigin import PluginOrigin
from planexs.persistence.ReproducibilityMetadata import ReproducibilityMetadata
from planexs.persistence.Snapshot import Snapshot

LOGGER = "planexs.persistence.checkEnvironment"


def record(
    versions: dict[str, str] | None = None, planexs: str = "0.2.0"
) -> ReproducibilityMetadata:
    """A record that was made with `versions`, and `planexs` as its own version."""
    return ReproducibilityMetadata(
        seed_entropy=1,
        random_seed=1,
        library_versions=versions
        if versions is not None
        else {"planexs": planexs, "torch": "2.6.0", "botorch": "not installed"},
        planexs_version=planexs,
        created_at=datetime(2026, 12, 6, 17, 47, 3, tzinfo=UTC),
    )


def snapshotWith(
    reproducibility: ReproducibilityMetadata, manifest: list[ManifestEntry] | None = None
) -> Snapshot:
    return loadableSnapshot(
        reproducibility=reproducibility, manifest=manifest if manifest is not None else []
    )


@pytest.fixture
def installed(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """The packages of the environment the test pretends to run in. The test fills it in."""
    table: dict[str, str] = {}
    monkeypatch.setattr(
        "planexs.persistence.checkEnvironment.installedVersion",
        lambda package: table.get(package, "not installed"),
    )
    return table


class TestTheSameEnvironment:
    def test_nothing_is_reported_and_nothing_is_logged(
        self, installed: dict[str, str], caplog: pytest.LogCaptureFixture
    ) -> None:
        installed.update({"planexs": "0.2.0", "torch": "2.6.0"})  # botorch is absent, as saved

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            differences = checkEnvironment(snapshotWith(record()))

        assert differences == ()
        assert caplog.records == []

    def test_a_package_that_was_and_is_absent_is_not_a_difference(
        self, installed: dict[str, str]
    ) -> None:
        installed["planexs"] = "0.2.0"  # "x" is absent now, as it was when the study was saved

        differences = checkEnvironment(
            snapshotWith(record({"planexs": "0.2.0", "x": "not installed"}))
        )

        assert differences == ()


class TestADifferentVersion:
    def test_it_is_returned_as_data(self, installed: dict[str, str]) -> None:
        installed.update({"planexs": "0.2.0", "torch": "2.7.1"})

        differences = checkEnvironment(snapshotWith(record()))

        assert differences == (
            EnvironmentDifference(package="torch", saved="2.6.0", installed="2.7.1"),
        )

    def test_it_is_logged_at_warning_once_with_the_two_versions(
        self, installed: dict[str, str], caplog: pytest.LogCaptureFixture
    ) -> None:
        installed.update({"planexs": "0.2.0", "torch": "2.7.1"})

        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            checkEnvironment(snapshotWith(record()))

        assert [(r.levelno, r.name, r.getMessage()) for r in caplog.records] == [
            (
                logging.WARNING,
                LOGGER,
                "torch was version 2.6.0 when the study was created and is version 2.7.1 now.",
            )
        ]

    def test_every_difference_is_logged_and_returned_in_the_order_of_the_record(
        self, installed: dict[str, str], caplog: pytest.LogCaptureFixture
    ) -> None:
        installed.update({"planexs": "0.3.0", "torch": "2.7.1", "botorch": "0.12.0"})

        with caplog.at_level(logging.WARNING, logger=LOGGER):
            differences = checkEnvironment(snapshotWith(record()))

        assert [d.package for d in differences] == ["planexs", "torch", "botorch"]
        assert [r.levelno for r in caplog.records] == [logging.WARNING] * 3
        assert [r.getMessage() for r in caplog.records] == [
            f"{d.describe()}." for d in differences
        ]

    def test_a_package_that_has_gone_is_a_difference(self, installed: dict[str, str]) -> None:
        installed.update({"planexs": "0.2.0"})  # torch has been uninstalled

        assert checkEnvironment(snapshotWith(record())) == (
            EnvironmentDifference(package="torch", saved="2.6.0", installed="not installed"),
        )

    def test_a_package_that_has_appeared_is_a_difference(
        self, installed: dict[str, str]
    ) -> None:
        installed.update({"planexs": "0.2.0", "torch": "2.6.0", "botorch": "0.12.0"})

        assert checkEnvironment(snapshotWith(record())) == (
            EnvironmentDifference(
                package="botorch", saved="not installed", installed="0.12.0"
            ),
        )

    def test_it_never_raises_whatever_the_difference(self, installed: dict[str, str]) -> None:
        # Nothing is installed: a difference is reported and is never fatal.
        assert len(checkEnvironment(snapshotWith(record()))) == 2

    def test_the_versions_are_compared_as_text_and_not_as_numbers(
        self, installed: dict[str, str]
    ) -> None:
        installed.update({"planexs": "0.2.0", "torch": "2.6"})

        assert [d.package for d in checkEnvironment(snapshotWith(record()))] == ["torch"]


class TestPlanexsItself:
    def test_the_version_of_the_record_is_the_one_that_is_compared(
        self, installed: dict[str, str]
    ) -> None:
        installed.update({"planexs": "0.9.0", "torch": "2.6.0"})

        assert checkEnvironment(snapshotWith(record())) == (
            EnvironmentDifference(package="planexs", saved="0.2.0", installed="0.9.0"),
        )

    def test_a_record_without_planexs_among_its_packages_still_compares_it(
        self, installed: dict[str, str]
    ) -> None:
        installed.update({"planexs": "0.9.0", "torch": "2.6.0"})

        differences = checkEnvironment(snapshotWith(record({"torch": "2.6.0"})))

        assert [(d.package, d.saved, d.installed) for d in differences] == [
            ("planexs", "0.2.0", "0.9.0")
        ]

    def test_the_field_for_it_wins_when_the_table_of_libraries_disagrees(
        self, installed: dict[str, str]
    ) -> None:
        # `planexs_version` is the record of the version, and the table repeats it.
        installed.update({"planexs": "0.2.0", "torch": "2.6.0"})
        disagreeing = record({"planexs": "0.1.0", "torch": "2.6.0"}, planexs="0.2.0")

        assert checkEnvironment(snapshotWith(disagreeing)) == ()

        installed["planexs"] = "0.1.0"

        assert checkEnvironment(snapshotWith(disagreeing)) == (
            EnvironmentDifference(package="planexs", saved="0.2.0", installed="0.1.0"),
        )

    def test_it_is_reported_once_and_not_once_for_each_place_that_holds_it(
        self, installed: dict[str, str]
    ) -> None:
        installed.update({"planexs": "0.9.0", "torch": "2.6.0"})

        differences = checkEnvironment(snapshotWith(record()))

        assert [d.package for d in differences].count("planexs") == 1


class TestAPackageThatTheRecordDoesNotMention:
    def test_it_is_not_compared(self, installed: dict[str, str]) -> None:
        # Nothing was recorded about numpy, so there is nothing to compare it with.
        installed.update({"planexs": "0.2.0", "torch": "2.6.0", "numpy": "2.0"})

        assert checkEnvironment(snapshotWith(record())) == ()

    def test_a_package_that_this_planexs_does_not_track_is_compared_if_the_record_has_it(
        self, installed: dict[str, str]
    ) -> None:
        # A record from a newer planexs that tracks more.
        installed.update({"planexs": "0.2.0", "tomorrow": "2.0"})

        differences = checkEnvironment(
            snapshotWith(record({"planexs": "0.2.0", "tomorrow": "1.0"}))
        )

        assert [d.package for d in differences] == ["tomorrow"]


class TestThePluginsOfTheManifest:
    def plugin(
        self, distribution: str | None, version: str | None, name: str = "a"
    ) -> ManifestEntry:
        return ManifestEntry(
            kind="kernel",
            name=name,
            plugin=PluginOrigin(distribution=distribution, version=version),
        )

    def test_a_plugin_that_has_another_version_is_a_difference(
        self, installed: dict[str, str]
    ) -> None:
        installed.update({"planexs": "0.2.0", "torch": "2.6.0", "planexs-extras": "1.5.0"})
        manifest = [self.plugin("planexs-extras", "1.4.0")]

        differences = checkEnvironment(snapshotWith(record(), manifest))

        assert differences == (
            EnvironmentDifference(package="planexs-extras", saved="1.4.0", installed="1.5.0"),
        )

    def test_the_plugins_come_after_the_packages_of_the_record(
        self, installed: dict[str, str]
    ) -> None:
        installed.update({"planexs": "0.3.0", "torch": "2.6.0", "planexs-extras": "1.5.0"})
        manifest = [self.plugin("planexs-extras", "1.4.0")]

        differences = checkEnvironment(snapshotWith(record(), manifest))

        assert [d.package for d in differences] == ["planexs", "planexs-extras"]

    def test_a_plugin_that_is_gone_is_a_difference(self, installed: dict[str, str]) -> None:
        installed.update({"planexs": "0.2.0", "torch": "2.6.0"})
        manifest = [self.plugin("planexs-extras", "1.4.0")]

        assert checkEnvironment(snapshotWith(record(), manifest)) == (
            EnvironmentDifference(
                package="planexs-extras", saved="1.4.0", installed="not installed"
            ),
        )

    def test_a_plugin_with_many_components_is_reported_once(
        self, installed: dict[str, str]
    ) -> None:
        installed.update({"planexs": "0.2.0", "torch": "2.6.0", "planexs-extras": "1.5.0"})
        manifest = [
            self.plugin("planexs-extras", "1.4.0", "a"),
            self.plugin("planexs-extras", "1.4.0", "b"),
            self.plugin("planexs-extras", "1.4.0", "c"),
        ]

        assert len(checkEnvironment(snapshotWith(record(), manifest))) == 1

    @pytest.mark.parametrize(
        ("distribution", "version"),
        [("planexs-extras", None), (None, "1.4.0"), (None, None)],
        ids=["version unknown", "distribution unknown", "nothing known"],
    )
    def test_a_plugin_whose_version_or_name_is_not_known_is_not_compared(
        self, installed: dict[str, str], distribution: str | None, version: str | None
    ) -> None:
        installed.update({"planexs": "0.2.0", "torch": "2.6.0", "planexs-extras": "9.9"})
        manifest = [self.plugin(distribution, version)]

        assert checkEnvironment(snapshotWith(record(), manifest)) == ()

    def test_a_component_of_planexs_adds_nothing(self, installed: dict[str, str]) -> None:
        installed.update({"planexs": "0.2.0", "torch": "2.6.0"})
        manifest = [ManifestEntry(kind="kernel", name="a", plugin=None)]

        assert checkEnvironment(snapshotWith(record(), manifest)) == ()

    def test_the_record_wins_when_a_plugin_has_the_name_of_a_tracked_package(
        self, installed: dict[str, str]
    ) -> None:
        installed.update({"planexs": "0.2.0", "torch": "2.6.0"})
        manifest = [self.plugin("torch", "1.0.0")]

        assert checkEnvironment(snapshotWith(record(), manifest)) == ()


class TestWithTheRealEnvironment:
    def test_a_record_captured_now_is_the_same_environment(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        snapshot = loadableSnapshot(
            reproducibility=ReproducibilityMetadata.captureCurrentEnvironment(7), manifest=[]
        )

        with caplog.at_level(logging.WARNING, logger=LOGGER):
            differences = checkEnvironment(snapshot)

        assert differences == ()
        assert caplog.records == []
