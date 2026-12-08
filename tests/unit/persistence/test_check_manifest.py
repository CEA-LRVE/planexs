"""Unit tests for `checkManifest` (roadmap task P8-04, specification 5.11 and 3.7, ADR-0014
decision 5): a snapshot that names a component no registry holds is refused, with the error
saying which component it is and, when the manifest knows, which plugin provided it.

The documents are plain dictionaries, as a repository reads them, and the packages that are
installed (and the entry points they declare) are replaced by tables, so that no test depends
on the machine that runs it. Two tests use the real environment, for a package that is
installed and one that cannot be.
"""

from __future__ import annotations

import importlib
import importlib.metadata
from importlib.metadata import EntryPoint, PackageNotFoundError
from types import SimpleNamespace
from typing import Any

import pytest
from repository_fakes import defineFake
from snapshot_cases import LOADABLE_MANIFEST

from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.persistence.checkManifest import checkManifest

WHERE = "snapshot file 'study.json'"
PLUGIN_GROUP = "planexs.plugins"
NOT_INSTALLED = "not installed"


def entry(
    name: str,
    *,
    kind: str = "parameter",
    distribution: str | None = None,
    version: str | None = None,
    plugin: bool = False,
) -> dict[str, Any]:
    """A manifest entry as it is stored: a component of planexs, or one of a plugin."""
    origin = {"distribution": distribution, "version": version} if plugin else None
    return {"kind": kind, "name": name, "plugin": origin}


def pluginEntry(name: str, distribution: str | None, version: str | None) -> dict[str, Any]:
    return entry(name, plugin=True, distribution=distribution, version=version)


def document(*entries: dict[str, Any], planexs: str | None = "0.2.0") -> dict[str, Any]:
    """A stored document with just the two parts that checking reads."""
    result: dict[str, Any] = {"manifest": list(entries)}
    if planexs is not None:
        result["reproducibility"] = {"planexs_version": planexs}
    return result


def refusal(stored: dict[str, Any]) -> RegistryError:
    """The error that checking `stored` raises; the test fails if there is none."""
    with pytest.raises(RegistryError) as raised:
        checkManifest(stored, where=WHERE)
    return raised.value


class World:
    """The packages that are installed, and what they declare, for one test."""

    def __init__(self) -> None:
        self.versions: dict[str, str] = {"planexs": "0.2.0"}
        self.entryPoints: dict[str, list[EntryPoint]] = {}

    def install(self, package: str, version: str, *pluginEntryPoints: str) -> None:
        """Installs `package`, with an entry point in the plugin group for each given name."""
        self.versions[package] = version
        self.entryPoints[package] = [
            EntryPoint(name=name, value=f"{package}.plugin", group=PLUGIN_GROUP)
            for name in pluginEntryPoints
        ]

    def distribution(self, package: str) -> SimpleNamespace:
        return SimpleNamespace(entry_points=self.entryPoints.get(package, []))


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    """A pretend environment: only planexs 0.2.0 is installed, and the test adds to it."""
    pretend = World()
    monkeypatch.setattr(
        "planexs.persistence.checkManifest.installedVersion",
        lambda package: pretend.versions.get(package, NOT_INSTALLED),
    )
    monkeypatch.setattr("planexs.persistence.checkManifest.distribution", pretend.distribution)
    return pretend


class TestAManifestThatIsComplete:
    def test_the_components_of_a_problem_are_all_registered(self) -> None:
        stored = document(*[item.model_dump() for item in LOADABLE_MANIFEST])

        checkManifest(stored, where=WHERE)

    def test_an_empty_manifest_has_nothing_missing(self) -> None:
        checkManifest(document(), where=WHERE)

    def test_a_plugin_that_is_not_installed_is_no_problem_if_its_component_is_registered(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        defineFake("fake_repository_v1")
        stored = document(
            entry(
                "fake_repository_v1",
                kind="repository",
                plugin=True,
                distribution="planexs-surely-not-installed",
                version="1.0",
            )
        )

        checkManifest(stored, where=WHERE)


class TestAMissingComponentOfPlanexs:
    def test_the_message_names_the_component_and_says_where_it_comes_from(
        self, world: World
    ) -> None:
        error = refusal(document(entry("ghost")))

        assert str(error) == (
            "Cannot load snapshot file 'study.json': the study uses a component that is not "
            "registered here.\n"
            "  - parameter 'ghost': a component of planexs\n"
            "Component: parameter 'ghost'\n"
            "Field: manifest[0]\n"
            "Suggestion: use the version of planexs that saved the study, or a newer one"
        )

    def test_it_is_a_registry_error(self, world: World) -> None:
        assert isinstance(refusal(document(entry("ghost"))), RegistryError)

    def test_another_version_of_planexs_is_pointed_out(self, world: World) -> None:
        error = refusal(document(entry("ghost"), planexs="0.3.0"))

        assert error.message.endswith(
            "  - parameter 'ghost': a component of planexs; the study was saved with planexs "
            "0.3.0 and this is planexs 0.2.0"
        )

    def test_the_same_version_of_planexs_is_not_blamed(self, world: World) -> None:
        error = refusal(document(entry("ghost"), planexs="0.2.0"))

        assert "saved with" not in error.message

    def test_a_document_that_does_not_say_its_version_is_not_blamed_either(
        self, world: World
    ) -> None:
        error = refusal(document(entry("ghost"), planexs=None))

        assert error.message.endswith("  - parameter 'ghost': a component of planexs")

    @pytest.mark.parametrize("version", [None, "", 3, ["0.3.0"]], ids=repr)
    def test_a_version_that_is_not_text_is_ignored(self, world: World, version: Any) -> None:
        stored = document(entry("ghost"), planexs=None)
        stored["reproducibility"] = {"planexs_version": version}

        assert "saved with" not in refusal(stored).message

    def test_a_reproducibility_record_that_is_not_an_object_is_ignored(
        self, world: World
    ) -> None:
        stored = document(entry("ghost"), planexs=None)
        stored["reproducibility"] = "0.3.0"

        assert "saved with" not in refusal(stored).message

    def test_a_name_that_exists_under_another_kind_is_still_missing(
        self, world: World
    ) -> None:
        # `linear` is a constraint, not a parameter.
        error = refusal(document(entry("linear", kind="parameter")))

        assert error.component == "parameter 'linear'"


class TestAMissingComponentOfAPlugin:
    def test_a_plugin_that_is_not_installed_is_named_with_its_version(
        self, world: World
    ) -> None:
        error = refusal(document(pluginEntry("ghost", "planexs-extras", "1.4.0")))

        assert str(error) == (
            "Cannot load snapshot file 'study.json': the study uses a component that is not "
            "registered here.\n"
            "  - parameter 'ghost': provided by the plugin planexs-extras 1.4.0, which is not "
            "installed here\n"
            "Component: parameter 'ghost'\n"
            "Field: manifest[0]\n"
            "Suggestion: install the plugins named above and load them with loadPlugins()"
        )

    def test_a_plugin_whose_version_was_not_recorded_is_named_without_it(
        self, world: World
    ) -> None:
        error = refusal(document(pluginEntry("ghost", "planexs-extras", None)))

        assert error.message.endswith(
            "  - parameter 'ghost': provided by the plugin planexs-extras, which is not "
            "installed here"
        )

    def test_a_plugin_that_could_not_be_identified_says_so(self, world: World) -> None:
        error = refusal(document(pluginEntry("ghost", None, None)))

        assert error.message.endswith(
            "  - parameter 'ghost': provided by a plugin that could not be identified when "
            "the study was saved"
        )
        assert (
            error.suggestion
            == "install the plugins named above and load them with loadPlugins()"
        )

    def test_the_planexs_version_is_not_mentioned_for_a_component_of_a_plugin(
        self, world: World
    ) -> None:
        error = refusal(
            document(pluginEntry("ghost", "planexs-extras", "1.4.0"), planexs="0.3.0")
        )

        assert "planexs 0.3.0" not in error.message


class TestThePluginHintWhenTheEntryPointIsKnown:
    def test_an_installed_plugin_with_an_entry_point_is_to_be_loaded(
        self, world: World
    ) -> None:
        world.install("planexs-extras", "1.4.0", "extras")

        error = refusal(document(pluginEntry("ghost", "planexs-extras", "1.4.0")))

        assert str(error) == (
            "Cannot load snapshot file 'study.json': the study uses a component that is not "
            "registered here.\n"
            "  - parameter 'ghost': provided by the plugin planexs-extras 1.4.0; it is "
            "installed (1.4.0) and declares the plugin entry point 'extras': load it with "
            "loadPlugins(), and if the component is still missing, this version does not "
            "provide it\n"
            "Component: parameter 'ghost'\n"
            "Field: manifest[0]\n"
            "Suggestion: install the plugins named above and load them with loadPlugins()"
        )

    def test_every_entry_point_is_listed_in_order(self, world: World) -> None:
        world.install("planexs-extras", "1.4.0", "zeta", "alpha")

        error = refusal(document(pluginEntry("ghost", "planexs-extras", "1.4.0")))

        assert "declares the plugin entry point 'alpha', 'zeta': load it" in error.message

    def test_an_entry_point_of_another_group_is_not_a_plugin_entry_point(
        self, world: World
    ) -> None:
        world.install("planexs-extras", "1.4.0")
        world.entryPoints["planexs-extras"] = [
            EntryPoint(name="tool", value="planexs_extras.cli:main", group="console_scripts")
        ]

        error = refusal(document(pluginEntry("ghost", "planexs-extras", "1.4.0")))

        assert "declares no plugin entry point" in error.message
        assert "'tool'" not in error.message

    def test_an_installed_plugin_without_an_entry_point_is_to_be_imported(
        self, world: World
    ) -> None:
        world.install("planexs-extras", "1.4.0")

        error = refusal(document(pluginEntry("ghost", "planexs-extras", "1.4.0")))

        assert error.message.endswith(
            "  - parameter 'ghost': provided by the plugin planexs-extras 1.4.0; it is "
            "installed (1.4.0) but declares no plugin entry point: import the module that "
            "registers the component, or pass it to loadPlugins(modules=...)"
        )

    def test_another_installed_version_is_pointed_out(self, world: World) -> None:
        world.install("planexs-extras", "1.5.0", "extras")

        error = refusal(document(pluginEntry("ghost", "planexs-extras", "1.4.0")))

        assert "it is installed (1.5.0, the study used 1.4.0) and declares" in error.message

    def test_a_version_that_was_not_recorded_is_not_compared(self, world: World) -> None:
        world.install("planexs-extras", "1.5.0", "extras")

        error = refusal(document(pluginEntry("ghost", "planexs-extras", None)))

        assert "it is installed (1.5.0) and declares" in error.message
        assert "the study used" not in error.message

    @pytest.mark.parametrize(
        "failure", [PackageNotFoundError("planexs-extras"), ValueError("bad name")], ids=repr
    )
    def test_a_distribution_that_cannot_be_read_has_no_entry_points(
        self, world: World, monkeypatch: pytest.MonkeyPatch, failure: Exception
    ) -> None:
        # Installed according to the version lookup, but its metadata cannot be read.
        world.install("planexs-extras", "1.4.0", "extras")

        def unreadable(package: str) -> SimpleNamespace:
            raise failure

        monkeypatch.setattr("planexs.persistence.checkManifest.distribution", unreadable)

        error = refusal(document(pluginEntry("ghost", "planexs-extras", "1.4.0")))

        assert "declares no plugin entry point" in error.message


class TestWithTheRealEnvironment:
    def test_a_package_that_is_installed_and_has_no_entry_point(self) -> None:
        # pydantic is installed (planexs needs it) and is not a planexs plugin.
        installed = importlib.metadata.version("pydantic")

        error = refusal(document(pluginEntry("ghost", "pydantic", "1.0")))

        assert error.message.endswith(
            f"  - parameter 'ghost': provided by the plugin pydantic 1.0; it is installed "
            f"({installed}, the study used 1.0) but declares no plugin entry point: import "
            "the module that registers the component, or pass it to loadPlugins(modules=...)"
        )

    def test_a_package_that_is_not_installed(self) -> None:
        error = refusal(document(pluginEntry("ghost", "planexs-surely-not-installed", "2.0")))

        assert error.message.endswith(
            "  - parameter 'ghost': provided by the plugin planexs-surely-not-installed 2.0, "
            "which is not installed here"
        )

    def test_a_component_of_planexs_is_told_the_real_version(self) -> None:
        installed = importlib.metadata.version("planexs")

        error = refusal(document(entry("ghost"), planexs="0.0.1"))

        assert error.message.endswith(
            f"a component of planexs; the study was saved with planexs 0.0.1 and this is "
            f"planexs {installed}"
        )


class TestSeveralMissingComponents:
    def test_they_are_all_reported_together_in_the_order_of_the_manifest(
        self, world: World
    ) -> None:
        world.install("planexs-extras", "1.4.0", "extras")
        stored = document(
            entry("range"),  # registered
            pluginEntry("ghost", "planexs-extras", "1.4.0"),
            entry("specter", kind="constraint"),
            pluginEntry("phantom", "planexs-other", "0.9"),
        )

        error = refusal(stored)

        assert str(error) == (
            "Cannot load snapshot file 'study.json': the study uses 3 components that are "
            "not registered here.\n"
            "  - parameter 'ghost': provided by the plugin planexs-extras 1.4.0; it is "
            "installed (1.4.0) and declares the plugin entry point 'extras': load it with "
            "loadPlugins(), and if the component is still missing, this version does not "
            "provide it\n"
            "  - constraint 'specter': a component of planexs\n"
            "  - parameter 'phantom': provided by the plugin planexs-other 0.9, which is not "
            "installed here\n"
            "Field: manifest\n"
            "Suggestion: install the plugins named above and load them with loadPlugins(); "
            "use the version of planexs that saved the study, or a newer one"
        )

    def test_no_single_component_is_named_when_there_are_several(self, world: World) -> None:
        error = refusal(document(entry("ghost"), entry("specter")))

        assert error.component is None
        assert error.field_path == "manifest"

    def test_two_entries_of_the_same_plugin_are_both_reported(self, world: World) -> None:
        error = refusal(
            document(
                pluginEntry("ghost", "planexs-extras", "1.4.0"),
                pluginEntry("specter", "planexs-extras", "1.4.0"),
            )
        )

        assert "the study uses 2 components that are not registered here." in error.message
        assert "'ghost'" in error.message
        assert "'specter'" in error.message

    def test_the_advice_is_only_for_what_is_missing(self, world: World) -> None:
        planexsOnly = refusal(document(entry("ghost"), entry("specter")))
        pluginsOnly = refusal(
            document(
                pluginEntry("ghost", "planexs-extras", "1"), pluginEntry("specter", None, None)
            )
        )

        assert planexsOnly.suggestion == (
            "use the version of planexs that saved the study, or a newer one"
        )
        assert pluginsOnly.suggestion == (
            "install the plugins named above and load them with loadPlugins()"
        )


class TestOnlyOneMissingComponent:
    def test_the_field_path_is_the_position_in_the_manifest(self, world: World) -> None:
        error = refusal(document(entry("range"), entry("choice"), entry("ghost")))

        assert error.component == "parameter 'ghost'"
        assert error.field_path == "manifest[2]"


class TestAKindThatIsNotDefined:
    def test_it_is_said_so_next_to_the_component(self, world: World) -> None:
        error = refusal(document(entry("x", kind="widget")))

        assert str(error) == (
            "Cannot load snapshot file 'study.json': the study uses a component that is not "
            "registered here.\n"
            "  - widget 'x' (no kind 'widget' is defined here): a component of planexs\n"
            "Component: widget 'x'\n"
            "Field: manifest[0]\n"
            "Suggestion: use the version of planexs that saved the study, or a newer one"
        )

    def test_it_is_reported_with_the_components_that_are_missing_from_a_kind(
        self, world: World
    ) -> None:
        error = refusal(document(entry("x", kind="widget"), entry("ghost")))

        assert "  - widget 'x' (no kind 'widget' is defined here): " in error.message
        assert "  - parameter 'ghost': " in error.message
        assert "(no kind 'parameter'" not in error.message


class TestAManifestThatTheSchemaReports:
    """Not for this check to report: the schema does, with the path of the field."""

    @pytest.mark.parametrize(
        "manifest",
        ["ghost", {"kind": "parameter", "name": "ghost"}, 3, None],
        ids=["text", "object", "number", "null"],
    )
    def test_a_manifest_that_is_not_a_list_is_skipped(self, manifest: Any) -> None:
        checkManifest({"manifest": manifest}, where=WHERE)

    def test_a_document_without_a_manifest_is_skipped(self) -> None:
        checkManifest({}, where=WHERE)

    @pytest.mark.parametrize(
        "item",
        [
            42,
            "ghost",
            {"kind": "parameter"},
            {"name": "ghost"},
            {"kind": "parameter", "name": "ghost", "plugin": "extras"},
            {"kind": "parameter", "name": "ghost", "plugin": None, "extra": 1},
            {"kind": 1, "name": "ghost", "plugin": None},
            {"kind": "parameter", "name": "os.system('x')", "plugin": None},
            {"kind": "evil.module", "name": "ghost", "plugin": None},
        ],
        ids=[
            "number",
            "text",
            "no name",
            "no kind",
            "bad plugin",
            "unknown field",
            "bad kind",
            "name that is no name",
            "kind that is no name",
        ],
    )
    def test_an_entry_that_is_not_valid_is_skipped(self, item: Any) -> None:
        checkManifest({"manifest": [item]}, where=WHERE)

    def test_a_valid_entry_beside_an_invalid_one_is_still_reported_at_its_position(
        self, world: World
    ) -> None:
        error = refusal({"manifest": [42, entry("range"), {"kind": "x"}, entry("ghost")]})

        assert error.component == "parameter 'ghost'"
        assert error.field_path == "manifest[3]"


class TestNothingOfTheDocumentIsRun:
    def test_no_module_is_imported_and_no_plugin_is_loaded(
        self, world: World, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        world.install("planexs-extras", "1.4.0", "extras")

        def forbidden(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("checking the manifest must not import or load anything")

        monkeypatch.setattr("planexs.core.loadPlugins.loadPlugins", forbidden)
        monkeypatch.setattr(importlib, "import_module", forbidden)
        # The distribution and the version are free text taken from a file: only printed.
        stored = document(
            pluginEntry("ghost", "planexs-extras", "1.4.0"),
            pluginEntry("specter", "os.system('x'); import os", "__import__('os')"),
        )

        error = refusal(stored)

        assert "  - parameter 'ghost': provided by the plugin planexs-extras 1.4.0; " in (
            error.message
        )
        assert (
            "  - parameter 'specter': provided by the plugin os.system('x'); import os "
            "__import__('os'), which is not installed here" in error.message
        )


class TestTheDefaultTableIsTheOneThatIsChecked:
    def test_a_component_registered_in_the_process_is_found(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        stored = document(entry("fake_repository_v1", kind="repository"))
        assert refusal(stored).component == "repository 'fake_repository_v1'"

        defineFake("fake_repository_v1")

        checkManifest(stored, where=WHERE)
