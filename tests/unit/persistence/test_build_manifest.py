"""Unit tests for `buildManifest` (roadmap task P8-04, specification 5.11, ADR-0014 decision
5): the manifest of a study lists each registered component in use once, with the plugin that
provided it.

The components that are not part of the problem are given as their kind and their
configuration, the way a study holds them, and the ones nested inside are found from the
configuration. The configurations here are small models shaped like the real ones, with the
registered names of real components, because the manifest reads the `type` of each and the
kind that its field declares and builds nothing.
"""

from __future__ import annotations

from typing import Annotated, Literal

import pytest
from pydantic import Field
from snapshot_cases import LOADABLE_MANIFEST, loadableSnapshot, problem

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ComponentOf import ComponentOf
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.persistence.buildManifest import buildManifest
from planexs.persistence.ManifestEntry import ManifestEntry
from planexs.persistence.PluginOrigin import PluginOrigin
from planexs.policies.RandomPolicyConfig import RandomPolicyConfig


class MaternConfig(ComponentConfig):
    type: Literal["matern_v1"] = "matern_v1"


class RbfConfig(ComponentConfig):
    type: Literal["rbf_v1"] = "rbf_v1"


class GpConfig(ComponentConfig):
    """A surrogate that holds a kernel: two components deep with the policy around it."""

    type: Literal["single_task_gp_v1"] = "single_task_gp_v1"
    kernel: Annotated[ComponentConfig, ComponentOf("kernel")] = Field(
        default_factory=MaternConfig  # type: ignore[arg-type]
    )


class SobolConfig(ComponentConfig):
    type: Literal["sobol_v1"] = "sobol_v1"


class ComposedConfig(ComponentConfig):
    """A policy that holds a design and a surrogate, and a list of kernels to compare."""

    type: Literal["composed_v1"] = "composed_v1"
    design: Annotated[ComponentConfig, ComponentOf("design")] = Field(
        default_factory=SobolConfig  # type: ignore[arg-type]
    )
    surrogate: Annotated[ComponentConfig, ComponentOf("surrogate")] = Field(
        default_factory=GpConfig  # type: ignore[arg-type]
    )
    alternatives: list[Annotated[ComponentConfig, ComponentOf("kernel")]] = Field(
        default_factory=list
    )


def entry(kind: str, name: str, plugin: PluginOrigin | None = None) -> ManifestEntry:
    return ManifestEntry(kind=kind, name=name, plugin=plugin)


def pairs(manifest: tuple[ManifestEntry, ...]) -> list[tuple[str, str]]:
    return [(item.kind, item.name) for item in manifest]


class TestTheProblem:
    def test_its_parameters_constraints_and_outcomes_are_in_use(self) -> None:
        manifest = buildManifest(problem(), [])

        assert manifest == LOADABLE_MANIFEST

    def test_each_type_is_listed_once_however_many_parameters_have_it(self) -> None:
        # The problem has two ranges and an integer (a range too): one entry.
        assert pairs(buildManifest(problem(), [])).count(("parameter", "range")) == 1

    def test_a_component_of_planexs_has_no_plugin(self) -> None:
        assert {item.plugin for item in buildManifest(problem(), [])} == {None}

    def test_the_manifest_can_be_stored_in_a_snapshot(self) -> None:
        manifest = buildManifest(problem(), [])

        snapshot = loadableSnapshot(manifest=list(manifest))

        assert tuple(snapshot.manifest) == manifest


class TestTheComponentsOfTheStudy:
    def test_a_component_is_listed_under_the_kind_it_is_given(self) -> None:
        manifest = buildManifest(problem(), [("design", SobolConfig())])

        assert ("design", "sobol_v1") in pairs(manifest)

    def test_the_components_that_it_holds_are_listed_under_the_kinds_its_fields_declare(
        self,
    ) -> None:
        manifest = buildManifest(problem(), [("policy", ComposedConfig())])

        assert set(pairs(manifest)) - set(pairs(LOADABLE_MANIFEST)) == {
            ("policy", "composed_v1"),
            ("design", "sobol_v1"),
            ("surrogate", "single_task_gp_v1"),
            ("kernel", "matern_v1"),
        }

    def test_a_component_inside_a_list_is_found(self) -> None:
        policy = ComposedConfig(alternatives=[{"type": "rbf_v1"}])  # type: ignore[list-item]

        manifest = buildManifest(problem(), [("policy", policy)])

        assert ("kernel", "rbf_v1") in pairs(manifest)

    def test_a_pair_used_twice_is_listed_once(self) -> None:
        policy = ComposedConfig(
            alternatives=[{"type": "matern_v1"}, {"type": "matern_v1"}]  # type: ignore[list-item]
        )
        components = [("policy", policy), ("design", SobolConfig()), ("policy", policy)]

        manifest = buildManifest(problem(), components)

        assert pairs(manifest).count(("kernel", "matern_v1")) == 1
        assert pairs(manifest).count(("design", "sobol_v1")) == 1
        assert pairs(manifest).count(("policy", "composed_v1")) == 1

    def test_the_same_name_under_two_kinds_is_two_entries(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        # A plugin may register a name that another kind already has: the pair is the key.
        sobol = isolatedRepositoryKind.registry("design").lookup("sobol_v1")
        isolatedRepositoryKind.registry("kernel").register(sobol)

        both = [("design", SobolConfig()), ("kernel", SobolConfig())]

        manifest = buildManifest(problem(), both)

        assert [pair for pair in pairs(manifest) if pair[1] == "sobol_v1"] == [
            ("design", "sobol_v1"),
            ("kernel", "sobol_v1"),
        ]

    def test_it_is_sorted_by_kind_and_then_by_name_whatever_the_order_given(self) -> None:
        components = [
            ("policy", ComposedConfig()),
            ("design", SobolConfig()),
            ("kernel", RbfConfig()),
            ("kernel", MaternConfig()),
        ]

        forwards = buildManifest(problem(), components)
        backwards = buildManifest(problem(), list(reversed(components)))

        assert forwards == backwards
        assert pairs(forwards) == sorted(pairs(forwards))

    def test_a_generator_of_components_is_accepted(self) -> None:
        manifest = buildManifest(problem(), (item for item in [("design", SobolConfig())]))

        assert ("design", "sobol_v1") in pairs(manifest)


class TestWithTheRealConfigurations:
    def test_a_random_policy_and_its_design(self) -> None:
        manifest = buildManifest(problem(), [("policy", RandomPolicyConfig())])

        assert set(pairs(manifest)) - set(pairs(LOADABLE_MANIFEST)) == {
            ("policy", "random_policy_v1"),
            ("design", "random_v1"),
        }

    def test_an_optimize_goal(self) -> None:
        goal = OptimizeGoalConfig(outcomes={"yield": "maximize"})

        manifest = buildManifest(problem(), [("goal", goal)])

        assert ("goal", "optimize_v1") in pairs(manifest)

    def test_none_of_them_has_a_plugin(self) -> None:
        components = [
            ("goal", OptimizeGoalConfig(outcomes={"yield": "maximize"})),
            ("policy", RandomPolicyConfig()),
        ]

        assert {item.plugin for item in buildManifest(problem(), components)} == {None}


class TestThePluginOfEachComponent:
    def test_it_is_what_the_origin_of_the_component_says(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        origin = PluginOrigin(distribution="planexs-extras", version="1.4.0")
        asked: list[str] = []

        def originOf(found: object) -> PluginOrigin | None:
            name = found.name  # type: ignore[attr-defined]
            asked.append(name)
            return origin if name == "sobol_v1" else None

        monkeypatch.setattr("planexs.persistence.buildManifest.originOfComponent", originOf)

        manifest = buildManifest(
            problem(), [("design", SobolConfig()), ("kernel", RbfConfig())]
        )

        byName = {item.name: item.plugin for item in manifest}
        assert byName["sobol_v1"] == origin
        assert byName["rbf_v1"] is None
        assert byName["linear"] is None
        assert sorted(asked) == sorted(item.name for item in manifest)

    def test_a_component_registered_by_a_plugin_names_it(
        self, isolatedRepositoryKind: KindTable, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A distribution that provides the module of the fakes of the tests.
        monkeypatch.setattr(
            "planexs.persistence.originOfComponent.packages_distributions",
            lambda: {"repository_fakes": ["planexs-extras"]},
        )
        monkeypatch.setattr(
            "planexs.persistence.originOfComponent.installedVersion", lambda package: "1.4.0"
        )
        from repository_fakes import defineFake

        defineFake("fake_repository_v1")

        class FakeConfig(ComponentConfig):
            type: Literal["fake_repository_v1"] = "fake_repository_v1"

        manifest = buildManifest(problem(), [("repository", FakeConfig())])

        assert (
            entry(
                "repository",
                "fake_repository_v1",
                PluginOrigin(distribution="planexs-extras", version="1.4.0"),
            )
            in manifest
        )


class TestAComponentThatIsNotRegistered:
    def test_a_name_that_no_registry_holds_is_an_error(self) -> None:
        class Ghost(ComponentConfig):
            type: Literal["ghost_v1"] = "ghost_v1"

        with pytest.raises(RegistryError, match="Unknown design 'ghost_v1'"):
            buildManifest(problem(), [("design", Ghost())])

    def test_a_kind_that_is_not_defined_is_an_error(self) -> None:
        with pytest.raises(RegistryError, match="Unknown component kind 'widget'"):
            buildManifest(problem(), [("widget", SobolConfig())])

    def test_a_nested_component_that_is_not_registered_is_an_error(self) -> None:
        class Ghost(ComponentConfig):
            type: Literal["ghost_v1"] = "ghost_v1"

        # Validation refuses an unregistered name, so a configuration that has one is built
        # without it: a bug of the caller, and the manifest says so instead of storing it.
        policy = ComposedConfig.model_construct(alternatives=[Ghost()])

        with pytest.raises(RegistryError, match="Unknown kernel 'ghost_v1'"):
            buildManifest(problem(), [("policy", policy)])
