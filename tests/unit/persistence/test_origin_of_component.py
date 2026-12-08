"""Unit tests for `originOfComponent` (roadmap task P8-04, ADR-0014 decision 5): which plugin
provided a registered component, so that the manifest of a snapshot can name it.

A component is placed by the module of the code that builds it. The metadata of the installed
distributions is replaced by a table in the tests that need a distribution, so that no test
depends on the packages of the machine that runs it.
"""

from __future__ import annotations

import functools
from typing import Any

import pytest

from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.KindTable import KindTable
from planexs.domain.Observation import Observation
from planexs.persistence.originOfComponent import originOfComponent
from planexs.persistence.PluginOrigin import PluginOrigin
from planexs.policies.RandomPolicyConfig import RandomPolicyConfig

THIS_MODULE = __name__


class LocalConfig(RandomPolicyConfig):
    """A schema that lives in this module, which is not planexs's."""


class ByInstance:
    """A callable builder that reports no module of its own."""

    __module__ = None  # type: ignore[assignment]

    def __call__(self, config: Any) -> Any:
        return config


class ByNoModule:
    """A callable builder that reports an empty module."""

    __module__ = ""

    def __call__(self, config: Any) -> Any:
        return config


class LocalObservation(Observation):
    """A subclass of a class of planexs, in a module that is not planexs's."""


def localFunction(config: Any) -> Any:
    """A function builder that lives in this module."""
    return config


def entryOf(builder: Any, schema: type = LocalConfig) -> ComponentEntry:
    return ComponentEntry(
        name="local_v1", builder=builder, config_schema=schema, description="A local entry."
    )


class Distributions:
    """The installed distributions, and the packages each provides, for one test."""

    def __init__(self) -> None:
        self.provides: dict[str, list[str]] = {}
        self.versions: dict[str, str] = {}


@pytest.fixture
def distributions(monkeypatch: pytest.MonkeyPatch) -> Distributions:
    """A pretend environment, empty: the test fills in what it needs."""
    pretend = Distributions()
    monkeypatch.setattr(
        "planexs.persistence.originOfComponent.packages_distributions",
        lambda: pretend.provides,
    )
    monkeypatch.setattr(
        "planexs.persistence.originOfComponent.installedVersion",
        lambda package: pretend.versions.get(package, "not installed"),
    )
    return pretend


class TestTheComponentsOfPlanexs:
    def test_every_registered_component_of_planexs_has_no_plugin(self) -> None:
        # Everything that the registries hold when planexs is imported is planexs's.
        import planexs
        import planexs.policies.RandomPolicyConfig  # noqa: F401

        table = KindTable.default()
        checked = 0
        for kind in table.kinds():
            for name in table.registry(kind).names():
                assert originOfComponent(table.registry(kind).lookup(name)) is None, (
                    kind,
                    name,
                )
                checked += 1

        assert checked > 0

    def test_a_class_of_planexs_is_placed_by_its_module(self) -> None:
        assert originOfComponent(entryOf(Observation, Observation)) is None

    def test_a_classmethod_of_a_class_of_planexs_is_placed_by_the_class(self) -> None:
        assert originOfComponent(entryOf(Observation.model_validate, Observation)) is None

    def test_a_partial_of_a_class_of_planexs_is_placed_by_the_class(self) -> None:
        assert originOfComponent(entryOf(functools.partial(Observation, values={}))) is None


class TestTheComponentsOfAPlugin:
    def test_a_component_of_a_distribution_that_provides_its_package(
        self, distributions: Distributions
    ) -> None:
        distributions.provides[THIS_MODULE] = ["planexs-extras"]
        distributions.versions["planexs-extras"] = "1.4.0"

        origin = originOfComponent(entryOf(localFunction))

        assert origin == PluginOrigin(distribution="planexs-extras", version="1.4.0")

    def test_the_package_is_the_first_part_of_the_dotted_module(
        self, distributions: Distributions
    ) -> None:
        # The module of the function is `test_origin_of_component`: say it is in a package.
        localFunction.__module__ = "extras_pkg.sub.module"
        try:
            distributions.provides["extras_pkg"] = ["planexs-extras"]
            distributions.versions["planexs-extras"] = "2.0"

            origin = originOfComponent(entryOf(localFunction))
        finally:
            localFunction.__module__ = THIS_MODULE

        assert origin == PluginOrigin(distribution="planexs-extras", version="2.0")

    def test_a_distribution_listed_twice_is_one_distribution(
        self, distributions: Distributions
    ) -> None:
        distributions.provides[THIS_MODULE] = ["planexs-extras", "planexs-extras"]
        distributions.versions["planexs-extras"] = "1.4.0"

        assert originOfComponent(entryOf(localFunction)) == PluginOrigin(
            distribution="planexs-extras", version="1.4.0"
        )

    @pytest.mark.parametrize(
        "module",
        ["planexs_extras.plugin", "planexs_extras", "planexsextras.plugin", "xplanexs"],
    )
    def test_a_package_that_only_starts_like_planexs_is_a_plugin(
        self, distributions: Distributions, module: str
    ) -> None:
        # A plugin is likely to be named after what it extends, and is not planexs for it.
        package = module.partition(".")[0]
        distributions.provides[package] = ["planexs-extras"]
        distributions.versions["planexs-extras"] = "1.4.0"
        localFunction.__module__ = module
        try:
            origin = originOfComponent(entryOf(localFunction))
        finally:
            localFunction.__module__ = THIS_MODULE

        assert origin == PluginOrigin(distribution="planexs-extras", version="1.4.0")

    def test_a_module_that_no_distribution_provides_is_a_plugin_that_is_not_known(
        self, distributions: Distributions
    ) -> None:
        assert originOfComponent(entryOf(localFunction)) == PluginOrigin(
            distribution=None, version=None
        )

    def test_a_package_that_two_distributions_provide_is_not_guessed(
        self, distributions: Distributions
    ) -> None:
        distributions.provides[THIS_MODULE] = ["planexs-extras", "planexs-other"]
        distributions.versions.update({"planexs-extras": "1.4.0", "planexs-other": "0.1"})

        assert originOfComponent(entryOf(localFunction)) == PluginOrigin(
            distribution=None, version=None
        )

    def test_a_distribution_whose_version_cannot_be_read_is_named_without_one(
        self, distributions: Distributions
    ) -> None:
        distributions.provides[THIS_MODULE] = ["planexs-extras"]

        assert originOfComponent(entryOf(localFunction)) == PluginOrigin(
            distribution="planexs-extras", version=None
        )

    def test_it_is_a_plugin_even_when_nothing_at_all_is_known(
        self, distributions: Distributions
    ) -> None:
        # A script or a notebook: not planexs's, and not from any distribution.
        origin = originOfComponent(entryOf(localFunction))

        assert origin is not None


class TestHowTheModuleOfAComponentIsFound:
    @pytest.fixture(autouse=True)
    def extras(self, distributions: Distributions) -> None:
        distributions.provides[THIS_MODULE] = ["planexs-extras"]
        distributions.versions["planexs-extras"] = "1.4.0"

    EXTRAS = PluginOrigin(distribution="planexs-extras", version="1.4.0")

    def test_a_class(self) -> None:
        assert originOfComponent(entryOf(LocalObservation, Observation)) == self.EXTRAS

    def test_a_function(self) -> None:
        assert originOfComponent(entryOf(localFunction, Observation)) == self.EXTRAS

    def test_a_partial_of_a_function(self) -> None:
        builder = functools.partial(localFunction, extra=1)

        assert originOfComponent(entryOf(builder, Observation)) == self.EXTRAS

    def test_a_partial_of_a_partial(self) -> None:
        builder = functools.partial(functools.partial(localFunction, a=1), b=2)

        assert originOfComponent(entryOf(builder, Observation)) == self.EXTRAS

    def test_a_partial_of_a_partial_that_python_does_not_merge(self) -> None:
        # Python merges `partial(partial(f))` into one, unless the inner one has an attribute
        # of its own: then two levels are really there, and the module is the function's.
        inner = functools.partial(localFunction, a=1)
        inner.label = "built"  # type: ignore[attr-defined]
        builder = functools.partial(inner, b=2)
        assert builder.func is inner

        assert originOfComponent(entryOf(builder, Observation)) == self.EXTRAS

    def test_a_classmethod_belongs_to_the_class_it_is_taken_from(self) -> None:
        # `model_validate` is defined in pydantic and taken from a class of this module.
        assert originOfComponent(entryOf(LocalObservation.model_validate, Observation)) == (
            self.EXTRAS
        )

    def test_the_schema_stands_in_for_a_builder_that_names_no_module(self) -> None:
        assert originOfComponent(entryOf(ByInstance(), LocalConfig)) == self.EXTRAS

    def test_a_builder_and_a_schema_that_name_no_module_are_not_planexs(self) -> None:
        schema = LocalConfig
        original = schema.__module__
        try:
            schema.__module__ = ""
            origin = originOfComponent(entryOf(ByNoModule(), schema))
        finally:
            schema.__module__ = original

        assert origin == PluginOrigin(distribution=None, version=None)

    def test_a_builder_of_planexs_with_a_schema_of_a_plugin_is_placed_by_the_builder(
        self,
    ) -> None:
        assert originOfComponent(entryOf(Observation, LocalConfig)) is None

    def test_a_builder_of_a_plugin_with_a_schema_of_planexs_is_placed_by_the_builder(
        self,
    ) -> None:
        assert originOfComponent(entryOf(localFunction, RandomPolicyConfig)) == self.EXTRAS

    def test_a_builder_that_names_no_module_falls_back_to_a_schema_of_planexs(self) -> None:
        assert originOfComponent(entryOf(ByInstance(), RandomPolicyConfig)) is None
