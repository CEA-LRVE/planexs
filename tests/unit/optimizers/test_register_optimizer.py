"""Unit tests for `registerOptimizer` (roadmap task P5-11, specification 5.12, 6, 10.6).

What is tested: what a registration stores, and everything that makes it fail (and that a
failure leaves nothing behind).
"""

from __future__ import annotations

from typing import Literal

import pytest
import torch
from optimizer_fakes import defineFake, fakeConfig, makeContext
from pydantic import Field
from torch import Tensor

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.core.resolveComponent import resolveComponent
from planexs.optimizers.AbstractOptimizer import AbstractOptimizer
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.optimizerRegistry import optimizerRegistry
from planexs.optimizers.registerOptimizer import registerOptimizer


class Config(ComponentConfig):
    """A configuration whose `type` is pinned to `plain_v1`."""

    type: Literal["plain_v1"] = Field(default="plain_v1", description="The name, plain_v1.")


class Plain(AbstractOptimizer[Config]):
    """An optimizer that is registered by the tests, and never asked to search."""

    def maximize(self, context: OptimizerContext, n: int) -> Tensor:
        raise AssertionError("not called")


class TestWhatARegistrationStores:
    def test_the_entry_holds_the_name_the_schema_the_description_and_the_tags(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        cls = defineFake(
            "stored_v1",
            description="Searches the relaxed space.",
            needs=frozenset({"acquisition:differentiable"}),
            supports=frozenset({"constraints:linear", "constraints:nonlinear"}),
        )

        entry = optimizerRegistry().lookup("stored_v1")

        assert entry.name == "stored_v1"
        assert entry.description == "Searches the relaxed space."
        assert entry.needs == {"acquisition:differentiable"}
        assert entry.supports == {"constraints:linear", "constraints:nonlinear"}
        assert issubclass(entry.config_schema, ComponentConfig)
        assert entry.config_schema.model_fields["type"].default == "stored_v1"
        assert entry.builder(entry.config_schema()).__class__ is cls

    def test_the_entry_passes_the_rules_of_the_registry_contract(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        # The registry contract test runs these rules over every entry of the real kind. What
        # is held to them here is an entry made by the decorator from a fake, so that the rules
        # are checked on the mechanism and not only on the optimizers that happen to exist
        # (specification 6).
        defineFake(
            "contract_v1",
            needs=frozenset({"acquisition:differentiable"}),
            supports=frozenset({"space:conditional", "constraints:equality"}),
        )

        entry = optimizerRegistry().lookup("contract_v1")

        assert optimizerRegistry().isValidName(entry.name)
        assert issubclass(entry.config_schema, ComponentConfig)
        assert all(field.description for field in entry.config_schema.model_fields.values())
        assert all(
            tag in optimizerRegistry().vocabulary for tag in entry.needs | entry.supports
        )
        assert callable(entry.builder)
        assert entry.description.strip()
        assert entry.description.splitlines() == [entry.description]

    def test_the_decorator_returns_the_class_unchanged(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        decorated = registerOptimizer("plain_v1", config=Config, description="Plain.")(Plain)

        assert decorated is Plain

    def test_the_builder_of_the_entry_is_from_config(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        defineFake("made_v1")

        resolved = resolveComponent(
            optimizerRegistry(), {"type": "made_v1", "n_candidates": 8}
        )
        optimizer = resolved.entry.builder(resolved.config)

        assert isinstance(optimizer, AbstractOptimizer)
        assert optimizer.config is resolved.config
        assert optimizer.config.n_candidates == 8

    def test_a_configuration_that_names_the_optimizer_builds_one_that_optimizes(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        # The whole path of a configuration: a name, its settings, the registry, the object,
        # and a search from a context alone.
        defineFake("end_to_end_v1")

        resolved = resolveComponent(optimizerRegistry(), {"type": "end_to_end_v1"})
        result = resolved.entry.builder(resolved.config).optimize(makeContext(), 2)

        assert result.shape == (2, 2)
        assert result.dtype == torch.float64

    def test_a_name_with_a_version_suffix_is_valid(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        defineFake("botorch_relaxed_v2")

        assert "botorch_relaxed_v2" in optimizerRegistry()

    def test_two_optimizers_live_side_by_side(self, isolatedOptimizerKind: KindTable) -> None:
        defineFake("first_v1")
        defineFake("second_v1")

        assert optimizerRegistry().names() == ["first_v1", "second_v1"]

    def test_needs_and_supports_default_to_nothing(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        registerOptimizer("plain_v1", config=Config, description="Plain.")(Plain)

        entry = optimizerRegistry().lookup("plain_v1")
        assert entry.needs == frozenset()
        assert entry.supports == frozenset()

    def test_an_unknown_name_in_a_configuration_lists_the_registered_ones(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        defineFake("known_v1")

        # A name in a configuration is a configuration error, with the path of the field, and
        # not the registry error of a lookup by a caller.
        with pytest.raises(ConfigError) as caught:
            resolveComponent(optimizerRegistry(), {"type": "nope_v1"})

        assert "Unknown acquisition_optimizer type 'nope_v1'" in caught.value.message
        assert "known_v1" in caught.value.message
        assert caught.value.component == "acquisition_optimizer"
        assert caught.value.field_path == "type"

    def test_two_registrations_of_one_class_under_two_names_are_two_entries(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        class OtherConfig(ComponentConfig):
            """A second configuration, pinned to `other_v1`."""

            type: Literal["other_v1"] = Field(default="other_v1", description="The name.")

        registerOptimizer("plain_v1", config=Config, description="Plain.")(Plain)
        registerOptimizer("other_v1", config=OtherConfig, description="Other.")(Plain)

        assert optimizerRegistry().names() == ["other_v1", "plain_v1"]


class TestWhatMakesARegistrationFail:
    def test_a_name_that_is_taken_is_refused_and_the_first_entry_stays(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        first = defineFake("taken_v1", description="The first.")

        with pytest.raises(RegistryError, match="already registered"):
            defineFake("taken_v1", description="The second.")

        entry = optimizerRegistry().lookup("taken_v1")
        assert entry.description == "The first."
        assert entry.builder(entry.config_schema()).__class__ is first

    @pytest.mark.parametrize(
        "name", ["Upper_v1", "with space", "1leading", "", "trailing_", "a__b"]
    )
    def test_an_invalid_name_is_refused(
        self, name: str, isolatedOptimizerKind: KindTable
    ) -> None:
        with pytest.raises(RegistryError, match="not a valid component name"):
            defineFake(name)

        assert optimizerRegistry().names() == []

    def test_a_class_that_is_not_an_optimizer_is_refused(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        class NotAnOptimizer:
            pass

        with pytest.raises(RegistryError, match="not a subclass of AbstractOptimizer") as c:
            registerOptimizer("nope_v1", config=Config, description="No.")(NotAnOptimizer)  # type: ignore[type-var]

        assert c.value.component == "acquisition_optimizer 'nope_v1'"
        assert optimizerRegistry().names() == []

    def test_a_design_is_not_an_optimizer(self, isolatedOptimizerKind: KindTable) -> None:
        # The contracts of the kinds are not interchangeable, even where they look alike (a
        # design also receives the encoder, the constraints and a generator).
        from planexs.designs.AbstractDesign import AbstractDesign

        with pytest.raises(RegistryError, match="not a subclass of AbstractOptimizer"):
            registerOptimizer("nope_v1", config=Config, description="No.")(AbstractDesign)  # type: ignore[type-var]

        assert optimizerRegistry().names() == []

    def test_a_schema_whose_type_is_not_pinned_to_the_name_is_refused(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        with pytest.raises(
            RegistryError, match="must be pinned to the registered name"
        ) as caught:
            registerOptimizer("other_v1", config=Config, description="Other.")(Plain)

        assert caught.value.field_path == "type"
        assert optimizerRegistry().names() == []

    def test_a_description_over_several_lines_is_refused(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        with pytest.raises(RegistryError, match="description"):
            defineFake("lines_v1", description="One line.\nAnd another.")

        assert optimizerRegistry().names() == []

    def test_a_blank_description_is_refused(self, isolatedOptimizerKind: KindTable) -> None:
        with pytest.raises(RegistryError, match="description"):
            defineFake("blank_v1", description="   ")

        assert optimizerRegistry().names() == []

    def test_a_refusal_leaves_the_name_free(self, isolatedOptimizerKind: KindTable) -> None:
        with pytest.raises(RegistryError):
            defineFake("retry_v1", supports=frozenset({"space:categorcal"}))

        # The name is still free: the same name registers once the declaration is right.
        defineFake("retry_v1", supports=frozenset({"space:categorical"}))
        assert "retry_v1" in optimizerRegistry()


class TestTheConfigurationOfAFake:
    def test_every_field_is_described_and_the_type_is_pinned(self) -> None:
        # What the contract test checks for every entry of the kind, once there are real ones.
        schema = fakeConfig("sized_v1")

        assert all(field.description for field in schema.model_fields.values())
        assert schema().type == "sized_v1"  # type: ignore[attr-defined]
        assert schema.model_fields["n_candidates"].description

    def test_unknown_fields_are_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"extra_forbidden|Extra inputs"):
            fakeConfig("sized_v1")(restarts=3)
