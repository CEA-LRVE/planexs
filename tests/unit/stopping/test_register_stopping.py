"""Unit tests for `registerStopping` (roadmap task P7-08, specification 5.12, 6, 10.6).

A fake criterion stands for a real one: the contract is tested before the criteria that are
not under test. Every test that registers one uses `isolatedStoppingKind`, because a registered
name is permanent and must never reach the real registry.
"""

from __future__ import annotations

from typing import Any, Literal

import pytest
from pydantic import Field
from stopping_fakes import (
    FakeBehaviour,
    buildFake,
    defineFake,
    fakeConfig,
    makeGoal,
    makeProblem,
    makeState,
    makeTrials,
    registerToyTags,
)

import planexs.stopping  # noqa: F401
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.stopping.AbstractStoppingCriterion import AbstractStoppingCriterion
from planexs.stopping.registerStopping import registerStopping
from planexs.stopping.stoppingRegistry import stoppingRegistry


class TestRegistering:
    def test_the_entry_holds_everything_the_decorator_was_given(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        registerToyTags(isolatedStoppingKind)
        criterion = defineFake(
            "batch_like_v1",
            needs=frozenset({"toy:level_set"}),
            supports=frozenset({"toy:budget"}),
            description="A batch-like criterion for tests.",
        )

        entry = stoppingRegistry().lookup("batch_like_v1")

        assert entry.name == "batch_like_v1"
        assert entry.description == "A batch-like criterion for tests."
        assert entry.needs == {"toy:level_set"}
        assert entry.supports == {"toy:budget"}
        assert entry.config_schema.model_fields["type"].default == "batch_like_v1"
        assert entry.builder == criterion.fromConfig

    def test_the_class_is_returned_unchanged(self, isolatedStoppingKind: KindTable) -> None:
        criterion = defineFake()

        assert issubclass(criterion, AbstractStoppingCriterion)
        assert criterion.__name__ == "FakeStopping"

    def test_a_criterion_that_declares_nothing_is_legal(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake()

        entry = stoppingRegistry().lookup("fake_stopping_v1")

        assert entry.needs == frozenset()
        assert entry.supports == frozenset()

    def test_several_criteria_live_side_by_side(self, isolatedStoppingKind: KindTable) -> None:
        defineFake("a_v1")
        defineFake("b_v1")

        assert stoppingRegistry().names() == ["a_v1", "b_v1"]

    def test_registering_builds_nothing(self, isolatedStoppingKind: KindTable) -> None:
        # A builder is free of side effects at import and registration time (specification 6).
        calls: list[str] = []

        @registerStopping("lazy_v1", config=fakeConfig("lazy_v1"), description="Lazy.")
        class Lazy(FakeBehaviour):
            def __init__(self, config: Any) -> None:
                calls.append("init")
                super().__init__(config)

            @classmethod
            def fromConfig(cls, config: Any, **inputs: Any) -> Any:
                calls.append("fromConfig")
                return super().fromConfig(config, **inputs)

        assert calls == []


class TestFromAConfigurationToADecision:
    """The path that a study will take: a mapping, the registry, a criterion, a decision."""

    def test_a_mapping_resolves_to_the_entry_and_a_validated_configuration(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("criterion_v1")

        resolved = resolveComponent(
            stoppingRegistry(), {"type": "criterion_v1", "failures": 2}
        )

        assert resolved.entry.name == "criterion_v1"
        assert resolved.config.model_dump() == {"type": "criterion_v1", "failures": 2}

    def test_the_entry_builder_makes_a_criterion_that_evaluates_to_a_decision(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("criterion_v1")
        resolved = resolveComponent(stoppingRegistry(), {"type": "criterion_v1"})

        criterion = resolved.entry.builder(
            resolved.config, problem=makeProblem(), goal=makeGoal(), runtime=RuntimeConfig()
        )

        assert isinstance(criterion, AbstractStoppingCriterion)
        assert criterion.config is resolved.config
        decision = criterion.evaluate(makeState())
        assert decision.criterion == "criterion_v1"
        assert decision.history_version == 0
        assert decision.stop is False

    def test_the_builder_takes_the_problem_the_goal_and_the_runtime_by_keyword(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("criterion_v1")
        resolved = resolveComponent(stoppingRegistry(), {"type": "criterion_v1"})

        with pytest.raises(TypeError):
            resolved.entry.builder(resolved.config)
        with pytest.raises(TypeError):
            resolved.entry.builder(resolved.config, makeProblem(), makeGoal(), RuntimeConfig())

    def test_each_build_is_a_new_criterion_with_a_configuration_of_its_own(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("criterion_v1")
        state = makeState(makeTrials(failed=2))

        first = buildFake("criterion_v1", failures=2)
        second = buildFake("criterion_v1", failures=3)

        assert first is not second
        assert first.config.failures == 2
        assert second.config.failures == 3
        assert first.evaluate(state).stop is True
        assert second.evaluate(state).stop is False

    def test_the_resolved_configuration_has_every_default_written_out(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("criterion_v1")

        resolved = resolveComponent(stoppingRegistry(), {"type": "criterion_v1"})

        assert toResolvedConfig(resolved.config) == {"type": "criterion_v1", "failures": 1}

    def test_the_resolved_configuration_resolves_to_the_same_criterion_again(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        # What a study stores is what it reads back (specification 5.11).
        defineFake("criterion_v1")
        first = resolveComponent(stoppingRegistry(), {"type": "criterion_v1", "failures": 4})

        again = resolveComponent(stoppingRegistry(), toResolvedConfig(first.config))

        assert again.config == first.config
        assert again.entry is first.entry

    def test_an_unknown_field_is_refused_with_its_name(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("criterion_v1")

        with pytest.raises(ConfigError, match="failurez") as caught:
            resolveComponent(stoppingRegistry(), {"type": "criterion_v1", "failurez": 2})

        assert "stopping 'criterion_v1'" in caught.value.message

    def test_a_value_of_the_wrong_type_is_refused_with_the_field(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("criterion_v1")

        with pytest.raises(ConfigError, match="failures") as caught:
            resolveComponent(stoppingRegistry(), {"type": "criterion_v1", "failures": "many"})

        assert caught.value.field_path == "failures"

    def test_an_unknown_criterion_lists_the_registered_ones(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("a_v1")
        defineFake("b_v1")

        with pytest.raises(ConfigError, match="Registered names: a_v1, b_v1") as caught:
            resolveComponent(stoppingRegistry(), {"type": "c_v1"})

        assert caught.value.field_path == "type"


class TestARegistrationThatIsRefused:
    def assertNothingWasRegistered(self, table: KindTable) -> None:
        assert table.registry("stopping").names() == []

    @pytest.mark.parametrize(
        "name", ["Upper", "1st_v1", "with space", "trailing_", "", "a__b"]
    )
    def test_an_invalid_name(self, isolatedStoppingKind: KindTable, name: str) -> None:
        with pytest.raises(RegistryError, match="not a valid component name"):
            defineFake(name)

        self.assertNothingWasRegistered(isolatedStoppingKind)

    def test_a_name_that_is_taken_is_never_replaced(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("criterion_v1", description="The first one.")

        with pytest.raises(RegistryError, match="already registered") as caught:
            defineFake("criterion_v1", description="The second one.")

        assert "permanent identifier" in str(caught.value)
        assert stoppingRegistry().lookup("criterion_v1").description == "The first one."

    def test_a_class_that_is_not_a_criterion(self, isolatedStoppingKind: KindTable) -> None:
        class NotACriterion:
            """Not a subclass of the contract."""

        with pytest.raises(
            RegistryError, match="not a subclass of AbstractStoppingCriterion"
        ) as caught:
            registerStopping("plain_v1", config=fakeConfig("plain_v1"), description="Plain.")(
                NotACriterion  # type: ignore[type-var]
            )

        assert caught.value.component == "stopping 'plain_v1'"
        self.assertNothingWasRegistered(isolatedStoppingKind)

    def test_a_goal_is_not_a_criterion(self, isolatedStoppingKind: KindTable) -> None:
        # The kinds have contracts of their own: a class of another kind is refused here.
        from planexs.goals.ExploreGoal import ExploreGoal

        with pytest.raises(RegistryError, match="not a subclass of AbstractStoppingCriterion"):
            registerStopping("goal_v1", config=fakeConfig("goal_v1"), description="A goal.")(
                ExploreGoal  # type: ignore[type-var]
            )

        self.assertNothingWasRegistered(isolatedStoppingKind)

    def test_a_schema_whose_type_is_not_pinned_to_the_name(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        class OtherConfig(ComponentConfig):
            """A schema pinned to another name."""

            type: Literal["other_v1"] = Field(default="other_v1", description="The name.")

        with pytest.raises(RegistryError, match="pinned to the registered name") as caught:

            @registerStopping("criterion_v1", config=OtherConfig, description="Mismatch.")
            class Mismatch(FakeBehaviour):
                pass

        assert caught.value.field_path == "type"
        self.assertNothingWasRegistered(isolatedStoppingKind)

    @pytest.mark.parametrize("description", ["", "   ", "Two\nlines."])
    def test_a_description_that_is_not_one_line(
        self, isolatedStoppingKind: KindTable, description: str
    ) -> None:
        with pytest.raises(RegistryError, match="description"):
            defineFake(description=description)

        self.assertNothingWasRegistered(isolatedStoppingKind)

    def test_a_needs_that_is_a_single_string_and_not_a_collection(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        with pytest.raises(RegistryError, match="needs"):
            defineFake(needs="toy:level_set")  # type: ignore[arg-type]

        self.assertNothingWasRegistered(isolatedStoppingKind)

    @pytest.mark.parametrize("side", ["needs", "supports"])
    def test_a_tag_that_is_not_in_the_vocabulary(
        self, isolatedStoppingKind: KindTable, side: str
    ) -> None:
        # A typo in a declaration is an error where it is made, not a need nobody can meet.
        with pytest.raises(RegistryError, match="toy:levl_set"):
            defineFake(**{side: frozenset({"toy:levl_set"})})

        self.assertNothingWasRegistered(isolatedStoppingKind)
