"""Unit tests for `AbstractStoppingCriterion`, the contract of the `stopping` kind (roadmap
task P7-08, specification 5.10, 6; FR28).

What is tested: the contract itself (abstract, configured once, built from a configuration, a
problem, a goal and the runtime settings), the capability tags a criterion reports for its own
configuration, and what `evaluate` is given and returns. A fake criterion stands for a real
one: the contract is tested before the criteria that are not under test.
"""

from __future__ import annotations

from typing import Any, Literal

import pytest
from pydantic import Field
from stopping_fakes import (
    FakeBehaviour,
    buildFake,
    defineFake,
    defineRefining,
    fakeConfig,
    makeGoal,
    makeProblem,
    makeState,
    makeTrials,
    registerToyTags,
)

import planexs.stopping  # noqa: F401
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.TrialState import TrialState
from planexs.stopping.AbstractStoppingCriterion import AbstractStoppingCriterion
from planexs.stopping.registerStopping import registerStopping
from planexs.stopping.StopDecision import StopDecision
from planexs.stopping.stoppingRegistry import stoppingRegistry


class MinimalConfig(ComponentConfig):
    """A schema for a criterion that is built directly, without being registered."""

    type: Literal["minimal_v1"] = Field(default="minimal_v1", description="The name.")


class MinimalCriterion(AbstractStoppingCriterion[MinimalConfig]):
    """The least a criterion has to define: how it evaluates."""

    def evaluate(
        self, state: AnalysisState, provider: SurrogateProvider | None = None
    ) -> StopDecision:
        """A decision that never stops, and says who made it and from which history."""
        return StopDecision(
            criterion=self.config.type,
            history_version=state.history_version,
            stop=False,
            reason="Never stops.",
        )


def buildMinimal() -> MinimalCriterion:
    """A criterion of `MinimalCriterion`, made the way a study makes one."""
    return MinimalCriterion.fromConfig(
        MinimalConfig(), problem=makeProblem(), goal=makeGoal(), runtime=RuntimeConfig()
    )


class TestTheContract:
    def test_the_contract_cannot_be_instantiated(self) -> None:
        with pytest.raises(TypeError, match="abstract"):
            AbstractStoppingCriterion(MinimalConfig())  # type: ignore[abstract]

    def test_a_criterion_has_one_abstract_operation(self) -> None:
        assert AbstractStoppingCriterion.__abstractmethods__ == {"evaluate"}

    def test_a_criterion_that_leaves_it_out_cannot_be_instantiated(self) -> None:
        Incomplete = type("Incomplete", (AbstractStoppingCriterion,), {})

        with pytest.raises(TypeError, match="evaluate"):
            Incomplete(MinimalConfig())

    def test_a_criterion_that_defines_it_is_complete(self) -> None:
        assert isinstance(MinimalCriterion(MinimalConfig()), AbstractStoppingCriterion)

    def test_the_configuration_is_kept_as_it_was_given(self) -> None:
        config = MinimalConfig()

        criterion = MinimalCriterion(config)

        assert criterion.config is config

    def test_the_configuration_cannot_be_assigned(self) -> None:
        criterion = MinimalCriterion(MinimalConfig())

        with pytest.raises(AttributeError):
            criterion.config = MinimalConfig()  # type: ignore[misc]

    def test_a_criterion_is_labelled_with_its_kind_and_name(self) -> None:
        assert buildMinimal().label == "stopping 'minimal_v1'"


class TestBuildingFromAConfiguration:
    """`fromConfig` is the builder of the registry entry: what a study calls to evaluate."""

    def test_by_default_the_builder_keeps_the_configuration_and_ignores_the_rest(self) -> None:
        config = MinimalConfig()

        criterion = MinimalCriterion.fromConfig(
            config, problem=makeProblem(), goal=makeGoal(), runtime=RuntimeConfig()
        )

        assert type(criterion) is MinimalCriterion
        assert criterion.config is config

    @pytest.mark.parametrize("name", ["problem", "goal", "runtime"])
    def test_the_problem_the_goal_and_the_runtime_are_given_by_keyword(
        self, name: str
    ) -> None:
        inputs = {"problem": makeProblem(), "goal": makeGoal(), "runtime": RuntimeConfig()}
        positional = [MinimalConfig(), *inputs.values()]

        with pytest.raises(TypeError, match="positional"):
            MinimalCriterion.fromConfig(*positional)  # type: ignore[misc]
        del inputs[name]
        with pytest.raises(TypeError, match=name):
            MinimalCriterion.fromConfig(MinimalConfig(), **inputs)  # type: ignore[call-arg]

    def test_a_criterion_that_needs_the_inputs_overrides_the_builder_and_receives_them(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        # The registry entry holds the override, and the study calls it with the very objects
        # it has.
        received: dict[str, Any] = {}
        problem, goal, runtime = makeProblem(), makeGoal(), RuntimeConfig()

        @registerStopping(
            "adapting_v1", config=fakeConfig("adapting_v1"), description="Needs the inputs."
        )
        class Adapting(FakeBehaviour):
            @classmethod
            def fromConfig(cls, config: Any, *, problem: Any, goal: Any, runtime: Any) -> Any:
                received.update(problem=problem, goal=goal, runtime=runtime)
                return super().fromConfig(config, problem=problem, goal=goal, runtime=runtime)

        resolved = resolveComponent(stoppingRegistry(), {"type": "adapting_v1"})

        criterion = resolved.entry.builder(
            resolved.config, problem=problem, goal=goal, runtime=runtime
        )

        assert received["problem"] is problem
        assert received["goal"] is goal
        assert received["runtime"] is runtime
        assert isinstance(criterion, Adapting)
        assert criterion.config is resolved.config


class TestCapabilityTags:
    """A criterion is a participant of the compatibility check: its tags are read from it."""

    def test_by_default_the_tags_are_the_ones_of_the_registry_entry(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        registerToyTags(isolatedStoppingKind)
        defineFake(
            "plain_v1",
            needs=frozenset({"toy:level_set"}),
            supports=frozenset({"toy:budget"}),
        )

        criterion = buildFake("plain_v1")

        assert criterion.needs == {"toy:level_set"}
        assert criterion.supports == {"toy:budget"}
        assert isinstance(criterion.needs, frozenset)
        assert isinstance(criterion.supports, frozenset)

    def test_a_criterion_that_declares_nothing_reports_nothing(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("bare_v1")

        criterion = buildFake("bare_v1")

        assert criterion.needs == frozenset()
        assert criterion.supports == frozenset()

    def test_a_criterion_can_narrow_the_tags_of_its_entry_to_its_configuration(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        registerToyTags(isolatedStoppingKind)
        defineRefining()
        entry = stoppingRegistry().lookup("refining_v1")

        many = buildFake("refining_v1", failures=3)
        one = buildFake("refining_v1", failures=1)

        assert entry.needs == {"toy:level_set"}
        assert entry.supports == {"toy:budget"}
        assert many.needs == {"toy:level_set"}
        assert many.supports == frozenset()
        assert one.needs == frozenset()
        assert one.supports == {"toy:budget"}

    def test_a_criterion_that_is_not_registered_cannot_say_what_its_entry_declares(
        self,
    ) -> None:
        criterion = buildMinimal()

        with pytest.raises(RegistryError, match="Unknown stopping 'minimal_v1'"):
            criterion.needs  # noqa: B018
        with pytest.raises(RegistryError, match="Unknown stopping 'minimal_v1'"):
            criterion.supports  # noqa: B018


class TestEvaluate:
    def test_it_returns_a_decision_that_names_the_criterion_and_the_history_version(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("criterion_v1")

        decision = buildFake("criterion_v1").evaluate(makeState(history_version=9))

        assert isinstance(decision, StopDecision)
        assert decision.criterion == "criterion_v1"
        assert decision.history_version == 9

    def test_it_reads_the_trials_of_the_state_in_every_state(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("criterion_v1")
        state = makeState(makeTrials(completed=2, failed=1, pending=1, abandoned=1))

        decision = buildFake("criterion_v1", failures=1).evaluate(state)

        assert decision.stop is True
        assert decision.reason == "1 trials failed, and the limit is 1."

    def test_an_empty_history_gives_an_answer_and_not_an_error(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("criterion_v1")

        decision = buildFake("criterion_v1").evaluate(makeState())

        assert decision.stop is False
        assert decision.reason

    def test_the_same_configuration_and_state_give_the_same_decision(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("criterion_v1")
        state = makeState(makeTrials(completed=3, failed=2), history_version=5)

        first = buildFake("criterion_v1", failures=2).evaluate(state)
        second = buildFake("criterion_v1", failures=2).evaluate(state)
        third = buildFake("criterion_v1", failures=2).evaluate(state)

        assert first == second == third

    def test_evaluating_changes_nothing_in_the_state(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        defineFake("criterion_v1")
        trials = makeTrials(completed=2, failed=1, pending=2)
        state = makeState(trials, history_version=4, ask_index=2)

        buildFake("criterion_v1").evaluate(state)

        assert list(state.trials) == trials
        assert state.history_version == 4
        assert state.ask_index == 2
        assert len(state.trialsIn(TrialState.pending)) == 2
