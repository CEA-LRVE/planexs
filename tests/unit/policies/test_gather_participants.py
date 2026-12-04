"""Unit tests for `gatherParticipants`: who takes part in the check (roadmap P6-05).

The policy is the composed one, as the real components of the earlier phases make it, behind a
fake `composed_v1` entry (which stands for the real one, as `conftest.py` says).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Literal

import pytest
from composed_policy_fakes import (
    defineFakeComposedPolicy,
    defineFakeOpaquePolicy,
    defineFakeOptimizer,
)
from pydantic import Field, JsonValue, create_model
from resolution_cases import composed, maximize, outcomesOf, problemOf

import planexs.acquisition
import planexs.designs
import planexs.goals
import planexs.optimizers
import planexs.surrogates  # noqa: F401
from planexs import Boolean, Categorical, Choice, LinearConstraint, Real
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.KindTable import KindTable
from planexs.core.Participant import Participant
from planexs.core.resolveComponent import resolveComponent
from planexs.core.ResolvedComponent import ResolvedComponent
from planexs.domain.Problem import Problem
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.policies.AbstractPolicy import AbstractPolicy
from planexs.policies.gatherParticipants import gatherParticipants
from planexs.policies.needsOfFacts import needsOfFacts
from planexs.policies.policyRegistry import policyRegistry
from planexs.policies.registerPolicy import registerPolicy

ENCODER = EncoderConfig()

#: The four kinds of component that a composed policy is made of.
FOUR_KINDS = {"design", "surrogate", "acquisition", "acquisition_optimizer"}


def resolved(data: dict[str, Any]) -> ResolvedComponent[ComponentEntry]:
    """The policy that `data` configures, resolved through the current policy registry."""
    return resolveComponent(policyRegistry(), data)


def gather(
    problem: Problem | None = None,
    goal: AbstractGoal[Any] | None = None,
    policy: dict[str, Any] | None = None,
    encoder: EncoderConfig | None = ENCODER,
) -> list[Participant]:
    """The participants for a problem, a goal and a policy configuration, with defaults."""
    return gatherParticipants(
        problem or problemOf(),
        goal or maximize(),
        resolved(policy or composed()),
        encoder=encoder,
    )


def byLabel(participants: list[Participant]) -> dict[str, Participant]:
    """The participants, keyed by label."""
    return {participant.label: participant for participant in participants}


@pytest.mark.usefixtures("kinds")
class TestWhoTakesPart:
    def test_the_problem_the_goal_the_policy_and_each_component_come_in_that_order(
        self,
    ) -> None:
        labels = [participant.label for participant in gather()]

        assert labels[:3] == ["problem", "goal 'optimize_v1'", "policy 'composed_v1'"]
        assert [label for label in labels[3:] if label.split()[0] in FOUR_KINDS] == [
            "design 'sobol_v1'",
            "surrogate 'single_task_gp_v1'",
            "acquisition 'qlog_nei_v1'",
            "acquisition_optimizer 'botorch_mixed_v1'",
        ]

    def test_the_components_that_a_component_holds_take_part_too(self) -> None:
        labels = [participant.label for participant in gather()]

        # `single_task_gp_v1` holds a kernel, a likelihood and a fitter by default.
        assert any(label.startswith("kernel ") for label in labels)
        assert any(label.startswith("likelihood ") for label in labels)
        assert any(label.startswith("fitter ") for label in labels)
        assert labels.index("surrogate 'single_task_gp_v1'") < labels.index(
            next(label for label in labels if label.startswith("kernel "))
        )

    def test_a_label_is_never_repeated_for_a_configuration_that_names_each_component_once(
        self,
    ) -> None:
        labels = [participant.label for participant in gather()]

        assert len(labels) == len(set(labels))


@pytest.mark.usefixtures("kinds")
class TestWhatEachOneContributes:
    def test_the_problem_needs_what_its_facts_say_and_supports_nothing(self) -> None:
        problem = problemOf(
            [Categorical("c", ["a", "b"]), Real("x", 0.0, 1.0)],
            outcomes=outcomesOf("y", "z"),
        )

        participant = byLabel(gather(problem, maximize("y", "z")))["problem"]

        assert participant.needs == needsOfFacts(
            problem.facts(), undeclared_choices_are_categorical=False
        )
        assert participant.supports == frozenset()

    def test_the_goal_is_the_goal_object_itself(self) -> None:
        goal = maximize()

        assert gather(goal=goal)[1] is goal

    def test_the_tags_of_a_goal_that_narrows_them_are_the_narrowed_ones(self) -> None:
        # An optimize goal with no outcome constraint needs nothing, though its entry declares
        # `outcome_constraints:supported` for the configurations that have one.
        goal = maximize()

        assert gather(goal=goal)[1].needs == frozenset()

    def test_a_policy_that_declares_nothing_has_no_tags(self) -> None:
        policy = byLabel(gather())["policy 'composed_v1'"]

        assert (policy.needs, policy.supports) == (frozenset(), frozenset())

    def test_each_component_has_the_tags_its_registry_entry_declares(
        self, kinds: KindTable
    ) -> None:
        participants = byLabel(gather())

        for kind, name in (
            ("acquisition", "qlog_nei_v1"),
            ("acquisition_optimizer", "botorch_mixed_v1"),
            ("surrogate", "single_task_gp_v1"),
        ):
            entry = kinds.registry(kind).lookup(name)
            participant = participants[f"{kind} {name!r}"]
            assert (participant.needs, participant.supports) == (entry.needs, entry.supports)

    def test_a_component_of_the_caller_s_choice_takes_part(self, kinds: KindTable) -> None:
        defineFakeOptimizer("fake_search_v1", supports=frozenset({"space:conditional"}))

        participants = byLabel(
            gather(policy=composed(acquisition_optimizer={"type": "fake_search_v1"}))
        )

        assert participants["acquisition_optimizer 'fake_search_v1'"].supports == {
            "space:conditional"
        }
        assert "acquisition_optimizer 'botorch_mixed_v1'" not in participants


class TestAPolicyThatDeclaresTags:
    def test_the_policy_has_the_tags_its_entry_declares(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        defineFakeComposedPolicy(
            needs=frozenset({"posterior:gaussian"}), supports=frozenset({"space:conditional"})
        )

        policy = byLabel(gather())["policy 'composed_v1'"]

        assert policy.needs == {"posterior:gaussian"}
        assert policy.supports == {"space:conditional"}


class TestAnOpaquePolicy:
    def test_it_takes_part_with_its_own_entry_and_the_design_it_holds(self) -> None:
        # Random search is registered in the real table, so no isolation is needed.
        participants = gatherParticipants(
            problemOf(),
            maximize(),
            resolved(
                {"type": "random_policy_v1", "design": {"type": "sobol_v1", "n_points": 4}}
            ),
            encoder=ENCODER,
        )

        entry = policyRegistry().lookup("random_policy_v1")
        assert [participant.label for participant in participants] == [
            "problem",
            "goal 'optimize_v1'",
            "policy 'random_policy_v1'",
            "design 'sobol_v1'",
        ]
        assert participants[2].supports == entry.supports


@pytest.mark.usefixtures("kinds")
class TestChoicesOfUndeclaredOrder:
    """Whether a choice that does not say it is ordered is categorical is decided by the
    encoder configuration, through the real encoder: there is one rule and it lives there."""

    @staticmethod
    def needsOf(problem: Problem, rule: str) -> frozenset[str]:
        encoder = EncoderConfig(unset_choice_ordering=rule)  # type: ignore[arg-type]
        return gather(problem, encoder=encoder)[0].needs

    def test_two_numbers_are_categorical_by_default_and_ordered_under_the_numeric_rule(
        self,
    ) -> None:
        problem = problemOf([Choice("n", [1, 2], "int")])

        assert "space:categorical" in self.needsOf(problem, "numeric_over_two_values")
        assert "space:categorical" not in self.needsOf(problem, "numeric")

    def test_three_numbers_are_ordered_by_default_and_categorical_under_the_never_rule(
        self,
    ) -> None:
        problem = problemOf([Choice("n", [1, 2, 3], "int")])

        assert "space:categorical" not in self.needsOf(problem, "numeric_over_two_values")
        assert "space:categorical" in self.needsOf(problem, "never")

    def test_strings_are_categorical_under_every_rule_that_looks_at_numbers(self) -> None:
        problem = problemOf([Choice("s", ["lo", "mid", "hi"], "str")])

        for rule in ("numeric_over_two_values", "numeric", "never"):
            assert "space:categorical" in self.needsOf(problem, rule)

    def test_a_declared_order_is_never_overridden_by_the_rule(self) -> None:
        ordered = problemOf([Choice("n", [1, 2, 3], "int", is_ordered=True)])
        unordered = problemOf([Choice("n", [1, 2, 3], "int", is_ordered=False)])

        assert "space:categorical" not in self.needsOf(ordered, "never")
        assert "space:categorical" in self.needsOf(unordered, "numeric")

    def test_a_boolean_is_categorical_whatever_the_rule(self) -> None:
        # A `Boolean` declares itself unordered, so the facts answer and no rule is needed.
        problem = problemOf([Real("x", 0.0, 1.0), Boolean("f")])

        for rule in ("numeric_over_two_values", "numeric", "never"):
            assert "space:categorical" in self.needsOf(problem, rule)

    def test_without_a_choice_of_undeclared_order_the_rule_changes_nothing(self) -> None:
        problem = problemOf([Real("x", 0.0, 1.0)])

        for rule in ("numeric_over_two_values", "numeric", "never"):
            assert "space:categorical" not in self.needsOf(problem, rule)

    def test_an_equality_constraint_does_not_change_the_answer(self) -> None:
        problem = problemOf(
            [Real("a", 0.0, 1.0), Real("b", 0.0, 1.0), Choice("n", [1, 2, 3], "int")],
            [LinearConstraint({"a": 1.0, "b": 1.0}, 1.0, "=")],
        )

        needs = self.needsOf(problem, "numeric")

        assert "space:categorical" not in needs
        assert "constraints:equality" in needs


class TestTheEncoderLeftOut:
    """Without an `encoder` argument the check assumes what the policy will do: it reads the
    encoding configuration that the policy holds itself. A study relies on this, since it does
    not import the encoding layer and so cannot build an `EncoderConfig` of its own."""

    NEVER: ClassVar[dict[str, str]] = {"unset_choice_ordering": "never"}
    NUMERIC: ClassVar[dict[str, str]] = {"unset_choice_ordering": "numeric"}

    @staticmethod
    def needsOf(problem: Problem, policy: dict[str, Any]) -> frozenset[str]:
        """The needs of the problem when the encoder is left out."""
        return gatherParticipants(problem, maximize(), resolved(policy))[0].needs

    @pytest.mark.usefixtures("kinds")
    def test_a_composed_policy_s_own_rule_decides_what_the_problem_needs(self) -> None:
        three = problemOf([Choice("n", [1, 2, 3], "int")])
        two = problemOf([Choice("n", [1, 2], "int")])

        assert "space:categorical" in self.needsOf(three, composed(encoder=self.NEVER))
        assert "space:categorical" not in self.needsOf(three, composed())
        assert "space:categorical" not in self.needsOf(two, composed(encoder=self.NUMERIC))
        assert "space:categorical" in self.needsOf(two, composed())

    @pytest.mark.usefixtures("kinds")
    def test_an_encoder_that_is_given_wins_over_the_one_the_policy_holds(self) -> None:
        three = problemOf([Choice("n", [1, 2, 3], "int")])

        held_only = gather(three, policy=composed(encoder=self.NEVER), encoder=None)[0].needs
        given = gather(three, policy=composed(encoder=self.NEVER), encoder=ENCODER)[0].needs

        assert "space:categorical" in held_only
        assert "space:categorical" not in given

    def test_random_search_holds_an_encoder_too(self) -> None:
        three = problemOf([Choice("n", [1, 2, 3], "int")])
        design = {"type": "sobol_v1", "n_points": 4}

        never = {"type": "random_policy_v1", "design": design, "encoder": self.NEVER}
        default = {"type": "random_policy_v1", "design": design}

        assert "space:categorical" in self.needsOf(three, never)
        assert "space:categorical" not in self.needsOf(three, default)

    @pytest.mark.usefixtures("kinds")
    def test_a_policy_with_no_encoder_setting_gets_the_default_rule(
        self, kinds: KindTable
    ) -> None:
        defineFakeOpaquePolicy("no_encoder_v1")
        two = problemOf([Choice("n", [1, 2], "int")])
        three = problemOf([Choice("n", [1, 2, 3], "int")])

        assert "space:categorical" in self.needsOf(two, {"type": "no_encoder_v1"})
        assert "space:categorical" not in self.needsOf(three, {"type": "no_encoder_v1"})

    @pytest.mark.usefixtures("kinds")
    def test_a_setting_called_encoder_that_is_not_an_encoder_configuration_is_ignored(
        self,
    ) -> None:
        schema: type[ComponentConfig] = create_model(
            "OddConfig",
            __base__=ComponentConfig,
            type=(
                Literal["odd_encoder_v1"],
                Field(default="odd_encoder_v1", description="Its name."),
            ),
            encoder=(str, Field(default="never", description="Not an encoder configuration.")),
        )

        @registerPolicy(
            "odd_encoder_v1", config=schema, description="A policy with an odd setting."
        )
        class Odd(AbstractPolicy[Any]):
            """A policy that is only ever configured."""

            def suggest(self, view: Any, n: int) -> list[Any]:
                raise AssertionError("never asked")

            def exportState(self) -> dict[str, JsonValue]:
                return {}

            def importState(self, state: Mapping[str, JsonValue]) -> None:
                raise AssertionError("never imported")

        three = problemOf([Choice("n", [1, 2, 3], "int")])

        assert "space:categorical" not in self.needsOf(three, {"type": "odd_encoder_v1"})
