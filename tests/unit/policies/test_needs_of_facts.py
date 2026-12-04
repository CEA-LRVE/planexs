"""Unit tests for `needsOfFacts`: the capability needs that a problem has (roadmap P6-05).

One test per fact of `ProblemFacts`. The facts are built as plain data, so each test changes
one fact and says which tags that fact adds, and nothing else.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import pytest
from pydantic import Field

import planexs.optimizers
import planexs.surrogates  # noqa: F401
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.KindTable import KindTable
from planexs.domain.outcome_kinds.OutcomeKind import OutcomeKind
from planexs.domain.outcome_kinds.registerOutcomeKind import registerOutcomeKind
from planexs.domain.ProblemFacts import ProblemFacts
from planexs.policies.needsOfFacts import needsOfFacts

#: What every problem needs, whatever else it has: a single continuous outcome is modelled by
#: a surrogate that supports its kind.
CONTINUOUS = frozenset({"outcome_kind:continuous"})


def factsWith(**changes: Any) -> ProblemFacts:
    """The facts of a plain problem (one continuous outcome, one range, nothing else), with
    the given facts changed."""
    plain: dict[str, Any] = {
        "n_outcomes": 1,
        "outcome_types": ("continuous",),
        "parameter_types": ("range",),
        "constraint_types": (),
        "has_conditional_parameters": False,
        "has_equality_constraints": False,
        "has_categorical_parameters": False,
        "has_choices_with_undeclared_order": False,
    }
    plain.update(changes)
    return ProblemFacts(**plain)


def needs(facts: ProblemFacts, *, undeclared: bool = False) -> frozenset[str]:
    """The needs of `facts`, with the answer for choices of undeclared order given."""
    return needsOfFacts(facts, undeclared_choices_are_categorical=undeclared)


class TestAPlainProblem:
    def test_needs_only_the_kind_of_its_outcome(self) -> None:
        assert needs(factsWith()) == CONTINUOUS

    def test_the_result_is_a_frozen_set(self) -> None:
        assert isinstance(needs(factsWith()), frozenset)

    def test_the_parameter_types_add_nothing_by_themselves(self) -> None:
        # What a `choice` or a `derived` parameter needs is said by the facts that follow from
        # them (categorical, conditional), and the encoder lays out every type alike.
        every_type = factsWith(parameter_types=("choice", "derived", "range"))

        assert needs(every_type) == CONTINUOUS


class TestSeveralOutcomes:
    def test_one_outcome_does_not_need_the_multi_output_tag(self) -> None:
        assert "outputs:multi" not in needs(factsWith(n_outcomes=1))

    @pytest.mark.parametrize("n_outcomes", [2, 3, 10])
    def test_several_outcomes_need_it(self, n_outcomes: int) -> None:
        assert needs(factsWith(n_outcomes=n_outcomes)) == CONTINUOUS | {"outputs:multi"}


class TestOutcomeKinds:
    def test_a_binary_outcome_needs_the_binary_tag_and_not_the_continuous_one(self) -> None:
        assert needs(factsWith(outcome_types=("binary",))) == {"outcome_kind:binary"}

    def test_each_kind_that_occurs_adds_its_tag(self) -> None:
        mixed = factsWith(n_outcomes=3, outcome_types=("binary", "continuous"))

        assert needs(mixed) == {
            "outcome_kind:binary",
            "outcome_kind:continuous",
            "outputs:multi",
        }

    def test_a_kind_that_a_plugin_registers_adds_the_tag_it_declares(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        class CountConfig(ComponentConfig):
            type: Literal["count"] = Field(default="count", description="The registered name.")

        @registerOutcomeKind("count", config=CountConfig, description="A count of events.")
        class CountKind(OutcomeKind):
            capability_tag: ClassVar[str] = "outcome_kind:count"
            allows_noise: ClassVar[bool] = False

            def validateValue(self, value: object, outcome: str) -> float:
                return float(str(value))

        assert needs(factsWith(outcome_types=("count",))) == {"outcome_kind:count"}


class TestCategoricalParameters:
    def test_without_them_the_tag_is_not_needed(self) -> None:
        assert "space:categorical" not in needs(factsWith(has_categorical_parameters=False))

    def test_a_declared_unordered_choice_needs_the_tag(self) -> None:
        facts = factsWith(has_categorical_parameters=True)

        assert needs(facts) == CONTINUOUS | {"space:categorical"}

    def test_a_choice_of_undeclared_order_needs_it_when_the_rule_encodes_it_unordered(
        self,
    ) -> None:
        facts = factsWith(has_choices_with_undeclared_order=True)

        assert needs(facts, undeclared=True) == CONTINUOUS | {"space:categorical"}

    def test_a_choice_of_undeclared_order_does_not_when_the_rule_encodes_it_as_ordered(
        self,
    ) -> None:
        facts = factsWith(has_choices_with_undeclared_order=True)

        assert needs(facts, undeclared=False) == CONTINUOUS

    def test_the_answer_for_undeclared_choices_is_ignored_when_there_are_none(self) -> None:
        facts = factsWith(has_choices_with_undeclared_order=False)

        assert needs(facts, undeclared=True) == CONTINUOUS

    def test_a_declared_unordered_choice_needs_it_whatever_the_rule_says(self) -> None:
        facts = factsWith(
            has_categorical_parameters=True, has_choices_with_undeclared_order=True
        )

        assert "space:categorical" in needs(facts, undeclared=False)


class TestConditionalParameters:
    def test_without_them_the_tag_is_not_needed(self) -> None:
        assert "space:conditional" not in needs(factsWith())

    def test_conditional_parameters_need_the_tag(self) -> None:
        facts = factsWith(has_conditional_parameters=True)

        assert needs(facts) == CONTINUOUS | {"space:conditional"}


class TestConstraints:
    def test_a_space_with_no_constraint_needs_no_constraint_tag(self) -> None:
        assert not {tag for tag in needs(factsWith()) if tag.startswith("constraints:")}

    def test_a_linear_constraint_needs_the_linear_tag(self) -> None:
        facts = factsWith(constraint_types=("linear",))

        assert needs(facts) == CONTINUOUS | {"constraints:linear"}

    def test_a_nonlinear_constraint_needs_the_nonlinear_tag(self) -> None:
        facts = factsWith(constraint_types=("nonlinear",))

        assert needs(facts) == CONTINUOUS | {"constraints:nonlinear"}

    def test_both_types_need_both_tags(self) -> None:
        facts = factsWith(constraint_types=("linear", "nonlinear"))

        assert needs(facts) == CONTINUOUS | {"constraints:linear", "constraints:nonlinear"}

    def test_an_equality_constraint_needs_the_equality_tag_as_well_as_the_linear_one(
        self,
    ) -> None:
        # An equality is a linear constraint with the `=` comparator, and the facts do not say
        # whether an inequality comes with it, so both tags are asked for (see the Note of the
        # task: the safe direction).
        facts = factsWith(constraint_types=("linear",), has_equality_constraints=True)

        assert needs(facts) == CONTINUOUS | {"constraints:linear", "constraints:equality"}

    def test_a_constraint_type_that_a_plugin_registers_needs_the_tag_of_its_name(self) -> None:
        facts = factsWith(constraint_types=("ordering",))

        assert needs(facts) == CONTINUOUS | {"constraints:ordering"}


class TestEverythingTogether:
    def test_the_tags_of_every_fact_add_up(self) -> None:
        facts = factsWith(
            n_outcomes=2,
            outcome_types=("binary", "continuous"),
            parameter_types=("choice", "derived", "range"),
            constraint_types=("linear", "nonlinear"),
            has_conditional_parameters=True,
            has_equality_constraints=True,
            has_categorical_parameters=True,
        )

        assert needs(facts) == {
            "outputs:multi",
            "outcome_kind:binary",
            "outcome_kind:continuous",
            "space:categorical",
            "space:conditional",
            "constraints:linear",
            "constraints:nonlinear",
            "constraints:equality",
        }

    def test_the_order_of_the_names_in_the_facts_does_not_matter(self) -> None:
        one = factsWith(
            outcome_types=("binary", "continuous"), constraint_types=("linear", "nonlinear")
        )
        other = factsWith(
            outcome_types=("continuous", "binary"), constraint_types=("nonlinear", "linear")
        )

        assert needs(one) == needs(other)

    def test_every_tag_it_gives_is_in_the_vocabulary(self) -> None:
        facts = factsWith(
            n_outcomes=2,
            outcome_types=("binary", "continuous"),
            constraint_types=("linear", "nonlinear"),
            has_conditional_parameters=True,
            has_equality_constraints=True,
            has_categorical_parameters=True,
        )
        vocabulary = KindTable.default().vocabulary

        for tag in needs(facts):
            vocabulary.check(tag, component="problem", field_path="needs")
