"""Unit tests for `resolvePolicy`: the need resolution of a policy (roadmap P6-05, spec 5.12).

The policy is the composed one over the real components of the earlier phases, behind a fake
`composed_v1` entry (which stands for the real one, as the `kinds` fixture says, and
`TestTheRealComposedPolicy` checks that the real one is resolved the same way). A combination
that cannot work is built from real components where there is one, and else from a fake
optimizer that declares less.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from composed_policy_fakes import (
    defineFakeComposedPolicy,
    defineFakeOpaquePolicy,
    defineFakeOptimizer,
)
from resolution_cases import composed, findLevel, maximize, outcomesOf, problemOf

import planexs.acquisition
import planexs.designs
import planexs.goals
import planexs.optimizers
import planexs.policies
import planexs.surrogates  # noqa: F401
from planexs import Categorical, Integer, LinearConstraint, NonlinearConstraint, Real
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.domain.Problem import Problem
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.OutcomeConstraint import OutcomeConstraint
from planexs.policies.ComposedPolicy import ComposedPolicy
from planexs.policies.ComposedPolicyConfig import ComposedPolicyConfig
from planexs.policies.resolvePolicy import resolvePolicy

ENCODER = EncoderConfig()

#: Every tag that an optimizer of the real tree supports: a fake that has all of them handles
#: any problem, and one that lacks a tag is the combination that must be refused.
ALL_OPTIMIZER_TAGS = frozenset(
    {
        "space:categorical",
        "space:conditional",
        "constraints:linear",
        "constraints:equality",
        "constraints:nonlinear",
    }
)


@pytest.fixture
def kinds(isolatedPolicyKind: KindTable) -> KindTable:
    """The isolated kind table, with a fake `composed_v1` policy that declares nothing.

    The real composed policy is registered in the process-wide table (roadmap task P6-03), but
    the isolated `policy` kind starts empty, so that a test can register the policy types that
    it needs, with the tags that it chooses. The fake stands in for it with the real
    configuration schema and, like the real one, no tag of its own.
    """
    defineFakeComposedPolicy()
    return isolatedPolicyKind


def resolve(
    policy: Any,
    problem: Problem | None = None,
    goal: AbstractGoal[Any] | None = None,
    encoder: EncoderConfig = ENCODER,
) -> Any:
    """Resolves `policy` for a problem and a goal, which are plain by default."""
    return resolvePolicy(
        policy, problem=problem or problemOf(), goal=goal or maximize(), encoder=encoder
    )


def refusal(
    policy: Any,
    problem: Problem,
    goal: AbstractGoal[Any] | None = None,
) -> str:
    """The message of the `CompatibilityError` that resolving raises."""
    with pytest.raises(CompatibilityError) as raised:
        resolve(policy, problem, goal)
    return str(raised.value)


def categoricalProblem() -> Problem:
    """A categorical and a real: the space that a relaxed-only optimizer cannot search."""
    return problemOf([Real("x", 0.0, 1.0), Categorical("kind", ["a", "b", "c"])])


@pytest.mark.usefixtures("kinds")
class TestACompatiblePolicy:
    def test_the_resolved_description_is_the_entry_and_the_validated_configuration(
        self,
    ) -> None:
        result = resolve(composed())

        assert result.entry.name == "composed_v1"
        assert isinstance(result.config, ComposedPolicyConfig)
        assert result.config.design.type == "sobol_v1"

    def test_the_description_holds_every_default_and_every_nested_component_in_full(
        self,
    ) -> None:
        described = toResolvedConfig(resolve(composed()).config)

        assert described["acquisition_optimizer"]["type"] == "botorch_mixed_v1"
        # `single_task_gp_v1` holds a kernel that the caller never wrote.
        assert "kernel" in described["surrogate"]
        assert described["design"]["n_points"] == 8

    def test_a_validated_configuration_object_resolves_to_the_same_description(self) -> None:
        from_mapping = resolve(composed())
        from_object = resolve(from_mapping.config)

        assert from_object.config == from_mapping.config
        assert from_object.entry is from_mapping.entry

    def test_the_configuration_given_is_not_modified(self) -> None:
        data = composed()
        before = copy.deepcopy(data)

        resolve(data)

        assert data == before

    def test_a_plain_problem_and_the_default_recipe_are_compatible(self) -> None:
        resolve(composed(), problemOf([Real("x", 0.0, 1.0), Integer("n", 1, 5)]))

    def test_every_feature_of_a_problem_that_the_optimizer_supports_is_accepted(self) -> None:
        rich = problemOf(
            [
                Real("a", 0.0, 1.0),
                Real("b", 0.0, 1.0),
                Categorical("kind", ["u", "v"], dependent_parameters={"v": ["depth"]}),
                Integer("depth", 1, 4),
            ],
            [
                LinearConstraint({"a": 1.0, "b": 1.0}, 1.0, "="),
                LinearConstraint({"a": 1.0}, 0.8, "<="),
                NonlinearConstraint("a * b", ">=", 0.01),
            ],
        )

        resolve(composed(), rich)


@pytest.mark.usefixtures("kinds")
class TestWhatCannotBeResolved:
    def test_an_unknown_policy_type_is_a_configuration_error_and_not_an_incompatibility(
        self,
    ) -> None:
        with pytest.raises(ConfigError, match="nope_v1"):
            resolve({"type": "nope_v1"})

    def test_a_component_that_does_not_exist_is_a_configuration_error(self) -> None:
        with pytest.raises(ConfigError, match="no_such_optimizer_v1"):
            resolve(composed(acquisition_optimizer={"type": "no_such_optimizer_v1"}))

    def test_a_mistake_in_a_nested_setting_is_a_configuration_error(self) -> None:
        with pytest.raises(ConfigError):
            resolve(composed(design={"type": "sobol_v1", "n_points": 0}))

    def test_a_configuration_error_comes_before_the_check(self) -> None:
        # The combination is also incompatible, but the first thing that is wrong is said.
        incompatible = composed(
            acquisition_optimizer={"type": "botorch_relaxed_v1"},
            design={"type": "sobol_v1", "n_points": 0},
        )

        with pytest.raises(ConfigError):
            resolve(incompatible, categoricalProblem())


class TestEachFactCanMakeAPolicyIncompatible:
    """Each fact of the problem, taken away from the optimizer that the policy holds.

    A fake optimizer that supports every tag but one is refused by the problem that has the
    feature that tag stands for, and accepted when it supports the tag too, so the refusal is
    exactly that need and no other.
    """

    @staticmethod
    def withFake(supports: frozenset[str]) -> dict[str, Any]:
        defineFakeOptimizer("fake_search_v1", supports=supports)
        return composed(acquisition_optimizer={"type": "fake_search_v1"})

    @pytest.mark.parametrize(
        ("tag", "problem"),
        [
            ("space:categorical", categoricalProblem()),
            (
                "space:conditional",
                problemOf(
                    [
                        Real("x", 0.0, 1.0),
                        Categorical("m", ["a", "b"], dependent_parameters={"b": ["depth"]}),
                        Integer("depth", 1, 5),
                    ]
                ),
            ),
            (
                "constraints:linear",
                problemOf(
                    [Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)],
                    [LinearConstraint({"x": 1.0, "y": 1.0}, 1.0, "<=")],
                ),
            ),
            (
                "constraints:nonlinear",
                problemOf(
                    [Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)],
                    [NonlinearConstraint("x * y", ">=", 0.1)],
                ),
            ),
        ],
        ids=["categorical", "conditional", "linear", "nonlinear"],
    )
    def test_a_feature_that_the_optimizer_does_not_support_is_refused(
        self, isolatedPolicyKind: KindTable, tag: str, problem: Problem
    ) -> None:
        defineFakeComposedPolicy()
        policy = self.withFake(ALL_OPTIMIZER_TAGS - {tag})

        message = refusal(policy, problem)

        assert "1 need is not met" in message
        assert f"Need '{tag}'" in message
        assert "needed by: problem" in message

    def test_an_equality_is_refused_by_an_optimizer_that_handles_only_inequalities(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        defineFakeComposedPolicy()
        policy = self.withFake(ALL_OPTIMIZER_TAGS - {"constraints:equality"})
        mixture = problemOf(
            [Real("a", 0.0, 1.0), Real("b", 0.0, 1.0)],
            [LinearConstraint({"a": 1.0, "b": 1.0}, 1.0, "=")],
        )

        message = refusal(policy, mixture)

        assert "1 need is not met" in message
        assert "Need 'constraints:equality'" in message

    def test_the_same_problems_are_accepted_when_the_optimizer_supports_the_tag(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        defineFakeComposedPolicy()
        policy = self.withFake(ALL_OPTIMIZER_TAGS)

        resolve(policy, categoricalProblem())

    def test_several_unmet_needs_are_reported_together(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        defineFakeComposedPolicy()
        policy = self.withFake(frozenset({"constraints:linear"}))
        problem = problemOf(
            [Real("a", 0.0, 1.0), Real("b", 0.0, 1.0), Categorical("kind", ["u", "v"])],
            [LinearConstraint({"a": 1.0, "b": 1.0}, 1.0, "=")],
        )

        message = refusal(policy, problem)

        assert "2 needs are not met" in message
        assert "Need 'constraints:equality'" in message
        assert "Need 'space:categorical'" in message


@pytest.mark.usefixtures("kinds")
class TestTheOutcomesOfTheProblem:
    def test_a_binary_outcome_is_refused_by_a_surrogate_that_models_only_continuous_ones(
        self,
    ) -> None:
        problem = problemOf(outcomes=outcomesOf("y", type="binary"))

        message = refusal(composed(), problem)

        assert "1 need is not met" in message
        assert "Need 'outcome_kind:binary'" in message
        assert "surrogate 'variational_gp_classifier_v1'" in message

    def test_a_continuous_outcome_is_refused_by_a_classifier(self) -> None:
        policy = composed(
            surrogate={"type": "variational_gp_classifier_v1"}, acquisition={"type": "ucb_v1"}
        )

        message = refusal(policy, problemOf())

        assert "1 need is not met" in message
        assert "Need 'outcome_kind:continuous'" in message
        assert "surrogate 'single_task_gp_v1'" in message

    def test_a_binary_outcome_is_accepted_by_the_classifier(self) -> None:
        policy = composed(
            surrogate={"type": "variational_gp_classifier_v1"}, acquisition={"type": "ucb_v1"}
        )

        resolve(policy, problemOf(outcomes=outcomesOf("y", type="binary")))

    def test_several_outcomes_are_refused_by_a_surrogate_that_models_only_one(self) -> None:
        policy = composed(
            surrogate={"type": "variational_gp_classifier_v1"},
            acquisition={"type": "straddle_v1"},
        )
        problem = problemOf(outcomes=outcomesOf("y", "z", type="binary"))

        message = refusal(policy, problem, findLevel("y"))

        assert "1 need is not met" in message
        assert "Need 'outputs:multi'" in message
        assert "surrogate 'single_task_gp_v1'" in message

    def test_several_outcomes_are_accepted_by_a_surrogate_that_models_several(self) -> None:
        policy = composed(acquisition={"type": "qlog_nehvi_v1"})

        resolve(policy, problemOf(outcomes=outcomesOf("y", "z")), maximize("y", "z"))


@pytest.mark.usefixtures("kinds")
class TestTheGoal:
    def test_a_goal_with_an_outcome_constraint_is_refused_by_an_acquisition_that_ignores_it(
        self,
    ) -> None:
        goal = maximize(
            "y", limits=[OutcomeConstraint(outcome="z", comparator=">=", bound=1.0)]
        )
        problem = problemOf(outcomes=outcomesOf("y", "z"))

        message = refusal(composed(acquisition={"type": "ucb_v1"}), problem, goal)

        assert "1 need is not met" in message
        assert "Need 'outcome_constraints:supported'" in message
        assert "needed by: goal 'optimize_v1'" in message
        assert "acquisition 'qlog_nei_v1'" in message

    def test_the_same_goal_is_accepted_by_an_acquisition_that_supports_it(self) -> None:
        goal = maximize(
            "y", limits=[OutcomeConstraint(outcome="z", comparator=">=", bound=1.0)]
        )

        resolve(composed(), problemOf(outcomes=outcomesOf("y", "z")), goal)

    def test_an_acquisition_for_another_goal_is_refused(self) -> None:
        message = refusal(composed(acquisition={"type": "straddle_v1"}), problemOf())

        assert "Need 'goal:level_set'" in message
        assert "level_set_v1" in message


class TestAnOpaquePolicy:
    """A policy that holds no component says what it supports in its registry entry, and is
    held to it: the kind of every outcome is a need, so it declares the kinds it can handle."""

    CONTINUOUS = "outcome_kind:continuous"

    def test_one_that_does_not_declare_a_feature_is_refused_with_the_policy_that_does(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        defineFakeOpaquePolicy("bare_v1", supports=frozenset({self.CONTINUOUS}))
        defineFakeOpaquePolicy(
            "capable_v1", supports=frozenset({self.CONTINUOUS, "space:categorical"})
        )

        message = refusal({"type": "bare_v1"}, categoricalProblem())

        assert "1 need is not met" in message
        assert "Need 'space:categorical'" in message
        (supporters,) = [
            line for line in message.splitlines() if line.startswith("  supported by:")
        ]
        assert "policy 'capable_v1'" in supporters
        assert "policy 'bare_v1'" not in supporters

    def test_one_that_declares_the_feature_is_accepted(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        defineFakeOpaquePolicy(
            "capable_v1", supports=frozenset({self.CONTINUOUS, "space:categorical"})
        )

        resolve({"type": "capable_v1"}, categoricalProblem())

    def test_one_that_declares_no_outcome_kind_is_refused_even_on_a_plain_problem(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        # Every outcome has a kind, and the kind is a need: nothing makes an exception for a
        # policy that never reads the outcomes, so such a policy says which kinds it handles.
        defineFakeOpaquePolicy("bare_v1")

        message = refusal({"type": "bare_v1"}, problemOf())

        assert f"Need '{self.CONTINUOUS}'" in message
        assert "needed by: problem" in message

    def test_random_search_is_compatible_with_every_feature_of_a_problem(self) -> None:
        # The real registry: random search is registered there, and declares what it supports.
        rich = problemOf(
            [
                Real("a", 0.0, 1.0),
                Real("b", 0.0, 1.0),
                Categorical("kind", ["u", "v"], dependent_parameters={"v": ["depth"]}),
                Integer("depth", 1, 4),
            ],
            [
                LinearConstraint({"a": 1.0, "b": 1.0}, 1.0, "="),
                NonlinearConstraint("a * b", ">=", 0.01),
            ],
            outcomesOf("y", "z", type="binary"),
        )

        result = resolve({"type": "random_policy_v1"}, rich, maximize("y", "z"))

        assert result.entry.name == "random_policy_v1"


@pytest.mark.usefixtures("kinds")
class TestMessageSnapshot:
    """The message of the combination the roadmap names: a relaxed-only optimizer on a space
    with a categorical parameter. The wording is pinned: a change to it must be deliberate.
    The entries that would work are those of the real tree (the mixed optimizer, and the
    random-candidates optimizer since roadmap task P5-14), so registering another optimizer
    that supports the tag changes this text."""

    EXPECTED = (
        "The chosen components are not compatible: 1 need is not met.\n"
        "Need 'space:categorical' (The search space has unordered choices.)\n"
        "  needed by: problem\n"
        "  supported by: acquisition_optimizer 'botorch_mixed_v1', "
        "acquisition_optimizer 'random_candidates_v1'\n"
        "Suggestion: choose components that support the needs above, or change the problem or "
        "the goal so that they are no longer needed"
    )

    def test_the_message_names_the_optimizers_that_would_work(self) -> None:
        policy = composed(acquisition_optimizer={"type": "botorch_relaxed_v1"})

        message = refusal(policy, categoricalProblem())

        assert message == self.EXPECTED


class TestTheRealComposedPolicy:
    """The tests above resolve through a fake `composed_v1` in an isolated `policy` kind. These
    resolve through the real one, in the process-wide registry and with no fixture, so that the
    fake cannot drift from what it stands for."""

    def test_the_real_entry_has_the_configuration_of_the_fake_and_no_tag(self) -> None:
        entry = KindTable.default().registry("policy").lookup("composed_v1")

        assert entry.config_schema is ComposedPolicyConfig
        assert entry.needs == frozenset()
        assert entry.supports == frozenset()

    def test_a_compatible_configuration_resolves_to_the_real_policy(self) -> None:
        result = resolve(composed())

        assert result.entry.builder.__self__ is ComposedPolicy
        assert isinstance(result.config, ComposedPolicyConfig)
        assert result.config.surrogate.type == "single_task_gp_v1"

    def test_an_incompatible_one_is_refused_with_the_message_that_the_fake_gives(self) -> None:
        # The real `policy` kind also holds random search, which supports the tag and which the
        # isolated kind does not have, so the list of what would work is one entry longer.
        policy = composed(acquisition_optimizer={"type": "botorch_relaxed_v1"})
        expected = TestMessageSnapshot.EXPECTED.replace(
            "'random_candidates_v1'\n", "'random_candidates_v1', policy 'random_policy_v1'\n"
        )

        assert expected != TestMessageSnapshot.EXPECTED
        assert refusal(policy, categoricalProblem()) == expected
