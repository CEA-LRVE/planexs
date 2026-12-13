"""What `no_improvement_v1` needs and supports (roadmap task P7-09, specification 5.12, 10.6).

It reads the trials and ranks them by the scalar objective of an optimize goal, so it needs
`goal:optimize` and `objectives:single`, as `best_observed_v1` does, and no tag about the
posterior. The compatibility check is run with the real registry entries: the goals, the
criterion and the surrogates. A declared need must be refused when it is not met, and the
declaration must be truthful: a goal that the check refuses is one that `evaluate` refuses too.
"""

from __future__ import annotations

from typing import Any

import pytest
from no_improvement_fakes import makeCriterion, makeGoal, makeState, yields

import planexs.goals
import planexs.stopping
import planexs.surrogates  # noqa: F401
from planexs.core.checkCompatibility import checkCompatibility
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ConfigError import ConfigError
from planexs.core.DeclaredParticipant import DeclaredParticipant
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.goals.LevelSetGoal import LevelSetGoal
from planexs.goals.LevelSetGoalConfig import LevelSetGoalConfig
from planexs.stopping.stoppingRegistry import stoppingRegistry
from planexs.surrogates.surrogateRegistry import surrogateRegistry

NAME = "no_improvement_v1"


def participant() -> DeclaredParticipant:
    """The participant for the registered criterion."""
    return DeclaredParticipant.fromEntry("stopping", stoppingRegistry().lookup(NAME))


class TestWhatItDeclares:
    def test_it_needs_an_optimize_goal_with_a_single_objective_and_supports_nothing(
        self,
    ) -> None:
        entry = stoppingRegistry().lookup(NAME)

        assert entry.needs == {"goal:optimize", "objectives:single"}
        assert entry.supports == frozenset()

    def test_it_needs_nothing_about_the_posterior(self) -> None:
        needs = stoppingRegistry().lookup(NAME).needs

        assert not any(tag.startswith("posterior:") for tag in needs)

    def test_the_entry_has_a_one_line_description(self) -> None:
        description = stoppingRegistry().lookup(NAME).description

        assert description
        assert "\n" not in description

    def test_a_built_criterion_declares_what_its_entry_declares(self) -> None:
        criterion = makeCriterion(5)

        assert criterion.needs == {"goal:optimize", "objectives:single"}
        assert criterion.supports == frozenset()
        assert criterion.label == "stopping 'no_improvement_v1'"


class TestGoalsThatMeetTheNeeds:
    def test_a_goal_with_one_outcome(self) -> None:
        checkCompatibility([makeGoal(), participant()])

    def test_a_goal_with_one_minimized_outcome(self) -> None:
        checkCompatibility([makeGoal({"yield": "minimize"}), participant()])

    def test_a_weighted_goal_is_a_single_objective_goal(self) -> None:
        goal = makeGoal(
            {"yield": "maximize", "qps": "minimize"}, weights={"yield": 1.0, "qps": 2.0}
        )

        checkCompatibility([goal, participant()])

    def test_a_goal_with_outcome_constraints_adds_a_need_that_this_criterion_does_not_meet(
        self,
    ) -> None:
        # The need `outcome_constraints:supported` is the goal's own and an acquisition meets
        # it. The criterion reads the constraints but does not choose points under them, so it
        # does not declare the tag: it would hide that the policy cannot enforce the limit.
        goal = makeGoal(constraints=[("qps", ">=", 10.0)])

        with pytest.raises(CompatibilityError, match="outcome_constraints:supported"):
            checkCompatibility([goal, participant()])

        assert "outcome_constraints:supported" not in stoppingRegistry().lookup(NAME).supports

    def test_it_works_whatever_the_surrogate_supports(self) -> None:
        # No surrogate participant at all: nothing about the posterior is needed.
        checkCompatibility([makeGoal(), participant()])

    @pytest.mark.parametrize("name", surrogateRegistry().names())
    def test_with_each_registered_surrogate(self, name: str) -> None:
        surrogate = DeclaredParticipant.fromEntry(
            "surrogate", surrogateRegistry().lookup(name)
        )

        checkCompatibility([makeGoal(), participant(), surrogate])


class TestGoalsThatDoNot:
    def test_a_pareto_goal_is_refused_with_the_need_and_the_criterion_named(self) -> None:
        goal = makeGoal({"yield": "maximize", "qps": "maximize"})

        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([goal, participant()])

        text = str(caught.value)
        assert "objectives:single" in text
        assert "stopping 'no_improvement_v1'" in text

    def test_a_goal_of_another_type_is_refused(self) -> None:
        goal = ExploreGoal.fromConfig(ExploreGoalConfig())

        with pytest.raises(CompatibilityError, match="goal:optimize"):
            checkCompatibility([goal, participant()])

    def test_a_level_set_goal_is_refused(self) -> None:
        goal = LevelSetGoal.fromConfig(LevelSetGoalConfig(outcome="yield", level=0.5))

        with pytest.raises(CompatibilityError, match="goal:optimize"):
            checkCompatibility([goal, participant()])

    def test_with_no_goal_at_all_the_needs_are_unmet(self) -> None:
        with pytest.raises(CompatibilityError, match="goal:optimize"):
            checkCompatibility([participant()])


class TestTheDeclarationIsTruthful:
    """A goal that the check refuses is a goal that the criterion cannot answer, and a goal
    that the check accepts is one that it can."""

    @pytest.mark.parametrize(
        "goal",
        [
            ExploreGoal.fromConfig(ExploreGoalConfig()),
            LevelSetGoal.fromConfig(LevelSetGoalConfig(outcome="yield", level=0.5)),
            makeGoal({"yield": "maximize", "qps": "maximize"}),
        ],
        ids=["explore", "level set", "pareto"],
    )
    def test_evaluate_refuses_what_the_check_refuses(self, goal: AbstractGoal[Any]) -> None:
        with pytest.raises(CompatibilityError):
            checkCompatibility([goal, participant()])
        with pytest.raises(ConfigError, match="stopping 'no_improvement_v1'"):
            makeCriterion(3).evaluate(makeState(yields([1.0, 2.0]), goal=goal))

    @pytest.mark.parametrize(
        "goal",
        [
            makeGoal(),
            makeGoal({"yield": "minimize"}),
            makeGoal(
                {"yield": "maximize", "qps": "minimize"}, weights={"yield": 1.0, "qps": 1.0}
            ),
        ],
        ids=["maximize", "minimize", "weighted"],
    )
    def test_evaluate_answers_what_the_check_accepts(self, goal: AbstractGoal[Any]) -> None:
        checkCompatibility([goal, participant()])

        decision = makeCriterion(3, goal=goal).evaluate(makeState([], goal=goal))

        assert decision.stop is False
