"""What a Pareto front is a front of (roadmap task P7-03, spec 4, 5.7, 5.10)."""

from __future__ import annotations

import dataclasses

import pytest
from best_point_fakes import makeGoal

from planexs.analyses.FrontObjectives import FrontObjectives
from planexs.core.ConfigError import ConfigError
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.goals.OutcomeConstraint import OutcomeConstraint

COMPONENT = "analysis 'pareto_front_v1'"
MIXED = {"yield": "maximize", "cost": "minimize"}


def objectivesOf(goal: object = None, *, constraints: bool = True) -> FrontObjectives:
    """The objectives of a goal, asked for by the analysis."""
    return FrontObjectives.fromGoal(
        goal if goal is not None else makeGoal(MIXED),  # type: ignore[arg-type]
        component=COMPONENT,
        use_outcome_constraints=constraints,
    )


class TestReadingTheGoal:
    """The objectives are the goal's outcomes, each with its own direction."""

    def test_the_directions_are_the_goals_in_the_order_it_names_them(self) -> None:
        assert objectivesOf().directions == (("yield", "maximize"), ("cost", "minimize"))

    def test_another_order_of_the_goal_is_kept(self) -> None:
        goal = makeGoal({"cost": "minimize", "yield": "maximize"})
        assert objectivesOf(goal).directions == (("cost", "minimize"), ("yield", "maximize"))

    def test_three_outcomes_in_three_directions(self) -> None:
        goal = makeGoal({"a": "maximize", "b": "minimize", "c": "maximize"})
        assert objectivesOf(goal).directions == (
            ("a", "maximize"),
            ("b", "minimize"),
            ("c", "maximize"),
        )

    def test_there_is_no_constraint_when_the_goal_has_none(self) -> None:
        assert objectivesOf().constraints == ()

    def test_the_constraints_of_the_goal_are_kept_when_asked_for(self) -> None:
        goal = makeGoal({**MIXED}, constraints=[("qps", "<=", 5.0), ("lag", ">=", 1.0)])
        assert objectivesOf(goal).constraints == (
            OutcomeConstraint(outcome="qps", comparator="<=", bound=5.0),
            OutcomeConstraint(outcome="lag", comparator=">=", bound=1.0),
        )

    def test_the_constraints_are_left_out_when_not_asked_for(self) -> None:
        goal = makeGoal({**MIXED}, constraints=[("qps", "<=", 5.0)])
        assert objectivesOf(goal, constraints=False).constraints == ()

    def test_the_objectives_are_frozen(self) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            objectivesOf().directions = ()  # type: ignore[misc]


class TestWhatIsRefused:
    """A front is the answer to several outcomes with no preference between them."""

    def test_a_goal_that_is_not_an_optimize_goal_is_refused(self) -> None:
        goal = ExploreGoal.fromConfig(ExploreGoalConfig())
        with pytest.raises(ConfigError) as caught:
            objectivesOf(goal)
        assert caught.value.field_path == "goal"
        assert COMPONENT in str(caught.value)

    def test_one_outcome_has_a_best_point_and_no_front(self) -> None:
        with pytest.raises(ConfigError) as caught:
            objectivesOf(makeGoal({"yield": "maximize"}))
        assert caught.value.field_path == "goal.outcomes"
        assert "'yield'" in str(caught.value)
        assert "best_observed_v1" in str(caught.value)

    def test_weights_make_one_scalar_preference_and_are_refused(self) -> None:
        goal = makeGoal(MIXED, weights={"yield": 1.0, "cost": 2.0})
        with pytest.raises(ConfigError) as caught:
            objectivesOf(goal)
        assert caught.value.field_path == "goal.weights"
        assert "weights" in str(caught.value)

    def test_the_message_names_the_analysis(self) -> None:
        with pytest.raises(ConfigError, match="pareto_front_v1"):
            objectivesOf(makeGoal({"yield": "maximize"}))


class TestSigned:
    """Every objective becomes a maximization: a lower cost is a higher number."""

    def test_a_maximized_outcome_keeps_its_value_and_a_minimized_one_is_negated(self) -> None:
        assert objectivesOf().signed({"yield": 4.0, "cost": 3.0}) == (4.0, -3.0)

    def test_the_order_is_the_order_of_the_directions(self) -> None:
        goal = makeGoal({"cost": "minimize", "yield": "maximize"})
        assert objectivesOf(goal).signed({"yield": 4.0, "cost": 3.0}) == (-3.0, 4.0)

    def test_outcomes_that_are_not_objectives_are_ignored(self) -> None:
        assert objectivesOf().signed({"yield": 4.0, "cost": 3.0, "qps": 99.0}) == (4.0, -3.0)

    def test_a_negative_value_of_a_minimized_outcome_becomes_positive(self) -> None:
        assert objectivesOf().signed({"yield": 0.0, "cost": -2.5}) == (0.0, 2.5)

    def test_a_lower_cost_is_a_higher_signed_number(self) -> None:
        objectives = objectivesOf()
        assert (
            objectives.signed({"yield": 1.0, "cost": 1.0})[1]
            > objectives.signed({"yield": 1.0, "cost": 2.0})[1]
        )


class TestOutcomesNeeded:
    """The outcomes whose values the objectives read."""

    def test_the_optimized_outcomes_alone_when_there_is_no_constraint(self) -> None:
        assert objectivesOf().outcomesNeeded() == ("yield", "cost")

    def test_the_constrained_outcomes_that_are_not_optimized_follow(self) -> None:
        goal = makeGoal({**MIXED}, constraints=[("qps", "<=", 5.0)])
        assert objectivesOf(goal).outcomesNeeded() == ("yield", "cost", "qps")

    def test_an_outcome_that_is_both_optimized_and_constrained_is_listed_once(self) -> None:
        goal = makeGoal({**MIXED}, constraints=[("yield", ">=", 1.0), ("qps", "<=", 5.0)])
        assert objectivesOf(goal).outcomesNeeded() == ("yield", "cost", "qps")

    def test_the_constraints_do_not_count_when_they_are_left_out(self) -> None:
        goal = makeGoal({**MIXED}, constraints=[("qps", "<=", 5.0)])
        assert objectivesOf(goal, constraints=False).outcomesNeeded() == ("yield", "cost")


class TestRequireCovered:
    """A goal that names an outcome the source does not hold is named."""

    def test_covered_outcomes_pass(self) -> None:
        objectivesOf().requireCovered(
            ["cost", "yield", "extra"], component=COMPONENT, covered_by="the problem"
        )

    def test_a_missing_optimized_outcome_is_named_with_those_that_exist(self) -> None:
        with pytest.raises(ConfigError) as caught:
            objectivesOf().requireCovered(
                ["yield"], component=COMPONENT, covered_by="the surrogate"
            )
        message = str(caught.value)
        assert "['cost']" in message
        assert "the surrogate" in message
        assert "'yield'" in message
        assert caught.value.field_path == "goal.outcomes"

    def test_a_missing_constrained_outcome_is_named_too(self) -> None:
        goal = makeGoal({**MIXED}, constraints=[("qps", "<=", 5.0)])
        with pytest.raises(ConfigError, match=r"\['qps'\]"):
            objectivesOf(goal).requireCovered(
                ["yield", "cost"], component=COMPONENT, covered_by="the problem"
            )

    def test_a_constraint_that_is_left_out_is_not_needed(self) -> None:
        goal = makeGoal({**MIXED}, constraints=[("qps", "<=", 5.0)])
        objectivesOf(goal, constraints=False).requireCovered(
            ["yield", "cost"], component=COMPONENT, covered_by="the problem"
        )


class TestIsFeasible:
    """A point is admitted when it meets every outcome constraint."""

    def test_every_point_is_admitted_when_there_is_no_constraint(self) -> None:
        assert objectivesOf().isFeasible({"yield": -1e9, "cost": 1e9})

    def test_a_point_that_breaks_a_limit_is_not_admitted(self) -> None:
        goal = makeGoal({**MIXED}, constraints=[("qps", ">=", 10.0)])
        assert objectivesOf(goal).isFeasible({"qps": 12.0})
        assert not objectivesOf(goal).isFeasible({"qps": 9.0})

    def test_the_bound_itself_is_met(self) -> None:
        goal = makeGoal({**MIXED}, constraints=[("qps", ">=", 10.0), ("lag", "<=", 3.0)])
        assert objectivesOf(goal).isFeasible({"qps": 10.0, "lag": 3.0})

    def test_every_constraint_must_hold(self) -> None:
        goal = makeGoal({**MIXED}, constraints=[("qps", ">=", 10.0), ("lag", "<=", 3.0)])
        assert not objectivesOf(goal).isFeasible({"qps": 12.0, "lag": 3.5})

    def test_a_constraint_left_out_admits_everything(self) -> None:
        goal = makeGoal({**MIXED}, constraints=[("qps", ">=", 10.0)])
        assert objectivesOf(goal, constraints=False).isFeasible({"qps": 0.0})
