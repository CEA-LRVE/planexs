"""How an optimize goal ranks points and which it admits (roadmap task P7-02, spec 4, 5.7)."""

from __future__ import annotations

import dataclasses

import pytest
from best_point_fakes import makeGoal

from planexs.analyses.ScalarObjective import ScalarObjective
from planexs.core.ConfigError import ConfigError
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig

COMPONENT = "analysis 'best_observed_v1'"


def objectiveOf(goal: object = None, *, constraints: bool = True) -> ScalarObjective:
    """The objective of a goal, asked for by a made-up analysis."""
    return ScalarObjective.fromGoal(
        goal if goal is not None else makeGoal(),  # type: ignore[arg-type]
        component=COMPONENT,
        use_outcome_constraints=constraints,
    )


class TestTheDirectionOfAnOutcome:
    """A higher score is always a better point."""

    def test_a_maximized_outcome_scores_as_its_value(self) -> None:
        objective = objectiveOf(makeGoal({"yield": "maximize"}))
        assert objective.coefficients == (("yield", 1.0),)
        assert objective.score({"yield": 4.0}) == 4.0

    def test_a_minimized_outcome_scores_as_minus_its_value(self) -> None:
        objective = objectiveOf(makeGoal({"yield": "minimize"}))
        assert objective.coefficients == (("yield", -1.0),)
        assert objective.score({"yield": 4.0}) == -4.0

    def test_the_lower_value_is_the_better_score_when_minimizing(self) -> None:
        objective = objectiveOf(makeGoal({"yield": "minimize"}))
        assert objective.score({"yield": 2.0}) > objective.score({"yield": 9.0})

    def test_a_value_that_is_not_optimized_does_not_count(self) -> None:
        objective = objectiveOf(makeGoal({"yield": "maximize"}))
        assert objective.score({"yield": 4.0, "qps": 1e9}) == 4.0


class TestWeights:
    """Several outcomes with weights are one scalar preference."""

    def test_the_score_is_the_weighted_sum_in_each_direction(self) -> None:
        goal = makeGoal(
            {"yield": "maximize", "qps": "minimize"}, weights={"yield": 2.0, "qps": 0.5}
        )
        objective = objectiveOf(goal)
        assert objective.coefficients == (("yield", 2.0), ("qps", -0.5))
        assert objective.score({"yield": 3.0, "qps": 4.0}) == 2.0 * 3.0 - 0.5 * 4.0

    def test_a_weight_scales_one_outcome_and_keeps_the_order(self) -> None:
        objective = objectiveOf(makeGoal({"yield": "maximize"}, weights={"yield": 0.25}))
        assert objective.score({"yield": 8.0}) == 2.0

    def test_the_weights_are_matched_by_name_and_not_by_position(self) -> None:
        goal = makeGoal(
            {"qps": "maximize", "yield": "maximize"}, weights={"yield": 10.0, "qps": 1.0}
        )
        assert dict(objectiveOf(goal).coefficients) == {"qps": 1.0, "yield": 10.0}


class TestWhatIsRefused:
    """A goal that has no single best point is refused, with a way to fix it."""

    def test_several_outcomes_with_no_weights_are_a_pareto_problem(self) -> None:
        goal = makeGoal({"yield": "maximize", "qps": "maximize"})
        with pytest.raises(ConfigError) as caught:
            objectiveOf(goal)
        text = str(caught.value)
        assert "Pareto problem" in text
        assert COMPONENT in text
        assert "goal.weights" in text
        assert "give a weight to each outcome" in text

    def test_a_goal_that_is_not_an_optimize_goal_is_refused(self) -> None:
        goal = ExploreGoal.fromConfig(ExploreGoalConfig())
        with pytest.raises(ConfigError) as caught:
            objectiveOf(goal)
        text = str(caught.value)
        assert "is not an optimize goal" in text
        assert "goal 'explore_v1'" in text
        assert COMPONENT in text


class TestOutcomesNeeded:
    """The outcomes whose values the objective reads: optimized first, then constrained."""

    def test_the_optimized_outcome_alone(self) -> None:
        assert objectiveOf(makeGoal()).outcomesNeeded() == ("yield",)

    def test_a_constrained_outcome_follows_the_optimized_ones(self) -> None:
        goal = makeGoal(constraints=[("qps", ">=", 10.0)])
        assert objectiveOf(goal).outcomesNeeded() == ("yield", "qps")

    def test_an_outcome_both_optimized_and_constrained_is_named_once(self) -> None:
        goal = makeGoal(constraints=[("yield", ">=", 1.0), ("yield", "<=", 9.0)])
        assert objectiveOf(goal).outcomesNeeded() == ("yield",)

    def test_a_constraint_that_is_left_out_needs_no_outcome(self) -> None:
        goal = makeGoal(constraints=[("qps", ">=", 10.0)])
        assert objectiveOf(goal, constraints=False).outcomesNeeded() == ("yield",)


class TestRequireCovered:
    """The outcomes the objective reads must exist where the values come from."""

    def test_nothing_is_raised_when_every_outcome_is_covered(self) -> None:
        goal = makeGoal(constraints=[("qps", ">=", 10.0)])
        objectiveOf(goal).requireCovered(
            ["qps", "yield", "other"], component=COMPONENT, covered_by="the problem"
        )

    def test_a_missing_outcome_is_named_with_the_ones_that_exist(self) -> None:
        goal = makeGoal(constraints=[("qps", ">=", 10.0)])
        with pytest.raises(ConfigError) as caught:
            objectiveOf(goal).requireCovered(
                ["yield"], component=COMPONENT, covered_by="the surrogate"
            )
        text = str(caught.value)
        assert "['qps']" in text
        assert "the surrogate does not cover" in text
        assert "'yield'" in text
        assert COMPONENT in text
        assert "goal.outcomes" in text

    def test_no_outcome_at_all_is_said_so(self) -> None:
        with pytest.raises(ConfigError, match="It covers: none"):
            objectiveOf().requireCovered([], component=COMPONENT, covered_by="the problem")


class TestFeasibility:
    """A point is admitted if it meets every outcome constraint."""

    def test_without_constraints_every_point_is_feasible(self) -> None:
        assert objectiveOf().isFeasible({"yield": 1.0})

    def test_a_less_or_equal_constraint(self) -> None:
        objective = objectiveOf(makeGoal(constraints=[("qps", "<=", 10.0)]))
        assert objective.isFeasible({"yield": 1.0, "qps": 9.0})
        assert not objective.isFeasible({"yield": 1.0, "qps": 11.0})

    def test_a_greater_or_equal_constraint(self) -> None:
        objective = objectiveOf(makeGoal(constraints=[("qps", ">=", 10.0)]))
        assert objective.isFeasible({"yield": 1.0, "qps": 11.0})
        assert not objective.isFeasible({"yield": 1.0, "qps": 9.0})

    @pytest.mark.parametrize("comparator", ["<=", ">="])
    def test_the_bound_itself_is_met(self, comparator: str) -> None:
        objective = objectiveOf(makeGoal(constraints=[("qps", comparator, 10.0)]))
        assert objective.isFeasible({"yield": 1.0, "qps": 10.0})

    def test_two_constraints_on_one_outcome_state_a_band(self) -> None:
        goal = makeGoal(constraints=[("qps", ">=", 5.0), ("qps", "<=", 10.0)])
        objective = objectiveOf(goal)
        assert [
            objective.isFeasible({"yield": 0.0, "qps": q}) for q in (4.0, 5.0, 10.0, 11.0)
        ] == [
            False,
            True,
            True,
            False,
        ]

    def test_every_constraint_must_hold(self) -> None:
        goal = makeGoal(constraints=[("qps", ">=", 5.0), ("yield", "<=", 3.0)])
        objective = objectiveOf(goal)
        assert objective.isFeasible({"yield": 2.0, "qps": 6.0})
        assert not objective.isFeasible({"yield": 4.0, "qps": 6.0})
        assert not objective.isFeasible({"yield": 2.0, "qps": 4.0})

    def test_a_constraint_that_is_left_out_admits_everything(self) -> None:
        goal = makeGoal(constraints=[("qps", ">=", 5.0)])
        objective = objectiveOf(goal, constraints=False)
        assert objective.constraints == ()
        assert objective.isFeasible({"yield": 1.0, "qps": -1e9})


class TestFrozen:
    """The objective never changes after it is made."""

    def test_a_field_cannot_be_assigned(self) -> None:
        objective = objectiveOf()
        with pytest.raises(dataclasses.FrozenInstanceError):
            objective.coefficients = ()  # type: ignore[misc]
