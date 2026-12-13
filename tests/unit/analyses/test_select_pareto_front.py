"""Picking the Pareto front out of ranked points (roadmap task P7-03, spec 5.10, FR2)."""

from __future__ import annotations

import pytest
from best_point_fakes import makeGoal

from planexs.analyses.FrontObjectives import FrontObjectives
from planexs.analyses.ParetoFrontResult import ParetoFrontResult
from planexs.analyses.RankedPoint import RankedPoint
from planexs.analyses.selectParetoFront import selectParetoFront

COMPONENT = "analysis 'pareto_front_v1'"


def objectives(constraints: list[tuple[str, str, float]] | None = None) -> FrontObjectives:
    """Maximize the yield, minimize the cost, with the given outcome constraints."""
    goal = makeGoal({"yield": "maximize", "cost": "minimize"}, constraints=constraints or [])
    return FrontObjectives.fromGoal(goal, component=COMPONENT, use_outcome_constraints=True)


def ranked(
    trial_ids: tuple[int, ...], yield_: float, cost: float, **others: float
) -> RankedPoint:
    """A point that the given trials stand for, with the given values."""
    return RankedPoint(
        parameters={"x0": 0.1 * (min(trial_ids) + 1), "x1": 0.5},
        values={"yield": yield_, "cost": cost, **others},
        trial_ids=trial_ids,
    )


def select(
    points: list[RankedPoint], front: FrontObjectives | None = None
) -> ParetoFrontResult:
    """Runs the selection with a fixed analysis name, source and version."""
    return selectParetoFront(
        points,
        objectives() if front is None else front,
        analysis="pareto_front_v1",
        source="observed",
        history_version=7,
    )


class TestTheFront:
    """The points that nothing beats."""

    def test_a_known_set(self) -> None:
        points = [
            ranked((0,), 1.0, 1.0),  # on the front: the cheapest
            ranked((1,), 2.0, 3.0),  # beaten by (3, 2): a lower yield and a higher cost
            ranked((2,), 3.0, 2.0),  # on the front
            ranked((3,), 5.0, 5.0),  # on the front: the best yield
            ranked((4,), 0.5, 4.0),  # beaten by everything cheaper with more yield
        ]
        result = select(points)
        assert result.trial_ids == (0, 2, 3)

    def test_the_direction_of_each_outcome_decides(self) -> None:
        points = [ranked((0,), 1.0, 1.0), ranked((1,), 3.0, 2.0)]
        assert select(points).trial_ids == (0, 1)  # maximize the yield, minimize the cost
        both_up = FrontObjectives.fromGoal(
            makeGoal({"yield": "maximize", "cost": "maximize"}),
            component=COMPONENT,
            use_outcome_constraints=True,
        )
        assert select(points, both_up).trial_ids == (1,)

    def test_the_result_says_what_it_is_a_front_of(self) -> None:
        result = select([ranked((0,), 1.0, 1.0)])
        assert [(o.outcome, o.direction) for o in result.objectives] == [
            ("yield", "maximize"),
            ("cost", "minimize"),
        ]
        assert (result.analysis, result.source, result.history_version) == (
            "pareto_front_v1",
            "observed",
            7,
        )

    def test_a_point_keeps_its_parameters_and_all_its_values(self) -> None:
        result = select([ranked((4,), 2.0, 3.0, qps=9.5)])
        (only,) = result.points
        assert dict(only.parameters) == {"x0": 0.1 * 5, "x1": 0.5}
        assert dict(only.values) == {"yield": 2.0, "cost": 3.0, "qps": 9.5}
        assert only.std is None

    def test_the_standard_deviation_of_a_prediction_is_carried(self) -> None:
        point = RankedPoint(
            parameters={"x0": 0.2},
            values={"yield": 2.0, "cost": 3.0},
            std={"yield": 0.1, "cost": 0.3},
            trial_ids=(0,),
        )
        result = selectParetoFront(
            [point],
            objectives(),
            analysis="pareto_front_v1",
            source="posterior_mean",
            history_version=1,
        )
        assert dict(result.points[0].std or {}) == {"yield": 0.1, "cost": 0.3}


class TestTies:
    """Equal points are all on the front."""

    def test_trials_with_the_same_values_are_all_kept(self) -> None:
        points = [ranked((0,), 2.0, 2.0), ranked((1,), 2.0, 2.0), ranked((2,), 1.0, 1.0)]
        result = select(points)
        assert result.trial_ids == (0, 1, 2)
        assert len(result.points) == 3

    def test_equal_points_that_are_beaten_are_all_dropped(self) -> None:
        points = [ranked((0,), 1.0, 2.0), ranked((1,), 1.0, 2.0), ranked((2,), 3.0, 1.0)]
        assert select(points).trial_ids == (2,)


class TestTheCounts:
    """What was looked at, and what was admitted."""

    def test_the_counts_follow_the_trials_that_the_points_stand_for(self) -> None:
        points = [ranked((0, 3), 1.0, 1.0), ranked((1,), 3.0, 2.0), ranked((2,), 0.0, 9.0)]
        result = select(points)
        assert (result.n_completed, result.n_feasible) == (4, 4)
        assert result.trial_ids == (0, 1, 3)

    def test_a_point_that_stands_for_several_trials_lists_them_in_order(self) -> None:
        result = select([ranked((5, 2, 9), 1.0, 1.0)])
        assert result.points[0].trial_ids == (2, 5, 9)

    def test_no_point_is_an_empty_front(self) -> None:
        result = select([])
        assert result.points == ()
        assert (result.n_completed, result.n_feasible) == (0, 0)


class TestConstraints:
    """The constraints are applied before the front is taken."""

    def test_a_point_that_breaks_a_limit_is_set_aside(self) -> None:
        points = [ranked((0,), 1.0, 1.0, qps=1.0), ranked((1,), 3.0, 2.0, qps=20.0)]
        result = select(points, objectives([("qps", ">=", 10.0)]))
        assert result.trial_ids == (1,)
        assert (result.n_completed, result.n_feasible) == (2, 1)

    def test_a_feasible_point_that_only_an_infeasible_one_beats_is_on_the_front(self) -> None:
        points = [
            ranked((0,), 5.0, 1.0, qps=1.0),  # the best of all, but it breaks the limit
            ranked((1,), 3.0, 2.0, qps=20.0),  # beaten only by trial 0
        ]
        result = select(points, objectives([("qps", ">=", 10.0)]))
        assert result.trial_ids == (1,)

    def test_without_the_constraints_the_infeasible_point_beats_it(self) -> None:
        points = [ranked((0,), 5.0, 1.0, qps=1.0), ranked((1,), 3.0, 2.0, qps=20.0)]
        unconstrained = FrontObjectives.fromGoal(
            makeGoal(
                {"yield": "maximize", "cost": "minimize"}, constraints=[("qps", ">=", 10.0)]
            ),
            component=COMPONENT,
            use_outcome_constraints=False,
        )
        assert select(points, unconstrained).trial_ids == (0,)

    def test_no_feasible_point_is_an_empty_front_with_the_counts(self) -> None:
        points = [ranked((0,), 1.0, 1.0, qps=1.0), ranked((1,), 2.0, 2.0, qps=2.0)]
        result = select(points, objectives([("qps", ">=", 10.0)]))
        assert result.points == ()
        assert (result.n_completed, result.n_feasible) == (2, 0)

    def test_the_bound_itself_is_feasible(self) -> None:
        result = select([ranked((0,), 1.0, 1.0, qps=10.0)], objectives([("qps", ">=", 10.0)]))
        assert result.trial_ids == (0,)


class TestTheOrder:
    """The front is listed in the order of its first trial."""

    def test_the_order_does_not_depend_on_the_order_of_the_input(self) -> None:
        points = [ranked((4,), 1.0, 1.0), ranked((1,), 3.0, 2.0), ranked((2,), 5.0, 5.0)]
        forward = select(points)
        backward = select(points[::-1])
        assert [p.trial_ids for p in forward.points] == [(1,), (2,), (4,)]
        assert forward == backward


class TestAPointWithNoTrial:
    """A front is made of evaluated points."""

    def test_a_point_that_stands_for_no_trial_is_refused(self) -> None:
        candidate = RankedPoint(parameters={"x0": 0.1}, values={"yield": 1.0, "cost": 1.0})
        with pytest.raises(ValueError, match="at least one trial"):
            select([ranked((0,), 2.0, 2.0), candidate])
