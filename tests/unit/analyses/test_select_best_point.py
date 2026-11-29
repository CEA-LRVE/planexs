"""The choice of the best of ranked points (roadmap task P7-02, specification 5.10)."""

from __future__ import annotations

import dataclasses
from typing import Literal

import pytest
from best_point_fakes import makeGoal

from planexs.analyses.BestPointResult import BestPointResult
from planexs.analyses.RankedPoint import RankedPoint
from planexs.analyses.ScalarObjective import ScalarObjective
from planexs.analyses.selectBestPoint import selectBestPoint


def objectiveOf(*, direction: str = "maximize", constraints: bool = False) -> ScalarObjective:
    """The objective for `yield`, with a floor of 10 on `qps` if `constraints` is true."""
    goal = makeGoal(
        {"yield": direction},
        constraints=[("qps", ">=", 10.0)] if constraints else (),
    )
    return ScalarObjective.fromGoal(
        goal, component="analysis 'fake_v1'", use_outcome_constraints=True
    )


def pointAt(x: float, value: float, *ids: int, qps: float = 100.0) -> RankedPoint:
    """A point at `x0 = x` whose yield is `value`, standing for the trials `ids`."""
    return RankedPoint(
        parameters={"x0": x}, values={"yield": value, "qps": qps}, trial_ids=tuple(ids)
    )


def select(
    points: list[RankedPoint],
    objective: ScalarObjective | None = None,
    *,
    source: Literal["observed", "posterior_mean"] = "observed",
) -> BestPointResult:
    """Selects with a made-up analysis name and version 4."""
    return selectBestPoint(
        points,
        objectiveOf() if objective is None else objective,
        analysis="fake_v1",
        source=source,
        history_version=4,
    )


class TestTheBestPoint:
    """The best score wins, in the direction of the goal."""

    def test_the_highest_value_wins_when_maximizing(self) -> None:
        result = select([pointAt(0.1, 1.0, 0), pointAt(0.2, 5.0, 1), pointAt(0.3, 3.0, 2)])
        assert result.trial_id == 1
        assert result.parameters == {"x0": 0.2}
        assert result.values == {"yield": 5.0, "qps": 100.0}

    def test_the_lowest_value_wins_when_minimizing(self) -> None:
        points = [pointAt(0.1, 4.0, 0), pointAt(0.2, 2.0, 1), pointAt(0.3, 9.0, 2)]
        assert select(points, objectiveOf(direction="minimize")).trial_id == 1

    def test_a_negative_value_is_ranked_correctly(self) -> None:
        points = [pointAt(0.1, -4.0, 0), pointAt(0.2, -2.0, 1)]
        assert select(points).trial_id == 1
        assert select(points, objectiveOf(direction="minimize")).trial_id == 0

    def test_the_result_names_the_analysis_the_source_and_the_history(self) -> None:
        result = select([pointAt(0.1, 1.0, 0)], source="posterior_mean")
        assert result.analysis == "fake_v1"
        assert result.source == "posterior_mean"
        assert result.history_version == 4

    def test_a_single_point_is_the_answer(self) -> None:
        result = select([pointAt(0.1, 1.0, 7)])
        assert (result.trial_id, result.tied_trial_ids) == (7, (7,))

    def test_the_standard_deviation_of_the_winner_is_passed_on(self) -> None:
        winner = dataclasses.replace(pointAt(0.2, 5.0, 1), std={"yield": 0.3, "qps": 1.0})
        result = select([pointAt(0.1, 1.0, 0), winner], source="posterior_mean")
        assert result.std == {"yield": 0.3, "qps": 1.0}


class TestTies:
    """Equal scores go to the first point, and every tied trial is reported."""

    def test_the_first_of_several_tied_trials_is_the_answer(self) -> None:
        points = [pointAt(0.1, 1.0, 0), pointAt(0.2, 5.0, 1), pointAt(0.3, 5.0, 2)]
        result = select(points)
        assert result.trial_id == 1
        assert result.parameters == {"x0": 0.2}
        assert result.tied_trial_ids == (1, 2)

    def test_the_order_of_the_points_is_the_order_of_preference(self) -> None:
        points = [pointAt(0.3, 5.0, 2), pointAt(0.2, 5.0, 1)]
        assert select(points).trial_id == 2
        assert select(points[::-1]).trial_id == 1

    def test_a_point_that_stands_for_several_trials_reports_all_of_them(self) -> None:
        result = select([pointAt(0.1, 1.0, 0, 3), pointAt(0.2, 5.0, 1, 4)])
        assert result.trial_id == 1
        assert result.tied_trial_ids == (1, 4)

    def test_the_answer_is_the_earliest_trial_of_its_point(self) -> None:
        result = select([pointAt(0.2, 5.0, 4, 1)])
        assert result.trial_id == 1
        assert result.tied_trial_ids == (1, 4)

    def test_tied_trials_are_listed_in_ascending_order(self) -> None:
        points = [pointAt(0.1, 5.0, 6), pointAt(0.2, 5.0, 2), pointAt(0.3, 5.0, 4)]
        assert select(points).tied_trial_ids == (2, 4, 6)

    def test_a_tie_is_an_exact_equality(self) -> None:
        points = [pointAt(0.1, 5.0, 0), pointAt(0.2, 5.0 + 1e-12, 1)]
        result = select(points)
        assert result.trial_id == 1
        assert result.tied_trial_ids == (1,)

    def test_a_trial_is_preferred_to_a_candidate_that_ties_with_it(self) -> None:
        trial = pointAt(0.1, 5.0, 3)
        candidate = pointAt(0.2, 5.0)
        assert select([trial, candidate]).trial_id == 3

    def test_a_candidate_that_is_better_is_the_answer_and_is_no_trial(self) -> None:
        result = select([pointAt(0.1, 5.0, 3), pointAt(0.2, 6.0)])
        assert result.trial_id is None
        assert result.tied_trial_ids == ()
        assert result.parameters == {"x0": 0.2}
        assert result.n_completed == 1


class TestFeasibility:
    """A point that breaks a constraint is set aside, however good it is."""

    def test_an_infeasible_point_is_passed_over(self) -> None:
        points = [pointAt(0.1, 9.0, 0, qps=5.0), pointAt(0.2, 4.0, 1, qps=50.0)]
        result = select(points, objectiveOf(constraints=True))
        assert result.trial_id == 1
        assert (result.n_completed, result.n_feasible) == (2, 1)

    def test_without_the_constraint_the_better_point_wins(self) -> None:
        points = [pointAt(0.1, 9.0, 0, qps=5.0), pointAt(0.2, 4.0, 1, qps=50.0)]
        assert select(points, objectiveOf(constraints=False)).trial_id == 0

    def test_a_tie_is_only_among_the_feasible_points(self) -> None:
        points = [
            pointAt(0.1, 5.0, 0, qps=1.0),
            pointAt(0.2, 5.0, 1, qps=50.0),
            pointAt(0.3, 5.0, 2, qps=60.0),
        ]
        result = select(points, objectiveOf(constraints=True))
        assert result.trial_id == 1
        assert result.tied_trial_ids == (1, 2)
        assert (result.n_completed, result.n_feasible) == (3, 2)

    def test_the_count_of_feasible_trials_counts_every_trial_of_a_point(self) -> None:
        points = [pointAt(0.1, 9.0, 0, 1, qps=5.0), pointAt(0.2, 4.0, 2, 3, 4, qps=50.0)]
        result = select(points, objectiveOf(constraints=True))
        assert (result.n_completed, result.n_feasible) == (5, 3)

    def test_when_no_point_is_feasible_the_answer_is_empty_with_the_counts(self) -> None:
        points = [pointAt(0.1, 9.0, 0, qps=5.0), pointAt(0.2, 4.0, 1, qps=6.0)]
        result = select(points, objectiveOf(constraints=True))
        assert result.parameters is None
        assert result.values is None
        assert result.trial_id is None
        assert result.tied_trial_ids == ()
        assert (result.n_completed, result.n_feasible) == (2, 0)


class TestNothingToRank:
    """No point at all is an empty answer, not an error."""

    def test_an_empty_list_gives_an_empty_answer(self) -> None:
        result = select([])
        assert result.parameters is None
        assert result.trial_id is None
        assert (result.n_completed, result.n_feasible) == (0, 0)
        assert result.analysis == "fake_v1"
        assert result.history_version == 4

    def test_an_empty_answer_keeps_the_source(self) -> None:
        assert select([], source="posterior_mean").source == "posterior_mean"


class TestRankedPoint:
    """A ranked point is a frozen record built with keywords."""

    def test_it_defaults_to_no_trial_and_no_deviation(self) -> None:
        point = RankedPoint(parameters={"x0": 0.1}, values={"yield": 1.0})
        assert point.trial_ids == ()
        assert point.std is None

    def test_a_field_cannot_be_assigned(self) -> None:
        point = pointAt(0.1, 1.0, 0)
        with pytest.raises(dataclasses.FrozenInstanceError):
            point.trial_ids = (1,)  # type: ignore[misc]

    def test_it_is_built_with_keywords(self) -> None:
        with pytest.raises(TypeError):
            RankedPoint({"x0": 0.1}, {"yield": 1.0})  # type: ignore[misc]
