"""The result of the Pareto-front analysis (roadmap task P7-03, spec 5.10, FR2)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from pydantic import ValidationError

from planexs.analyses.AnalysisResult import AnalysisResult
from planexs.analyses.FrontObjective import FrontObjective
from planexs.analyses.ParetoFrontResult import ParetoFrontResult
from planexs.analyses.ParetoPoint import ParetoPoint

MAX_YIELD = FrontObjective(outcome="yield", direction="maximize")
MIN_COST = FrontObjective(outcome="cost", direction="minimize")
MAX_COST = FrontObjective(outcome="cost", direction="maximize")


def pt(trial_ids: tuple[int, ...], yield_: float, cost: float, **extra: Any) -> ParetoPoint:
    """A point at the given values, at a place that depends on its first trial."""
    return ParetoPoint(
        trial_ids=trial_ids,
        parameters={"x0": 0.1 * (trial_ids[0] + 1), "x1": 0.5},
        values={"yield": yield_, "cost": cost},
        **extra,
    )


def makeResult(**overrides: Any) -> ParetoFrontResult:
    """A valid front: the yield is maximized and the cost minimized, and (1, 1) and (3, 2) are
    a trade-off (a better yield costs more).
    """
    fields: dict[str, Any] = {
        "analysis": "pareto_front_v1",
        "history_version": 3,
        "source": "observed",
        "objectives": (MAX_YIELD, MIN_COST),
        "n_completed": 4,
        "n_feasible": 3,
        "points": (pt((0,), 1.0, 1.0), pt((2,), 3.0, 2.0)),
    }
    fields.update(overrides)
    return ParetoFrontResult(**fields)


class TestAValidFront:
    """What a result says."""

    def test_it_is_an_analysis_result_that_names_its_analysis_and_history(self) -> None:
        result = makeResult()
        assert isinstance(result, AnalysisResult)
        assert result.analysis == "pareto_front_v1"
        assert result.history_version == 3

    def test_it_holds_the_objectives_the_counts_and_the_points(self) -> None:
        result = makeResult()
        assert result.source == "observed"
        assert result.objectives == (MAX_YIELD, MIN_COST)
        assert (result.n_completed, result.n_feasible) == (4, 3)
        assert [p.trial_ids for p in result.points] == [(0,), (2,)]

    def test_the_trials_on_the_front_are_listed_in_ascending_order(self) -> None:
        points = (pt((1, 5), 1.0, 1.0), pt((3,), 3.0, 2.0), pt((6,), 2.0, 1.5))
        result = makeResult(n_completed=7, n_feasible=7, points=points)
        assert result.trial_ids == (1, 3, 5, 6)

    def test_a_single_objective_is_a_front_too(self) -> None:
        result = makeResult(
            objectives=(MAX_YIELD,),
            points=(pt((0,), 3.0, 9.0), pt((1,), 3.0, 1.0)),
            n_completed=2,
            n_feasible=2,
        )
        assert len(result.points) == 2

    def test_a_front_of_posterior_means_carries_the_standard_deviation(self) -> None:
        std = {"yield": 0.1, "cost": 0.2}
        result = makeResult(
            source="posterior_mean",
            points=(pt((0,), 1.0, 1.0, std=std), pt((2,), 3.0, 2.0, std=std)),
        )
        assert result.points[0].std is not None


class TestAnEmptyFront:
    """An empty front is an answer, and the counts say why."""

    def test_no_completed_trial(self) -> None:
        result = makeResult(n_completed=0, n_feasible=0, points=())
        assert result.points == ()
        assert result.trial_ids == ()

    def test_no_feasible_trial(self) -> None:
        result = makeResult(n_completed=5, n_feasible=0, points=())
        assert result.n_completed == 5

    def test_the_points_default_to_an_empty_tuple(self) -> None:
        result = ParetoFrontResult(
            analysis="pareto_front_v1",
            history_version=0,
            source="observed",
            objectives=(MAX_YIELD, MIN_COST),
            n_completed=0,
            n_feasible=0,
        )
        assert result.points == ()

    def test_points_without_a_feasible_trial_are_refused(self) -> None:
        with pytest.raises(ValidationError, match="empty exactly when no trial is feasible"):
            makeResult(n_feasible=0)

    def test_feasible_trials_without_points_are_refused(self) -> None:
        with pytest.raises(ValidationError, match="empty exactly when no trial is feasible"):
            makeResult(points=())


class TestTheCounts:
    """The counts are consistent with each other and with the points."""

    def test_the_feasible_trials_are_some_of_the_completed_ones(self) -> None:
        with pytest.raises(ValidationError, match="n_feasible"):
            makeResult(n_completed=2, n_feasible=3)

    def test_the_counts_are_not_negative(self) -> None:
        with pytest.raises(ValidationError, match="n_completed"):
            makeResult(n_completed=-1)

    def test_the_counts_are_integers(self) -> None:
        with pytest.raises(ValidationError, match="n_completed"):
            makeResult(n_completed=4.0)

    def test_the_front_is_made_of_feasible_trials(self) -> None:
        points = (pt((0,), 1.0, 1.0), pt((2,), 3.0, 2.0))
        with pytest.raises(ValidationError, match="more than n_feasible"):
            makeResult(n_completed=4, n_feasible=1, points=points)

    def test_a_trial_is_on_the_front_once(self) -> None:
        points = (pt((0,), 1.0, 1.0), pt((0, 2), 3.0, 2.0))
        with pytest.raises(ValidationError, match="once"):
            makeResult(points=points)


class TestTheObjectives:
    """What the front is a front of."""

    def test_there_is_at_least_one_objective(self) -> None:
        with pytest.raises(ValidationError, match="objectives"):
            makeResult(objectives=())

    def test_an_outcome_is_not_an_objective_twice(self) -> None:
        with pytest.raises(ValidationError, match="repeated outcome"):
            makeResult(objectives=(MAX_YIELD, MAX_YIELD))

    def test_a_point_holds_the_value_of_every_objective(self) -> None:
        lacking = ParetoPoint(trial_ids=(0,), parameters={"x0": 0.1}, values={"yield": 1.0})
        with pytest.raises(ValidationError, match=r"\['cost'\]"):
            makeResult(points=(lacking,), n_feasible=1)

    def test_a_point_may_hold_values_of_other_outcomes(self) -> None:
        extra = ParetoPoint(
            trial_ids=(0,),
            parameters={"x0": 0.1},
            values={"yield": 1.0, "cost": 1.0, "qps": 7.0},
        )
        assert makeResult(points=(extra,), n_feasible=1).points == (extra,)


class TestTheSource:
    """What the values describe decides whether a standard deviation belongs."""

    def test_a_measured_value_has_no_standard_deviation(self) -> None:
        std = {"yield": 0.1, "cost": 0.2}
        with pytest.raises(ValidationError, match="'observed'"):
            makeResult(points=(pt((0,), 1.0, 1.0, std=std),), n_feasible=1)

    def test_a_predicted_value_has_one(self) -> None:
        with pytest.raises(ValidationError, match="'posterior_mean'"):
            makeResult(source="posterior_mean")

    def test_the_source_is_one_of_two(self) -> None:
        with pytest.raises(ValidationError, match="source"):
            makeResult(source="guessed")


class TestTheOrder:
    """The points are in the order of their first trial."""

    def test_points_in_the_wrong_order_are_refused(self) -> None:
        points = (pt((2,), 3.0, 2.0), pt((0,), 1.0, 1.0))
        with pytest.raises(ValidationError, match="order of their first trial"):
            makeResult(points=points)

    def test_the_order_is_by_first_trial_and_not_by_value(self) -> None:
        points = (pt((0,), 3.0, 2.0), pt((1,), 1.0, 1.0))
        assert [p.trial_ids for p in makeResult(points=points).points] == [(0,), (1,)]


class TestThePointsAreAFront:
    """No point of the result is beaten by another, whichever way each outcome goes."""

    def test_a_dominated_point_is_refused(self) -> None:
        points = (pt((0,), 1.0, 2.0), pt((1,), 3.0, 1.0))
        # (1, 2): the yield is lower and the cost higher than (3, 1).
        with pytest.raises(ValidationError, match=r"points \[0\] are dominated"):
            makeResult(points=points, n_feasible=2)

    def test_the_direction_decides_what_is_dominated(self) -> None:
        points = (pt((0,), 1.0, 1.0), pt((2,), 3.0, 2.0))
        assert makeResult(points=points)  # a trade-off when the cost is minimized
        with pytest.raises(ValidationError, match="dominated"):
            # The same numbers when both are maximized: (3, 2) beats (1, 1).
            makeResult(objectives=(MAX_YIELD, MAX_COST), points=points)

    def test_points_with_equal_values_are_both_on_the_front(self) -> None:
        points = (pt((0,), 2.0, 2.0), pt((1,), 2.0, 2.0), pt((2,), 3.0, 3.0))
        result = makeResult(points=points, n_completed=3, n_feasible=3)
        assert result.trial_ids == (0, 1, 2)

    def test_a_point_that_is_better_in_the_last_digit_dominates(self) -> None:
        points = (pt((0,), 1.0, 1.0), pt((1,), 1.0000000000000002, 1.0))
        with pytest.raises(ValidationError, match="dominated"):
            makeResult(points=points, n_feasible=2)

    def test_a_result_that_was_edited_into_a_non_front_does_not_load(self) -> None:
        data = makeResult().toDict()
        data["points"].append(
            {
                "trial_ids": [3],
                "parameters": {"x0": 0.4, "x1": 0.5},
                "values": {"yield": 0.5, "cost": 5.0},
                "std": None,
            }
        )
        data["n_feasible"] = 4
        with pytest.raises(ValidationError, match="dominated"):
            ParetoFrontResult.fromDict(data)


class TestSerialization:
    """A result is data, written as plain JSON and read back equal."""

    def test_it_round_trips_through_json(self) -> None:
        result = makeResult()
        data = json.loads(json.dumps(result.toDict()))
        assert ParetoFrontResult.fromDict(data) == result

    def test_a_front_of_posterior_means_round_trips(self) -> None:
        std = {"yield": 0.1, "cost": 0.2}
        result = makeResult(
            source="posterior_mean",
            points=(pt((0, 1), 1.0, 1.0, std=std), pt((2,), 3.0, 2.0, std=std)),
        )
        again = ParetoFrontResult.fromDict(json.loads(json.dumps(result.toDict())))
        assert again == result
        assert again.points[0].trial_ids == (0, 1)

    def test_an_empty_front_round_trips(self) -> None:
        result = makeResult(n_completed=0, n_feasible=0, points=())
        assert ParetoFrontResult.fromDict(result.toDict()) == result

    def test_the_dictionary_holds_only_plain_data(self) -> None:
        data = makeResult().toDict()
        assert data["source"] == "observed"
        assert data["objectives"] == [
            {"outcome": "yield", "direction": "maximize"},
            {"outcome": "cost", "direction": "minimize"},
        ]
        assert type(data["points"]) is list
        assert type(data["points"][0]["values"]) is dict

    def test_an_unknown_field_is_refused_on_reading(self) -> None:
        data = makeResult().toDict()
        data["hypervolume"] = 3.0
        with pytest.raises(ValidationError):
            ParetoFrontResult.fromDict(data)

    def test_a_number_that_is_not_finite_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            makeResult(points=(pt((0,), math.inf, 1.0), pt((2,), 3.0, 2.0)))


class TestImmutabilityAndHash:
    """A result is a value."""

    def test_a_field_cannot_be_assigned(self) -> None:
        with pytest.raises(ValidationError):
            makeResult().n_completed = 9  # type: ignore[misc]

    def test_the_points_are_a_tuple(self) -> None:
        assert isinstance(makeResult().points, tuple)

    def test_a_list_of_points_is_read_as_a_tuple(self) -> None:
        result = makeResult(points=[pt((0,), 1.0, 1.0), pt((2,), 3.0, 2.0)])
        assert isinstance(result.points, tuple)

    def test_equal_results_are_equal_and_hash_alike(self) -> None:
        assert makeResult() == makeResult()
        assert hash(makeResult()) == hash(makeResult())

    def test_a_different_result_differs_in_value_and_hash(self) -> None:
        other = makeResult(points=(pt((0,), 1.0, 1.0), pt((2,), 3.0, 2.5)))
        assert other != makeResult()
        assert hash(other) != hash(makeResult())
