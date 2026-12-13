"""Predicting at the points of the trials (roadmap task P7-03, spec 5.10)."""

from __future__ import annotations

import pytest
from best_point_fakes import FunctionModel, makeProblem, makeSurrogate, plane, point

from planexs.analyses.predictRankedPoints import predictRankedPoints


def twoOutcomeSurrogate() -> tuple[FunctionModel, object]:
    """A surrogate whose `a` is `x0 + 10 * x1` and whose `b` is `3 * x0`, with standard
    deviations 0.25 and 0.5.
    """
    model = FunctionModel([plane(1.0, 10.0), plane(3.0)], stds=[0.25, 0.5])
    problem = makeProblem(("a", "b"))
    return model, makeSurrogate(model, problem=problem, outcome_names=("a", "b"))


class TestPredictRankedPoints:
    """Each point gets the posterior mean and deviation of every outcome, and its trials."""

    def test_the_values_and_deviations_are_the_surrogates(self) -> None:
        _, surrogate = twoOutcomeSurrogate()
        points = predictRankedPoints(
            surrogate,  # type: ignore[arg-type]
            [point(0.5, 0.25), point(1.0, 0.0)],
            [(0,), (1,)],
        )
        assert points[0].values == pytest.approx({"a": 0.5 + 2.5, "b": 1.5})
        assert points[1].values == pytest.approx({"a": 1.0, "b": 3.0})
        assert points[0].std == pytest.approx({"a": 0.25, "b": 0.5})

    def test_each_point_keeps_its_parameterization_and_its_trials(self) -> None:
        _, surrogate = twoOutcomeSurrogate()
        points = predictRankedPoints(
            surrogate,  # type: ignore[arg-type]
            [point(0.5, 0.25), point(1.0, 0.0)],
            [(4, 6), (5,)],
        )
        assert [dict(p.parameters) for p in points] == [point(0.5, 0.25), point(1.0, 0.0)]
        assert [p.trial_ids for p in points] == [(4, 6), (5,)]

    def test_points_after_the_listed_trials_stand_for_no_trial(self) -> None:
        _, surrogate = twoOutcomeSurrogate()
        points = predictRankedPoints(
            surrogate,  # type: ignore[arg-type]
            [point(0.1, 0.1), point(0.2, 0.2), point(0.3, 0.3)],
            [(7,)],
        )
        assert [p.trial_ids for p in points] == [(7,), (), ()]

    def test_the_surrogate_is_asked_once_for_all_the_points(self) -> None:
        model, surrogate = twoOutcomeSurrogate()
        predictRankedPoints(
            surrogate,  # type: ignore[arg-type]
            [point(0.1, 0.1), point(0.2, 0.2), point(0.3, 0.3)],
            [(0,), (1,), (2,)],
        )
        assert len(model.calls) == 1
        assert model.calls[0][0] == 3

    def test_the_values_are_plain_floats(self) -> None:
        _, surrogate = twoOutcomeSurrogate()
        (only,) = predictRankedPoints(surrogate, [point(0.5, 0.5)], [(0,)])  # type: ignore[arg-type]
        assert all(type(v) is float for v in only.values.values())
        assert only.std is not None
        assert all(type(v) is float for v in only.std.values())
