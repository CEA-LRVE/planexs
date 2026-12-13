"""The Pareto front of posterior means on the registered exact GP (roadmap task P7-03).

This is the model-based box of the card, run on the real thing and not on a fake model: the
exact GP, fitted to two outcomes with a known trade-off, and the front of its posterior means
judged against the front of the true functions. The truth is known in closed form, so the
front is judged against it and never against the code under test.

The problem: a yield to maximize, `-((x0 - 0.2)^2 + (x1 - 0.2)^2)`, which peaks at (0.2, 0.2),
and a cost to minimize, `(x0 - 0.8)^2 + (x1 - 0.8)^2`, which is lowest at (0.8, 0.8). Between
the two peaks improving one outcome costs the other, so the trade-off is the segment between
them, and the points off it are beaten.

The twelve points were chosen so that membership of the front is robust: of 400 random designs
the one with the largest margin, 0.043 (the smallest change of any value that would move one
point on or off the front). The fit is noise-free, and its largest error at the twelve points,
measured over four fitting seeds, was 0.0243: 0.05 is about twice that, and the margin is about
1.8 times the error, so the posterior mean cannot move a point across.
"""

from __future__ import annotations

import pytest
import torch
from best_point_fakes import completedTrial, makeProblem
from level_set_fakes import buildRealSurrogate, providerOf
from pareto_fakes import frontGoal, runFront

from planexs.analyses.ParetoFrontResult import ParetoFrontResult
from planexs.domain.Trial import Trial

#: The twelve points of the design, `(x0, x1)`.
DESIGN = [
    (0.49, 0.32),
    (0.09, 0.70),
    (0.41, 0.86),
    (0.53, 0.38),
    (0.74, 0.65),
    (0.14, 0.94),
    (0.96, 0.13),
    (0.17, 0.26),
    (0.56, 0.69),
    (0.83, 0.08),
    (0.05, 0.57),
    (0.02, 0.05),
]

#: The trials of the true front, worked out from the two functions (see `trueFront`).
TRUE_FRONT = (0, 3, 4, 7, 8)

#: How far a posterior mean may be from the true value at a trial's point. Measured: 0.0243 at
#: worst over four fitting seeds; 0.05 is about twice that.
VALUE_ERROR = 0.05


def trueYield(x0: float, x1: float) -> float:
    """The yield: a peak of 0 at (0.2, 0.2)."""
    return -((x0 - 0.2) ** 2 + (x1 - 0.2) ** 2)


def trueCost(x0: float, x1: float) -> float:
    """The cost: a floor of 0 at (0.8, 0.8)."""
    return (x0 - 0.8) ** 2 + (x1 - 0.8) ** 2


def trueFront() -> tuple[int, ...]:
    """The trials that no other beats (more yield and less cost), from the definition."""
    values = [(trueYield(*p), trueCost(*p)) for p in DESIGN]
    return tuple(
        i
        for i, (y, c) in enumerate(values)
        if not any(
            other_y >= y and other_c <= c and (other_y > y or other_c < c)
            for j, (other_y, other_c) in enumerate(values)
            if j != i
        )
    )


def trials() -> list[Trial]:
    """The twelve trials, each measuring the true values (the data is noise-free)."""
    return [
        completedTrial(
            index,
            {"x0": x0, "x1": x1},
            **{"yield": trueYield(x0, x1), "cost": trueCost(x0, x1)},
        )
        for index, (x0, x1) in enumerate(DESIGN)
    ]


def fitSurrogate(seed: int = 0):  # type: ignore[no-untyped-def]
    """The registered exact GP, fitted to the twelve points through the registry."""
    problem = makeProblem(("yield", "cost"))
    inputs = torch.tensor(DESIGN, dtype=torch.float64)
    outcomes = torch.tensor(
        [[trueYield(*p), trueCost(*p)] for p in DESIGN], dtype=torch.float64
    )
    return buildRealSurrogate(problem, inputs, outcomes, "single_task_gp_v1", seed=seed)


def frontOfMeans(seed: int = 0) -> ParetoFrontResult:
    """The front of posterior means, through the analysis."""
    return runFront(
        trials(),
        goal=frontGoal(),
        problem=makeProblem(("yield", "cost")),
        provider=providerOf(fitSurrogate(seed)),
        source="posterior_mean",
    )


class TestTheDesignIsWhatTheTestsSay:
    """The truth the tests judge against, checked on its own."""

    def test_the_true_front_is_the_one_in_the_header(self) -> None:
        assert trueFront() == TRUE_FRONT

    def test_the_front_is_a_proper_subset_of_the_points(self) -> None:
        assert 0 < len(TRUE_FRONT) < len(DESIGN)


class TestTheExactGp:
    """The front of the posterior means is the true front."""

    @pytest.mark.parametrize("seed", range(4))
    def test_the_front_of_the_means_is_the_true_front(self, seed: int) -> None:
        result = frontOfMeans(seed)
        assert result.trial_ids == TRUE_FRONT
        assert result.source == "posterior_mean"

    def test_the_front_of_the_measured_values_is_the_true_front_too(self) -> None:
        result = runFront(trials(), goal=frontGoal(), problem=makeProblem(("yield", "cost")))
        assert result.trial_ids == TRUE_FRONT

    def test_the_posterior_means_are_close_to_the_true_values(self) -> None:
        for point in frontOfMeans().points:
            index = point.trial_ids[0]
            assert point.values["yield"] == pytest.approx(
                trueYield(*DESIGN[index]), abs=VALUE_ERROR
            )
            assert point.values["cost"] == pytest.approx(
                trueCost(*DESIGN[index]), abs=VALUE_ERROR
            )

    def test_every_point_carries_a_positive_standard_deviation(self) -> None:
        for point in frontOfMeans().points:
            assert point.std is not None
            assert set(point.std) == {"yield", "cost"}
            assert all(0.0 < value < 0.2 for value in point.std.values())

    def test_the_points_that_are_beaten_are_the_other_trials(self) -> None:
        result = frontOfMeans()
        beaten = set(range(len(DESIGN))) - set(result.trial_ids)
        assert beaten == {1, 2, 5, 6, 9, 10, 11}

    def test_the_trade_off_runs_between_the_two_peaks(self) -> None:
        # Walking along the front from the best yield down, the cost falls with it: more yield
        # costs more, and no point of the front is better than another in both.
        points = sorted(frontOfMeans().points, key=lambda p: -p.values["yield"])
        costs = [p.values["cost"] for p in points]
        assert costs == sorted(costs, reverse=True)

    def test_a_goal_that_maximizes_both_outcomes_has_the_front_of_that_goal(self) -> None:
        # Far from both peaks both are high: trials 7 (0.17, 0.26), the best yield, and 11
        # (0.02, 0.05), the highest cost, trade off, and the rest are beaten by one of them.
        # The margin of this front is 0.050, twice the largest error of the fit.
        both_up = frontGoal({"yield": "maximize", "cost": "maximize"})
        result = runFront(
            trials(),
            goal=both_up,
            problem=makeProblem(("yield", "cost")),
            provider=providerOf(fitSurrogate()),
            source="posterior_mean",
        )
        assert result.trial_ids == (7, 11)
        assert result.trial_ids != TRUE_FRONT
