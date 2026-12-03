"""The level-set estimate on the registered surrogates (roadmap task P7-04, spec FR20, FR24).

These are the first two done-when boxes of the card, run on the real thing and not on a
fake model: the exact GP, fitted to a one-dimensional function with a known crossing, and the
variational classifier, fitted to labels from a half-plane. The truth is known in closed form,
so the estimate is judged against it and never against the code under test.

The tolerances were measured, not guessed: the GP over eight sampling seeds and two functions
(a rising and a falling one), the classifier over three datasets and four sampling seeds. Each
is about twice the worst value measured, as the comment on it says.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from level_set_fakes import (
    buildEstimate,
    buildRealSurrogate,
    makeLevelGoal,
    makeLevelState,
    makeLine,
    makePlane,
    providerOf,
)

from planexs.analyses.LevelSetEstimateResult import LevelSetEstimateResult
from planexs.surrogates.Surrogate import Surrogate

#: How far the nearest candidate to the level may be from the true crossing of the GP.
#: Measured: 0.0117 at worst; 0.03 is about 2.5 times that (the candidates are 1/1024 apart).
CLOSEST_ERROR = 0.03

#: How far any of the 32 boundary points may be from the true crossing. Measured: 0.0271 at
#: worst; 0.06 is about 2.2 times that.
BOUNDARY_ERROR = 0.06

#: How far a boundary point of the classifier may be from the true line, as a distance in the
#: unit square. Measured: 0.0995 at worst over three datasets; 0.15 is about 1.5 times that.
LINE_DISTANCE = 0.15

#: A classifier's uncertain candidates must be nearer the line than its confident ones, by at
#: least this factor in the mean. Measured at worst 0.42 (0.129 against 0.305): 0.6 leaves
#: room.
UNCERTAIN_RATIO = 0.6

#: The two one-dimensional functions: name, the function, the level, the crossing, whether the
#: function rises through it.
LINES = [
    ("rising", lambda x: x**2, 0.25, 0.5, True),
    ("falling", lambda x: 1.0 - x, 0.3, 0.7, False),
]


def fitLine(function: Callable[[torch.Tensor], torch.Tensor], n_points: int = 7) -> Surrogate:
    """The exact GP, fitted without noise to `function` at evenly spaced points of `[0, 1]`."""
    X = torch.linspace(0.0, 1.0, n_points, dtype=torch.float64).unsqueeze(-1)
    return buildRealSurrogate(makeLine(), X, function(X), "single_task_gp_v1")


def estimateLine(surrogate: Surrogate, level: float, seed: int) -> LevelSetEstimateResult:
    """The estimate on the line, over a sample drawn with the given state seed."""
    problem = makeLine()
    goal = makeLevelGoal("y", level)
    return buildEstimate(problem, goal).compute(
        makeLevelState(problem, goal, seed=seed), providerOf(surrogate)
    )


@pytest.mark.parametrize(("name", "function", "level", "crossing", "rising"), LINES)
class TestExactGpOnALineWithAKnownCrossing:
    """First done-when box: the boundary estimate is within a stated tolerance of the known
    crossing, and the labels are consistent with the band.
    """

    def test_the_nearest_candidate_is_within_the_tolerance_of_the_crossing(
        self, name: str, function: Callable, level: float, crossing: float, rising: bool
    ) -> None:
        surrogate = fitLine(function)

        for seed in range(4):
            result = estimateLine(surrogate, level, seed)

            nearest = result.boundary[0].parameters["x"]
            assert abs(nearest - crossing) < CLOSEST_ERROR, (name, seed)

    def test_every_boundary_point_is_within_the_tolerance_of_the_crossing(
        self, name: str, function: Callable, level: float, crossing: float, rising: bool
    ) -> None:
        surrogate = fitLine(function)

        for seed in range(4):
            result = estimateLine(surrogate, level, seed)

            assert len(result.boundary) == 32
            for point in result.boundary:
                assert abs(point.parameters["x"] - crossing) < BOUNDARY_ERROR, (name, seed)

    def test_the_labels_are_consistent_with_the_band(
        self, name: str, function: Callable, level: float, crossing: float, rising: bool
    ) -> None:
        # Checked with plain comparisons on the stored band, not with the code under test.
        result = estimateLine(fitLine(function), level, seed=0)

        for point in result.candidates:
            if point.label == "above":
                assert point.lower > result.latent_level
            elif point.label == "below":
                assert point.upper < result.latent_level
            else:
                assert point.lower <= result.latent_level <= point.upper

    def test_no_candidate_that_is_called_above_or_below_is_on_the_wrong_side_of_the_crossing(
        self, name: str, function: Callable, level: float, crossing: float, rising: bool
    ) -> None:
        for seed in range(4):
            result = estimateLine(fitLine(function), level, seed)

            for point in result.candidates:
                if point.label == "uncertain":
                    continue
                on_the_high_side = point.parameters["x"] > crossing
                assert (point.label == "above") == (on_the_high_side == rising), (name, seed)

    def test_the_uncertain_candidates_are_the_ones_near_the_crossing(
        self, name: str, function: Callable, level: float, crossing: float, rising: bool
    ) -> None:
        result = estimateLine(fitLine(function), level, seed=0)

        uncertain = [p for p in result.candidates if p.label == "uncertain"]
        # Measured: 4.4% to 5.1% of the candidates, all within 0.033 of the crossing.
        assert 0 < len(uncertain) < 0.1 * result.n_candidates
        assert all(abs(p.parameters["x"] - crossing) < 0.08 for p in uncertain)

    def test_the_numbers_are_in_the_space_of_the_function_with_no_link(
        self, name: str, function: Callable, level: float, crossing: float, rising: bool
    ) -> None:
        result = estimateLine(fitLine(function), level, seed=0)

        assert result.space == "latent"
        assert result.level == result.latent_level == level
        assert result.outcome == "y"
        assert result.candidate_source == "sample"

    def test_more_data_leaves_fewer_candidates_uncertain(
        self, name: str, function: Callable, level: float, crossing: float, rising: bool
    ) -> None:
        # The fraction of uncertain candidates is what says the level set is resolved, and a
        # stopping criterion reads it: it must fall as the model learns.
        few = estimateLine(fitLine(function, n_points=4), level, seed=0)
        many = estimateLine(fitLine(function, n_points=12), level, seed=0)

        assert many.fraction_uncertain < few.fraction_uncertain


class TestTheCrossingIsFoundOnAGrid:
    """A caller-supplied grid on the same real surrogate: the boundary is read off it."""

    def test_the_grid_point_nearest_to_the_crossing_is_the_boundary_estimate(self) -> None:
        surrogate = fitLine(lambda x: x**2)
        grid = [{"x": i / 20} for i in range(21)]  # 0.00, 0.05, ..., 1.00; the crossing is 0.5
        problem = makeLine()
        goal = makeLevelGoal("y", 0.25)

        result = buildEstimate(problem, goal, grid=grid, n_boundary_points=1).compute(
            makeLevelState(problem, goal), providerOf(surrogate)
        )

        assert result.candidate_source == "grid"
        assert abs(result.boundary[0].parameters["x"] - 0.5) <= 0.05


def halfPlaneData(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Sixty random points of the unit square, labelled 1 above the line `x0 + x1 = 1`."""
    generator = torch.Generator().manual_seed(seed)
    X = torch.rand(60, 2, generator=generator, dtype=torch.float64)
    return X, (X.sum(dim=-1, keepdim=True) > 1.0).to(torch.float64)


def signedDistance(parameters: dict) -> float:
    """The signed distance of a point to the true line, positive on the side labelled 1."""
    return (parameters["x0"] + parameters["x1"] - 1.0) / math.sqrt(2.0)


def estimatePlane(
    surrogate: Surrogate, level: float | None, seed: int
) -> LevelSetEstimateResult:
    """The estimate on the unit square for the binary outcome `phase`."""
    problem = makePlane(outcome="phase", kind="binary")
    goal = makeLevelGoal("phase", level)
    return buildEstimate(problem, goal).compute(
        makeLevelState(problem, goal, seed=seed), providerOf(surrogate)
    )


def fitPlane(data_seed: int) -> Surrogate:
    """The classifier, fitted to the half-plane labels."""
    X, labels = halfPlaneData(data_seed)
    problem = makePlane(outcome="phase", kind="binary")
    return buildRealSurrogate(problem, X, labels, "variational_gp_classifier_v1")


@pytest.mark.parametrize("data_seed", [11, 12, 13])
class TestClassifierOnAHalfPlane:
    """Second done-when box: it works with the classifier surrogate on a half-plane problem.
    The boundary between the two labels is the line `x0 + x1 = 1`.
    """

    def test_it_reports_the_latent_space_and_converts_the_level_of_the_goal(
        self, data_seed: int
    ) -> None:
        result = estimatePlane(fitPlane(data_seed), None, seed=0)

        assert result.space == "latent"
        assert result.level == 0.5  # the default probability of a binary outcome
        assert result.latent_level == pytest.approx(0.0, abs=1e-9)  # the probit of 0.5
        assert result.outcome == "phase"

    def test_the_boundary_lies_close_to_the_true_line(self, data_seed: int) -> None:
        surrogate = fitPlane(data_seed)

        for seed in range(4):
            result = estimatePlane(surrogate, None, seed)

            for point in result.boundary:
                assert abs(signedDistance(point.parameters)) < LINE_DISTANCE, (data_seed, seed)

    def test_no_candidate_that_is_called_above_or_below_is_on_the_wrong_side_of_the_line(
        self, data_seed: int
    ) -> None:
        surrogate = fitPlane(data_seed)

        for seed in range(4):
            result = estimatePlane(surrogate, None, seed)

            for point in result.candidates:
                if point.label != "uncertain":
                    assert (point.label == "above") == (signedDistance(point.parameters) > 0)

    def test_the_uncertain_candidates_are_nearer_the_line_than_the_confident_ones(
        self, data_seed: int
    ) -> None:
        result = estimatePlane(fitPlane(data_seed), None, seed=0)

        near = [
            abs(signedDistance(p.parameters))
            for p in result.candidates
            if p.label == "uncertain"
        ]
        far = [
            abs(signedDistance(p.parameters))
            for p in result.candidates
            if p.label != "uncertain"
        ]
        assert near and far
        assert sum(near) / len(near) < UNCERTAIN_RATIO * sum(far) / len(far)

    def test_both_labels_and_the_uncertain_ones_are_found(self, data_seed: int) -> None:
        result = estimatePlane(fitPlane(data_seed), None, seed=0)

        assert result.n_above > 0 and result.n_below > 0 and result.n_uncertain > 0

    def test_a_higher_probability_puts_the_boundary_further_into_the_positive_half(
        self, data_seed: int
    ) -> None:
        # The probability of the label rises with x0 + x1, so its 0.8 contour lies on the side
        # of the line that is labelled 1, beyond the 0.5 contour: this is the conversion of the
        # level through the link, working with a real classifier.
        surrogate = fitPlane(data_seed)

        middle = estimatePlane(surrogate, 0.5, seed=0)
        high = estimatePlane(surrogate, 0.8, seed=0)

        def shift(result: LevelSetEstimateResult) -> float:
            return sum(signedDistance(p.parameters) for p in result.boundary) / len(
                result.boundary
            )

        assert high.latent_level > 0.0
        # Measured: the 0.8 contour lies 0.098 to 0.120 further in, over three datasets.
        assert shift(high) > shift(middle) + 0.05

    def test_the_result_survives_a_json_round_trip(self, data_seed: int) -> None:
        import json

        result = estimatePlane(fitPlane(data_seed), None, seed=0)

        restored = LevelSetEstimateResult.fromDict(json.loads(json.dumps(result.toDict())))

        assert restored == result
