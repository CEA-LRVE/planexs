"""The prediction grid on the registered surrogates (roadmap task P7-06, specification FR7,
FR8, FR24).

The grid is run on the real thing and not on a fake model: the exact GP, fitted to functions
whose values are known in closed form, and the variational classifier, fitted to labels from a
half-plane. The truth is known, so the grid is judged against it and never against the code
under test. A fake native model cannot show that the slice is the slice of what was fitted.

The tolerances were measured, not guessed, and each is about twice the worst value measured, as
the comment on it says. What was measured also decided what is not asserted: the default GP
infers its observation noise, so its standard deviation at a training point is not smaller than
between two (0.018 against 0.013 on the line below), and the classifier's latent mean wiggles
(it is not monotone), so neither is claimed.
"""

from __future__ import annotations

import pytest
import torch
from level_set_fakes import buildRealSurrogate, makeLine, makePlane
from prediction_grid_fakes import axis, runGrid
from test_level_set_estimate_real_surrogates import halfPlaneData

from planexs.surrogates.Surrogate import Surrogate

#: How far the mean of the exact GP may be from `x ** 2` on the line, which it was fitted to
#: at seven evenly spaced points. Measured: 0.0131 at worst over 41 points; 0.03 is about 2.3
#: times.
LINE_ERROR = 0.03

#: The same for the slice `x0 + 1` of the plane function `x0 + 2 x1`, fitted at a 4 by 4
#: design. Measured: 0.0093 at worst over 21 points; 0.02 is about 2.1 times.
SLICE_ERROR = 0.02

#: The same over the whole 11 by 11 map of the plane function. Measured: 0.0254 at worst;
#: 0.06 is about 2.4 times.
MAP_ERROR = 0.06

#: How far the gap between the slices at `x1 = 0.8` and `x1 = 0.2` may be from the true gap of
#: 1.2. It is not `2 * SLICE_ERROR`: that was measured at `x1 = 0.5`, and the fit is worse
#: nearer the edge. Measured: 0.0447 at worst over 5 points; 0.1 is about 2.2 times.
GAP_ERROR = 0.1

#: How far the crossing of the classifier's latent mean along `x0` (with `x1 = 0.5`) may be
#: from the true boundary at 0.5. Measured: 0.0757 at worst over three datasets; 0.15 is about
#: 2 times.
CROSSING_ERROR = 0.15

#: The classifier's probability at `x0 = 0` must be below this and at `x0 = 1` above one minus
#: it. Measured: 0.100 at worst and 0.913 at worst (so 0.087 from 1); 0.25 leaves room.
CONFIDENT = 0.25


def fitLine(n_points: int = 7) -> Surrogate:
    """The exact GP, fitted to `x ** 2` at evenly spaced points of `[0, 1]`."""
    X = torch.linspace(0.0, 1.0, n_points, dtype=torch.float64).unsqueeze(-1)
    return buildRealSurrogate(makeLine(), X, X**2, "single_task_gp_v1")


def fitPlane() -> Surrogate:
    """The exact GP, fitted to `x0 + 2 x1` at a 4 by 4 design."""
    points = torch.tensor(
        [[a / 3, b / 3] for a in range(4) for b in range(4)], dtype=torch.float64
    )
    return buildRealSurrogate(
        makePlane(), points, points[:, :1] + 2 * points[:, 1:], "single_task_gp_v1"
    )


def fitClassifier(data_seed: int) -> Surrogate:
    """The classifier, fitted to the labels of the half-plane `x0 + x1 > 1`."""
    X, labels = halfPlaneData(data_seed)
    return buildRealSurrogate(
        makePlane(outcome="phase", kind="binary"), X, labels, "variational_gp_classifier_v1"
    )


class TestExactGp:
    def test_a_slice_along_a_line_recovers_the_function_it_was_fitted_to(self) -> None:
        result = runGrid(makeLine(), fitLine(), axes=[axis("x", n_points=41)])

        errors = [
            abs(mean - x**2)
            for mean, x in zip(result.forOutcome("y").mean, result.axes[0].values, strict=True)
            if mean is not None
        ]
        assert result.shape == (41,)
        assert max(errors) < LINE_ERROR

    def test_a_slice_through_a_plane_recovers_the_function_along_the_held_value(self) -> None:
        result = runGrid(
            makePlane(), fitPlane(), axes=[axis("x0", n_points=21)], fixed={"x1": 0.5}
        )

        errors = [
            abs(mean - (x0 + 1.0))
            for mean, x0 in zip(
                result.forOutcome("y").mean, result.axes[0].values, strict=True
            )
            if mean is not None
        ]
        assert max(errors) < SLICE_ERROR

    def test_a_map_recovers_the_function_everywhere_and_in_the_order_of_its_shape(
        self,
    ) -> None:
        result = runGrid(
            makePlane(),
            fitPlane(),
            axes=[axis("x0", n_points=11), axis("x1", n_points=11)],
        )

        mean = result.forOutcome("y").mean
        xs, ys = result.axes[0].values, result.axes[1].values
        expected = [
            x + 2 * y for x in xs for y in ys
        ]  # x0 major: the last axis varies fastest
        assert result.shape == (11, 11)
        assert (
            max(abs(m - e) for m, e in zip(mean, expected, strict=True) if m is not None)
            < MAP_ERROR
        )

    def test_two_slices_at_two_held_values_differ_by_what_the_function_says(self) -> None:
        low = runGrid(
            makePlane(), fitPlane(), axes=[axis("x0", n_points=5)], fixed={"x1": 0.2}
        )
        high = runGrid(
            makePlane(), fitPlane(), axes=[axis("x0", n_points=5)], fixed={"x1": 0.8}
        )

        gaps = [
            above - below
            for above, below in zip(
                high.forOutcome("y").mean, low.forOutcome("y").mean, strict=True
            )
            if above is not None and below is not None
        ]
        # 2 * (0.8 - 0.2) = 1.2 at every x0, to within the errors of the two slices.
        assert gaps == pytest.approx([1.2] * 5, abs=GAP_ERROR)

    def test_every_standard_deviation_is_positive_and_the_space_is_stated(self) -> None:
        result = runGrid(makeLine(), fitLine(), axes=[axis("x", n_points=9)])

        assert all(s is not None and s > 0.0 for s in result.forOutcome("y").std)
        assert (result.space, result.includes_observation_noise) == ("latent", False)

    def test_noise_widens_the_standard_deviation_and_changes_the_space(self) -> None:
        surrogate = fitLine()

        latent = runGrid(makeLine(), surrogate, axes=[axis("x", n_points=9)])
        noisy = runGrid(
            makeLine(),
            surrogate,
            axes=[axis("x", n_points=9)],
            prediction={"include_observation_noise": True},
        )

        assert noisy.space == "response" and noisy.includes_observation_noise is True
        assert all(
            n is not None and lt is not None and n > lt
            for n, lt in zip(
                noisy.forOutcome("y").std, latent.forOutcome("y").std, strict=True
            )
        )
        assert noisy.forOutcome("y").mean == pytest.approx(latent.forOutcome("y").mean)

    def test_the_fit_it_describes_is_the_fit_it_was_given(self) -> None:
        result = runGrid(makeLine(), fitLine(7), axes=[axis("x", n_points=3)])

        assert (result.n_observations, result.is_low_data) == (7, False)

    def test_a_fit_on_very_few_observations_says_so(self) -> None:
        result = runGrid(makeLine(), fitLine(3), axes=[axis("x", n_points=3)])

        assert (result.n_observations, result.is_low_data) == (3, True)


@pytest.mark.parametrize("data_seed", [11, 12, 13])
class TestClassifierOnAHalfPlane:
    def slice(self, data_seed: int, **fields: object):  # type: ignore[no-untyped-def]
        return runGrid(
            makePlane(outcome="phase", kind="binary"),
            fitClassifier(data_seed),
            axes=[axis("x0", n_points=41)],
            fixed={"x1": 0.5},
            **fields,
        )

    def test_by_default_the_numbers_are_the_latent_function(self, data_seed: int) -> None:
        result = self.slice(data_seed)

        assert (result.space, result.includes_observation_noise) == ("latent", False)

    def test_the_latent_mean_crosses_zero_near_the_true_boundary(self, data_seed: int) -> None:
        result = self.slice(data_seed)

        xs = result.axes[0].values
        mean = result.forOutcome("phase").mean
        crossings = [
            float(x0) + (0.0 - m0) * (float(x1) - float(x0)) / (m1 - m0)
            for (x0, m0), (x1, m1) in zip(
                zip(xs, mean, strict=True), list(zip(xs, mean, strict=True))[1:], strict=False
            )
            if m0 is not None and m1 is not None and m0 < 0.0 <= m1
        ]
        assert crossings, "the latent mean never rises through zero"
        assert abs(crossings[0] - 0.5) < CROSSING_ERROR

    def test_read_through_the_link_it_is_a_probability_that_is_low_then_high(
        self, data_seed: int
    ) -> None:
        result = self.slice(data_seed, prediction={"through_link": True})

        probabilities = result.forOutcome("phase").mean
        assert result.space == "response"
        assert all(p is not None and 0.0 <= p <= 1.0 for p in probabilities)
        assert probabilities[0] < CONFIDENT  # type: ignore[operator]
        assert probabilities[-1] > 1.0 - CONFIDENT  # type: ignore[operator]

    def test_the_probability_is_one_half_where_the_latent_mean_is_zero(
        self, data_seed: int
    ) -> None:
        latent = self.slice(data_seed)
        response = self.slice(data_seed, prediction={"through_link": True})

        for z, p in zip(
            latent.forOutcome("phase").mean, response.forOutcome("phase").mean, strict=True
        ):
            assert z is not None and p is not None
            assert (p > 0.5) == (z > 0.0)  # the probit link is increasing and sends 0 to 1/2

    def test_the_number_of_observations_is_the_size_of_the_training_set(
        self, data_seed: int
    ) -> None:
        assert self.slice(data_seed).n_observations == 60
