"""Unit tests for `sobolIndices` (roadmap task P7-05, specification 5.10, FR6).

What is tested: the estimators on small cases worked out by hand, on functions whose indices
are known in closed form (an additive one, a pure interaction, one with an irrelevant input),
that estimates are not clipped, that a function with no variance gives no indices, and what the
function refuses.
"""

from __future__ import annotations

import numpy as np
import pytest

from planexs.analyses.sobolIndices import sobolIndices


def scheme(function, n_inputs: int, n: int, seed: int):
    """The values of `function` at a Saltelli scheme over independent uniform inputs.

    The matrices are made here with numpy and not with the code under test, so that the
    estimators are tried on their own.
    """
    rng = np.random.default_rng(seed)
    a = rng.random((n, n_inputs))
    b = rng.random((n, n_inputs))
    f_ab = []
    for i in range(n_inputs):
        mixed = a.copy()
        mixed[:, i] = b[:, i]
        f_ab.append(function(mixed))
    return function(a), function(b), np.array(f_ab)


class TestWorkedByHand:
    def test_the_variance_is_that_of_both_samples_taken_together(self) -> None:
        # [0, 1, 1, 0] has mean 0.5 and squared deviations that add to 1, over 4 - 1 = 3.
        variance, _, _ = sobolIndices(
            np.array([0.0, 1.0]), np.array([1.0, 0.0]), np.array([[1.0, 0.0]])
        )

        assert variance == pytest.approx(1 / 3)

    def test_the_first_order_index_is_not_clipped_above_one(self) -> None:
        # f_b * (f_ab - f_a) = [1 * (1 - 0), 0 * (0 - 1)] = [1, 0]: mean 0.5, over V = 1/3.
        _, first, _ = sobolIndices(
            np.array([0.0, 1.0]), np.array([1.0, 0.0]), np.array([[1.0, 0.0]])
        )

        assert first is not None
        assert first[0] == pytest.approx(1.5)

    def test_the_first_order_index_is_not_clipped_below_zero(self) -> None:
        # f_b * (f_ab - f_a) = [0 * (1 - 0), 1 * (0 - 1)] = [0, -1]: mean -0.5, over V = 1/3.
        _, first, _ = sobolIndices(
            np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([[1.0, 0.0]])
        )

        assert first is not None
        assert first[0] == pytest.approx(-1.5)

    def test_the_total_order_index_is_half_the_mean_squared_difference_over_the_variance(
        self,
    ) -> None:
        # (f_a - f_ab) ** 2 = [1, 1], so the mean is 1 and half of it is 0.5, over V = 1/3.
        _, _, total = sobolIndices(
            np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([[1.0, 0.0]])
        )

        assert total is not None
        assert total[0] == pytest.approx(1.5)

    def test_each_input_has_its_own_row_and_its_own_index(self) -> None:
        f_a = np.array([0.0, 2.0, 4.0, 6.0])
        f_b = np.array([1.0, 3.0, 5.0, 7.0])
        same_as_a = f_a.copy()  # swapping this input changes nothing
        far_from_a = f_a + 10.0  # swapping this input changes everything

        _, first, total = sobolIndices(f_a, f_b, np.array([same_as_a, far_from_a]))

        assert first is not None and total is not None
        assert total[0] == 0.0
        assert total[1] > 1.0  # a shift of 10 against a spread of about 2.4
        assert first[0] == 0.0 and first[1] != first[0]


class TestKnownFunctions:
    """Closed forms, on 100,000 independent uniform points. Measured over the seeds used here,
    the worst error of an index was 0.016 (the additive function; 0.007 for the interaction and
    0.012 for the irrelevant input); the tolerance is 0.04, about two and a half times that.
    """

    TOLERANCE = 0.04
    N = 100_000

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_an_additive_function_gives_equal_first_and_total_order_indices(
        self, seed: int
    ) -> None:
        # f = 1 x1 + 2 x2 + 3 x3 with independent uniform inputs: input i explains
        # c_i ** 2 of the total c_1 ** 2 + c_2 ** 2 + c_3 ** 2 = 14, and has no interactions.
        coefficients = np.array([1.0, 2.0, 3.0])
        f_a, f_b, f_ab = scheme(lambda x: x @ coefficients, 3, self.N, seed)

        variance, first, total = sobolIndices(f_a, f_b, f_ab)

        expected = coefficients**2 / np.sum(coefficients**2)
        assert variance == pytest.approx(14 / 12, rel=0.02)
        assert first is not None and total is not None
        assert np.abs(first - expected).max() < self.TOLERANCE
        assert np.abs(total - expected).max() < self.TOLERANCE

    def test_a_pure_interaction_has_no_first_order_effect_and_a_full_total_effect(
        self,
    ) -> None:
        # f = (x1 - 1/2)(x2 - 1/2): each input alone explains nothing (the mean of the product
        # over the other input is 0), but together they explain everything. x3 does nothing.
        f_a, f_b, f_ab = scheme(lambda x: (x[:, 0] - 0.5) * (x[:, 1] - 0.5), 3, self.N, 0)

        _, first, total = sobolIndices(f_a, f_b, f_ab)

        assert first is not None and total is not None
        assert np.abs(first - np.array([0.0, 0.0, 0.0])).max() < self.TOLERANCE
        assert np.abs(total - np.array([1.0, 1.0, 0.0])).max() < self.TOLERANCE

    def test_an_input_the_function_ignores_has_indices_of_zero(self) -> None:
        f_a, f_b, f_ab = scheme(lambda x: np.sin(3 * x[:, 0]), 2, self.N, 0)

        _, first, total = sobolIndices(f_a, f_b, f_ab)

        assert first is not None and total is not None
        assert first[0] == pytest.approx(1.0, abs=self.TOLERANCE)
        assert abs(first[1]) < self.TOLERANCE
        assert abs(total[1]) < self.TOLERANCE

    def test_the_total_order_index_is_never_far_below_the_first_order_one(self) -> None:
        # In truth S_i <= ST_i; the estimates may cross by sampling error only.
        f_a, f_b, f_ab = scheme(
            lambda x: x[:, 0] + x[:, 0] * x[:, 1] + x[:, 2] ** 2, 3, 20_000, 3
        )

        _, first, total = sobolIndices(f_a, f_b, f_ab)

        assert first is not None and total is not None
        assert np.all(total >= first - 0.03)


class TestNoVariance:
    def test_a_constant_function_has_no_indices(self) -> None:
        constant = np.full(8, 3.5)

        variance, first, total = sobolIndices(constant, constant, np.full((2, 8), 3.5))

        assert variance == 0.0
        assert first is None and total is None

    def test_a_variance_above_zero_gives_indices_however_small(self) -> None:
        f_a = np.array([1.0, 1.0 + 1e-9])

        variance, first, total = sobolIndices(f_a, f_a[::-1].copy(), np.array([f_a]))

        assert variance > 0.0
        assert first is not None and total is not None


class TestWhatItRefuses:
    def test_f_a_must_be_a_vector(self) -> None:
        with pytest.raises(ValueError, match="vectors of the same length"):
            sobolIndices(np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((1, 2)))

    def test_f_b_must_be_as_long_as_f_a(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            sobolIndices(np.zeros(4), np.zeros(3), np.zeros((1, 4)))

    def test_f_ab_must_have_one_value_for_each_point(self) -> None:
        with pytest.raises(ValueError, match="one row of 4 values"):
            sobolIndices(np.zeros(4), np.zeros(4), np.zeros((2, 3)))

    def test_f_ab_must_be_a_table(self) -> None:
        with pytest.raises(ValueError, match="one row of 4 values"):
            sobolIndices(np.zeros(4), np.zeros(4), np.zeros(4))

    def test_one_point_is_not_enough_to_estimate_a_variance(self) -> None:
        with pytest.raises(ValueError, match="At least 2 points"):
            sobolIndices(np.zeros(1), np.zeros(1), np.zeros((1, 1)))

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("where", ["f_a", "f_b", "f_ab"])
    def test_a_value_that_is_not_finite(self, where: str, bad: float) -> None:
        arrays = {"f_a": np.arange(4.0), "f_b": np.arange(4.0), "f_ab": np.zeros((1, 4))}
        arrays[where] = arrays[where].copy()
        arrays[where].flat[1] = bad

        with pytest.raises(ValueError, match="finite"):
            sobolIndices(arrays["f_a"], arrays["f_b"], arrays["f_ab"])
