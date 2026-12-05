"""Unit tests for `saltelliMatrices` (roadmap task P7-05, specification 5.10, FR6).

What is tested: the shape and the validity of the two samples, that a parameter is one
coordinate that fills all of its columns (so that a one-hot block is whole), and that the
samples are balanced, independent of one another and reproducible from the seed. The
properties of the Sobol points were measured before the thresholds were set: at N = 1024 over
ten seeds the mean of a column was within 5e-6 of one half and no correlation, in a matrix or
between the matrices, was above 5e-5 (both printed as zero at five and four decimals). The
thresholds are far looser, because what they have to catch is a construction that is wrong (a
matrix reused, a coordinate shared between parameters), which gives correlations near 1.
"""

from __future__ import annotations

import numpy as np
import torch

from planexs import Boolean, Categorical, Fixed, Integer, Real, SearchSpace
from planexs.analyses.saltelliMatrices import saltelliMatrices
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder

N = 1024


def encoderOf(*parameters: object) -> SearchSpaceEncoder:
    """The encoder of a space made of the given parameters."""
    return SearchSpaceEncoder(SearchSpace(list(parameters)), RuntimeConfig())  # type: ignore[arg-type]


def mixed() -> SearchSpaceEncoder:
    """Two reals (columns 0 and 1), an unordered choice of three (2 to 4), an integer from 0 to
    10 (5) and a boolean (6): five parameters in seven columns.
    """
    return encoderOf(
        Real("x", 0.0, 1.0),
        Real("y", 0.0, 1.0),
        Categorical("k", ["a", "b", "c"]),
        Integer("n", 0, 10),
        Boolean("f"),
    )


def correlation(first: torch.Tensor, second: torch.Tensor) -> float:
    """The Pearson correlation of two columns."""
    return float(np.corrcoef(first.numpy(), second.numpy())[0, 1])


class TestTheMatrices:
    def test_both_have_one_row_for_each_sample_and_one_column_for_each_encoded_column(
        self,
    ) -> None:
        encoder = mixed()

        a, b = saltelliMatrices(encoder, N, seed=0)

        assert a.shape == b.shape == (N, encoder.n_columns) == (N, 7)

    def test_a_single_sample_has_the_right_shape(self) -> None:
        a, b = saltelliMatrices(mixed(), 1, seed=0)

        assert a.shape == b.shape == (1, 7)

    def test_every_value_is_in_the_unit_cube(self) -> None:
        a, b = saltelliMatrices(mixed(), N, seed=0)

        for matrix in (a, b):
            assert float(matrix.min()) >= 0.0 and float(matrix.max()) <= 1.0

    def test_the_precision_is_that_of_the_encoder(self) -> None:
        a, b = saltelliMatrices(mixed(), 16, seed=0)

        assert a.dtype == b.dtype == mixed().dtype

    def test_a_is_not_b(self) -> None:
        a, b = saltelliMatrices(mixed(), N, seed=0)

        assert not torch.equal(a, b)
        assert float((a[:, :2] - b[:, :2]).abs().mean()) > 0.2


class TestAParameterIsOneCoordinate:
    def test_an_unordered_choice_is_always_a_whole_one_hot_block(self) -> None:
        a, b = saltelliMatrices(mixed(), N, seed=0)

        for matrix in (a, b):
            block = matrix[:, 2:5]
            assert bool((block.sum(dim=1) == 1.0).all())
            assert set(block.flatten().tolist()) == {0.0, 1.0}

    def test_every_level_of_a_choice_is_equally_likely(self) -> None:
        a, _ = saltelliMatrices(mixed(), N, seed=0)

        counts = a[:, 2:5].sum(dim=0)

        assert float(counts.min()) >= N / 3 - 2 and float(counts.max()) <= N / 3 + 2

    def test_a_boolean_is_one_column_of_zeros_and_ones(self) -> None:
        a, _ = saltelliMatrices(mixed(), N, seed=0)

        assert set(a[:, 6].tolist()) == {0.0, 1.0}
        assert abs(float(a[:, 6].mean()) - 0.5) < 0.01

    def test_an_integer_is_rounded_onto_its_grid(self) -> None:
        a, _ = saltelliMatrices(mixed(), N, seed=0)

        grid = {level / 10 for level in range(11)}
        assert {round(value, 9) for value in a[:, 5].tolist()} <= {round(g, 9) for g in grid}
        assert len(set(a[:, 5].tolist())) == 11

    def test_a_fixed_parameter_takes_no_column_and_no_coordinate(self) -> None:
        encoder = encoderOf(Real("x", 0.0, 1.0), Fixed("k", 3.0), Real("y", 0.0, 1.0))

        a, b = saltelliMatrices(encoder, 64, seed=0)

        assert a.shape == b.shape == (64, 2)


class TestTheSamplesAreSpaceFillingAndIndependent:
    def test_the_columns_of_a_matrix_are_balanced(self) -> None:
        a, b = saltelliMatrices(mixed(), N, seed=0)

        for matrix in (a, b):
            assert abs(float(matrix[:, 0].mean()) - 0.5) < 0.005
            assert abs(float(matrix[:, 1].mean()) - 0.5) < 0.005

    def test_two_parameters_of_a_matrix_are_uncorrelated(self) -> None:
        a, b = saltelliMatrices(mixed(), N, seed=0)

        assert abs(correlation(a[:, 0], a[:, 1])) < 0.02
        assert abs(correlation(b[:, 0], b[:, 1])) < 0.02

    def test_the_same_parameter_in_a_and_in_b_is_uncorrelated(self) -> None:
        # The estimators need A and B to be independent: a copy would give a correlation of 1.
        a, b = saltelliMatrices(mixed(), N, seed=0)

        assert abs(correlation(a[:, 0], b[:, 0])) < 0.02
        assert abs(correlation(a[:, 1], b[:, 1])) < 0.02

    def test_a_parameter_of_a_is_uncorrelated_with_another_parameter_of_b(self) -> None:
        a, b = saltelliMatrices(mixed(), N, seed=0)

        assert abs(correlation(a[:, 0], b[:, 1])) < 0.02
        assert abs(correlation(a[:, 1], b[:, 0])) < 0.02

    def test_the_points_are_spread_over_the_square(self) -> None:
        a, _ = saltelliMatrices(mixed(), N, seed=0)

        # A 4 x 4 grid of the first two parameters: every cell holds 1024 / 16 = 64 points.
        cells = torch.zeros(4, 4)
        for x, y in zip(a[:, 0].tolist(), a[:, 1].tolist(), strict=True):
            cells[min(int(x * 4), 3), min(int(y * 4), 3)] += 1
        assert float(cells.min()) >= 60 and float(cells.max()) <= 68


class TestReproducibility:
    def test_the_same_seed_gives_the_same_matrices(self) -> None:
        first = saltelliMatrices(mixed(), 128, seed=5)
        second = saltelliMatrices(mixed(), 128, seed=5)

        assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])

    def test_another_seed_gives_other_matrices(self) -> None:
        first = saltelliMatrices(mixed(), 128, seed=5)
        second = saltelliMatrices(mixed(), 128, seed=6)

        assert not torch.equal(first[0], second[0])
        assert not torch.equal(first[1], second[1])

    def test_the_global_random_state_is_neither_read_nor_moved(self) -> None:
        torch.manual_seed(0)
        first = saltelliMatrices(mixed(), 128, seed=5)
        torch.manual_seed(999)
        before = torch.get_rng_state()
        second = saltelliMatrices(mixed(), 128, seed=5)

        assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
        assert torch.equal(before, torch.get_rng_state())
