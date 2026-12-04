"""Unit tests for `searchedDimension`: how many parameters a design spreads points over."""

from __future__ import annotations

import pytest

from planexs import (
    Boolean,
    Categorical,
    Choice,
    Derived,
    Fixed,
    Integer,
    Real,
    SearchSpace,
)
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.goals.searchedDimension import searchedDimension


def problemOver(*parameters: object) -> Problem:
    """A problem with the given parameters and one continuous outcome."""
    return Problem(
        search_space=SearchSpace(list(parameters)),  # type: ignore[arg-type]
        outcomes=[Outcome(name="y", type="continuous")],
    )


class TestWhatCounts:
    def test_a_real_and_an_integer_count_one_each(self) -> None:
        assert searchedDimension(problemOver(Real("x", 0.0, 1.0), Integer("n", 1, 9))) == 2

    def test_a_choice_counts_one_however_many_values_it_has(self) -> None:
        problem = problemOver(
            Categorical("kind", ["a", "b", "c", "d"]), Choice("n", [1, 2, 3], "int")
        )

        assert searchedDimension(problem) == 2

    def test_a_boolean_counts_one(self) -> None:
        assert searchedDimension(problemOver(Real("x", 0.0, 1.0), Boolean("flag"))) == 2

    def test_a_fixed_parameter_is_a_constant_and_counts_nothing(self) -> None:
        problem = problemOver(Real("x", 0.0, 1.0), Fixed("batch", 32))

        assert searchedDimension(problem) == 1

    def test_a_derived_parameter_is_computed_and_counts_nothing(self) -> None:
        problem = problemOver(
            Real("x", 0.0, 1.0), Real("y", 0.0, 1.0), Derived("d", "x + y", "float")
        )

        assert searchedDimension(problem) == 2

    def test_a_parameter_that_another_switches_on_still_counts(self) -> None:
        problem = problemOver(
            Real("x", 0.0, 1.0),
            Categorical("kind", ["a", "b"], dependent_parameters={"b": ["depth"]}),
            Integer("depth", 1, 5),
        )

        assert searchedDimension(problem) == 3

    def test_a_space_with_nothing_to_search_has_dimension_zero(self) -> None:
        assert searchedDimension(problemOver(Fixed("batch", 32))) == 0


class TestItAgreesWithTheEncoder:
    """The encoder decides what is searched, and lays one column group out for each. The recipe
    counts the same parameters without importing the encoder, which its layer may not, so this
    test is what keeps the two rules together."""

    @pytest.mark.parametrize(
        "parameters",
        [
            [Real("x", 0.0, 1.0)],
            [Real("x", 0.0, 1.0), Integer("n", 1, 9), Boolean("flag")],
            [
                Categorical("kind", ["a", "b", "c"]),
                Choice("n", [1, 2, 3], "int"),
                Real("x", 0.0, 1.0),
            ],
            [Real("x", 0.0, 1.0), Fixed("batch", 32), Derived("d", "x * 2", "float")],
            [
                Real("x", 0.0, 1.0),
                Categorical("kind", ["a", "b"], dependent_parameters={"b": ["depth"]}),
                Integer("depth", 1, 5),
            ],
        ],
        ids=["one-real", "mixed", "choices", "fixed-and-derived", "conditional"],
    )
    def test_the_count_is_the_number_of_encodings(self, parameters: list[object]) -> None:
        problem = problemOver(*parameters)

        encoder = SearchSpaceEncoder(problem.search_space, config=EncoderConfig())

        assert searchedDimension(problem) == len(encoder.encodings)
