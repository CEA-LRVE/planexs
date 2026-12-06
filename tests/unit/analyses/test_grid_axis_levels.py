"""Unit tests for `gridAxisLevels` (roadmap task P7-06, specification 5.5, 5.10).

What is tested: how each kind of parameter is swept (linear, log-scaled, integer and stepped
ranges, choices), that values that rounding made equal are kept once, that given values are
used as they are, that the sweep follows the encoder's own rounding, the refusals and their
field paths, and that a conditional range is swept like any other.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import pytest
from prediction_grid_fakes import KINDS, axis, makeConditionalProblem, makeMixedProblem

from planexs import Categorical, Real, SearchSpace
from planexs.analyses.gridAxisLevels import gridAxisLevels
from planexs.analyses.PredictionAxisConfig import PredictionAxisConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Outcome import Outcome
from planexs.domain.parameters.Range import Range
from planexs.domain.Problem import Problem
from planexs.encoding.ParameterEncoding import LevelValue
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder

COMPONENT = "analysis 'prediction_grid_v1'"


def problemOf(*parameters: Any) -> Problem:
    """A problem over the given parameters, with one outcome."""
    return Problem(
        search_space=SearchSpace(list(parameters)),
        outcomes=[Outcome(name="y", type="continuous")],
    )


def levels(
    problem: Problem,
    name: str,
    *,
    runtime: RuntimeConfig | None = None,
    default_points: int = 5,
    max_points: int = 10000,
    **fields: Any,
) -> tuple[LevelValue, ...]:
    """The values of the axis over `name`, as the analysis computes them."""
    bound = RuntimeConfig() if runtime is None else runtime
    declared = {parameter.name: parameter for parameter in problem.search_space.parameters}
    return gridAxisLevels(
        PredictionAxisConfig(**axis(name, **fields)),
        declared[name],
        SearchSpaceEncoder(problem.search_space, bound),
        bound,
        default_points=default_points,
        max_points=max_points,
        component=COMPONENT,
        field_path="axes[0]",
    )


class TestARange:
    def test_a_linear_range_is_spread_evenly_from_its_lower_to_its_upper_bound(self) -> None:
        values = levels(problemOf(Real("t", 20.0, 80.0)), "t", n_points=5)

        assert values == pytest.approx([20.0, 35.0, 50.0, 65.0, 80.0])

    def test_the_ends_of_the_range_are_always_included(self) -> None:
        values = levels(problemOf(Real("t", -3.0, 7.0)), "t", n_points=11)

        assert values[0] == -3.0
        assert values[-1] == 7.0

    def test_a_log_scaled_range_is_spread_evenly_in_the_logarithm(self) -> None:
        values = levels(problemOf(Range("c", (0.01, 1.0), scaling="log")), "c", n_points=5)

        # 0.01, 0.0316.., 0.1, 0.316.., 1: a constant ratio of 10 ** 0.5 between neighbours.
        assert values == pytest.approx([0.01, 0.01 * 10**0.5, 0.1, 0.1 * 10**0.5, 1.0])
        ratios = [float(b) / float(a) for a, b in itertools.pairwise(values)]
        assert ratios == pytest.approx([math.sqrt(10)] * 4)

    def test_every_value_is_inside_the_bounds(self) -> None:
        for scaling in ("linear", "log"):
            values = levels(
                problemOf(Range("c", (0.001, 7.3), scaling=scaling)), "c", n_points=37
            )

            assert all(0.001 <= float(value) <= 7.3 for value in values)

    def test_an_integer_range_gives_integers_and_each_value_once(self) -> None:
        # Ten points over three integers: the sweep lands on each one several times.
        values = levels(makeMixedProblem(), "depth", n_points=10)

        assert values == (1, 2, 3)
        assert all(type(value) is int for value in values)

    def test_a_stepped_range_is_rounded_onto_its_grid(self) -> None:
        values = levels(makeMixedProblem(), "share", n_points=25)

        # Eleven values 0, 0.1, ..., 1.0 however many points are asked for.
        assert values == pytest.approx([k / 10 for k in range(11)])

    def test_a_coarse_sweep_of_a_stepped_range_keeps_only_values_that_are_on_the_grid(
        self,
    ) -> None:
        values = levels(makeMixedProblem(), "share", n_points=4)

        assert len(values) == 4
        for value in values:
            assert round(float(value) * 10) == pytest.approx(float(value) * 10)

    def test_the_values_never_repeat_and_never_decrease(self) -> None:
        values = levels(makeMixedProblem(), "depth", n_points=100)

        assert list(values) == sorted(set(values))

    def test_without_a_count_the_default_of_the_analysis_is_used(self) -> None:
        values = levels(problemOf(Real("t", 0.0, 1.0)), "t", default_points=9)

        assert len(values) == 9

    def test_a_count_of_the_axis_wins_over_the_default(self) -> None:
        values = levels(problemOf(Real("t", 0.0, 1.0)), "t", default_points=9, n_points=3)

        assert values == pytest.approx([0.0, 0.5, 1.0])

    def test_two_points_are_the_two_ends(self) -> None:
        assert levels(problemOf(Real("t", 2.0, 4.0)), "t", n_points=2) == (2.0, 4.0)

    def test_a_single_precision_runtime_gives_values_inside_the_bounds(self) -> None:
        values = levels(
            problemOf(Real("t", 0.0, 1.0)),
            "t",
            runtime=RuntimeConfig(dtype="float32"),
            n_points=5,
        )

        assert values == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0], abs=1e-6)

    def test_a_conditional_range_is_swept_like_any_other(self) -> None:
        # `extra` exists only when `kind` is `b`, which an encoder over the whole space cannot
        # decode on its own for the other kinds: the sweep must not depend on it.
        values = levels(makeConditionalProblem(), "extra", n_points=3)

        assert values == pytest.approx([0.0, 0.5, 1.0])


class TestAChoice:
    def test_it_takes_all_its_levels_in_the_order_the_parameter_lists_them(self) -> None:
        assert levels(makeConditionalProblem(), "kind") == tuple(KINDS)

    def test_an_ordered_choice_takes_its_levels_in_rank_order(self) -> None:
        from planexs.domain.parameters.Choice import Choice

        ordered = Choice("size", [30, 10, 20], parameter_type="int", is_ordered=True)

        assert levels(problemOf(ordered), "size") == (10, 20, 30)

    def test_a_boolean_takes_both_values(self) -> None:
        from planexs import Boolean

        assert set(levels(problemOf(Boolean("flag"), Real("x", 0.0, 1.0)), "flag")) == {
            True,
            False,
        }

    def test_a_count_of_points_is_an_error_that_says_a_choice_has_levels(self) -> None:
        with pytest.raises(ConfigError) as caught:
            levels(makeConditionalProblem(), "kind", n_points=2)

        assert "it has levels, not a domain" in caught.value.message
        assert caught.value.field_path == "axes[0].n_points"
        assert caught.value.component == COMPONENT


class TestGivenValues:
    def test_they_are_used_as_given_in_the_order_given_and_not_rounded(self) -> None:
        values = levels(problemOf(Real("t", 0.0, 1.0)), "t", values=[0.9, 0.123456789, 0.5])

        assert values == (0.9, 0.123456789, 0.5)

    def test_they_work_for_a_choice(self) -> None:
        assert levels(makeConditionalProblem(), "kind", values=["c", "a"]) == ("c", "a")

    def test_they_are_not_capped_here_because_the_grid_is_capped_as_a_whole(self) -> None:
        values = levels(
            problemOf(Real("t", 0.0, 1.0)), "t", max_points=2, values=[0.1, 0.2, 0.3]
        )

        assert len(values) == 3


class TestWhatItRefuses:
    def test_a_parameter_with_a_single_value_has_nothing_to_vary(self) -> None:
        with pytest.raises(ConfigError) as caught:
            levels(makeMixedProblem(), "version")

        assert "has a single value" in caught.value.message
        assert caught.value.field_path == "axes[0].parameter"

    def test_a_computed_parameter_has_no_encoding_and_is_refused_the_same_way(self) -> None:
        with pytest.raises(ConfigError, match="is not searched"):
            levels(makeMixedProblem(), "double_rate")

    def test_a_range_asked_for_more_points_than_the_cap_is_refused_before_it_is_swept(
        self,
    ) -> None:
        with pytest.raises(ConfigError) as caught:
            levels(problemOf(Real("t", 0.0, 1.0)), "t", max_points=50, n_points=10**9)

        assert "1000000000 points, more than the 50" in caught.value.message
        assert caught.value.field_path == "axes[0].n_points"

    def test_the_default_resolution_over_the_cap_names_the_setting_to_change(self) -> None:
        with pytest.raises(ConfigError) as caught:
            levels(problemOf(Real("t", 0.0, 1.0)), "t", max_points=10, default_points=25)

        assert caught.value.field_path == "n_axis_points"

    def test_a_choice_is_never_refused_for_its_size(self) -> None:
        many = Categorical("k", [f"v{n}" for n in range(40)])

        assert len(levels(problemOf(many, Real("x", 0.0, 1.0)), "k", max_points=5)) == 40
