"""Unit tests for `resolveFixedParameters` (roadmap task P7-06, specification 3.4, 5.10, FR13).

What is tested, in the words of the card: fixed values are honoured, and the defaults are used
when none are given. Also: that a value nobody chose is never invented, the one exception (a
conditional parameter), the record of where each value came from, and what is never held.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from prediction_grid_fakes import makeConditionalProblem, makeMixedProblem

from planexs import Real, SearchSpace
from planexs.analyses.FixedParameter import FixedParameter
from planexs.analyses.resolveFixedParameters import resolveFixedParameters
from planexs.core.ConfigError import ConfigError
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.encoding.ParameterEncoding import LevelValue
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder

COMPONENT = "analysis 'prediction_grid_v1'"


def resolve(
    problem: Problem, axes: Sequence[str], configured: Mapping[str, LevelValue] | None = None
) -> tuple[dict[str, LevelValue], tuple[FixedParameter, ...], frozenset[str]]:
    """Resolves the held values of `problem` with the given axes and configured values."""
    return resolveFixedParameters(
        {parameter.name: parameter for parameter in problem.search_space.parameters},
        SearchSpaceEncoder(problem.search_space, RuntimeConfig()),
        axes,
        {} if configured is None else configured,
        component=COMPONENT,
    )


def planeOf(**defaults: Any) -> Problem:
    """Three reals `a`, `b` and `c` in `[0, 1]`, with the given defaults."""
    return Problem(
        search_space=SearchSpace(
            [Real(name, 0.0, 1.0, default=defaults.get(name)) for name in "abc"]
        ),
        outcomes=[Outcome(name="y", type="continuous")],
    )


class TestFixedValuesAreHonoured:
    def test_a_configured_value_is_the_value_held(self) -> None:
        held, records, _ = resolve(planeOf(), ["a"], {"b": 0.25, "c": 0.75})

        assert held == {"b": 0.25, "c": 0.75}
        assert records == (
            FixedParameter(parameter="b", value=0.25, source="configured"),
            FixedParameter(parameter="c", value=0.75, source="configured"),
        )

    def test_a_configured_value_wins_over_the_default(self) -> None:
        held, records, _ = resolve(planeOf(b=0.9, c=0.1), ["a"], {"b": 0.2})

        assert held == {"b": 0.2, "c": 0.1}
        assert [(r.parameter, r.source) for r in records] == [
            ("b", "configured"),
            ("c", "default"),
        ]

    def test_a_configured_value_is_kept_exactly_as_given_and_with_its_type(self) -> None:
        held, _, _ = resolve(
            makeMixedProblem(), ["rate"], {"depth": 3, "solver": "sgd", "share": 0.3}
        )

        assert held == {"depth": 3, "share": 0.3, "solver": "sgd"}
        assert type(held["depth"]) is int


class TestDefaultsAreUsedWhenNoneAreGiven:
    def test_the_default_of_each_parameter_is_held(self) -> None:
        held, records, _ = resolve(planeOf(b=0.4, c=0.6), ["a"])

        assert held == {"b": 0.4, "c": 0.6}
        assert {record.source for record in records} == {"default"}

    def test_a_default_of_zero_is_a_default(self) -> None:
        held, _, _ = resolve(planeOf(b=0.0, c=0.0), ["a"])

        assert held == {"b": 0.0, "c": 0.0}

    def test_every_kind_of_parameter_gives_its_default(self) -> None:
        held, records, _ = resolve(makeMixedProblem(), ["rate"])

        assert held == {"depth": 2, "share": 0.5, "solver": "adam"}
        assert {record.source for record in records} == {"default"}

    def test_the_records_follow_the_order_of_the_search_space(self) -> None:
        _, records, _ = resolve(makeMixedProblem(), ["rate"], {"solver": "sgd"})

        assert [record.parameter for record in records] == ["depth", "share", "solver"]


class TestAValueNobodyChoseIsNeverInvented:
    def test_a_parameter_with_neither_is_an_error_that_names_it(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolve(planeOf(), ["a"], {"b": 0.5})

        assert "['c']" in caught.value.message
        assert "does not choose a value" in caught.value.message
        assert caught.value.field_path == "fixed"
        assert caught.value.component == COMPONENT

    def test_every_such_parameter_is_listed_in_the_one_error(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolve(planeOf(), ["a"])

        assert "['b', 'c']" in caught.value.message

    def test_the_error_says_the_three_ways_to_fix_it(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolve(planeOf(), ["a"])

        suggestion = caught.value.suggestion or ""
        assert "'fixed'" in suggestion and "default" in suggestion and "axis" in suggestion

    def test_an_axis_needs_no_value(self) -> None:
        held, records, _ = resolve(planeOf(), ["a", "b", "c"])

        assert held == {}
        assert records == ()


class TestAConditionalParameter:
    def test_without_a_value_it_is_reported_as_unset_and_not_an_error_yet(self) -> None:
        held, records, unset = resolve(makeConditionalProblem(), ["kind"], {"x": 0.5})

        assert unset == frozenset({"extra"})
        assert held == {"x": 0.5}
        assert [record.parameter for record in records] == ["x"]

    def test_with_a_configured_value_it_is_held_like_any_other(self) -> None:
        held, _, unset = resolve(makeConditionalProblem(), ["kind"], {"x": 0.5, "extra": 0.2})

        assert held == {"extra": 0.2, "x": 0.5}
        assert unset == frozenset()

    def test_a_choice_that_switches_it_on_still_needs_a_value_itself(self) -> None:
        with pytest.raises(ConfigError, match=r"\['kind'\]"):
            resolve(makeConditionalProblem(), ["x"], {"extra": 0.2})

    def test_as_an_axis_it_is_neither_held_nor_unset(self) -> None:
        held, _, unset = resolve(makeConditionalProblem(), ["kind", "extra"], {"x": 0.5})

        assert "extra" not in held
        assert unset == frozenset()


class TestWhatIsNeverHeld:
    def test_a_parameter_with_a_single_value_and_a_computed_one_are_not_held(self) -> None:
        held, records, _ = resolve(makeMixedProblem(), ["rate"])

        assert "version" not in held and "double_rate" not in held
        assert {record.parameter for record in records} == {"depth", "share", "solver"}

    @pytest.mark.parametrize("name", ["version", "double_rate", "nothing"])
    def test_a_fixed_value_for_one_of_them_is_an_error_with_the_path_of_the_entry(
        self, name: str
    ) -> None:
        with pytest.raises(ConfigError) as caught:
            resolve(makeMixedProblem(), ["rate"], {name: 1})

        assert f"{name!r} is given a fixed value, but it is not a searched parameter" in (
            caught.value.message
        )
        assert caught.value.field_path == f"fixed.{name}"
