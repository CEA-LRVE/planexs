"""Unit tests for `PredictionAxisConfig` (roadmap task P7-06, specification 3.4, 5.10, FR7).

What is tested: the three ways to say the values of an axis, what the schema refuses, and the
round trips. Whether a parameter exists, is searched or is a choice depends on the problem and
is tested with the analysis.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from planexs.analyses.PredictionAxisConfig import PredictionAxisConfig


class TestTheThreeWaysToSayTheValues:
    def test_a_name_alone_leaves_both_to_the_analysis(self) -> None:
        axis = PredictionAxisConfig(parameter="x")

        assert axis.n_points is None
        assert axis.values is None

    def test_a_count_of_points_can_be_given(self) -> None:
        assert PredictionAxisConfig(parameter="x", n_points=7).n_points == 7

    def test_the_values_can_be_given_and_keep_their_order_and_their_types(self) -> None:
        axis = PredictionAxisConfig(parameter="x", values=[0.9, 0.1, 3, "a", True])

        assert axis.values == [0.9, 0.1, 3, "a", True]
        assert [type(value) for value in axis.values or []] == [float, float, int, str, bool]

    def test_two_is_the_fewest_points_that_reach_both_ends_of_a_range(self) -> None:
        assert PredictionAxisConfig(parameter="x", n_points=2).n_points == 2

    def test_one_value_is_a_legal_axis(self) -> None:
        assert PredictionAxisConfig(parameter="x", values=[0.5]).values == [0.5]


class TestWhatTheSchemaRefuses:
    def test_both_a_count_and_the_values_is_an_error_that_names_both_and_the_parameter(
        self,
    ) -> None:
        with pytest.raises(ValidationError, match=r"'x' gives both n_points and values"):
            PredictionAxisConfig(parameter="x", n_points=3, values=[0.1, 0.2])

    def test_no_name_is_an_error(self) -> None:
        with pytest.raises(ValidationError) as caught:
            PredictionAxisConfig()  # type: ignore[call-arg]

        assert caught.value.errors()[0]["loc"] == ("parameter",)

    def test_an_empty_name_is_an_error(self) -> None:
        with pytest.raises(ValidationError) as caught:
            PredictionAxisConfig(parameter="")

        assert caught.value.errors()[0]["loc"] == ("parameter",)

    @pytest.mark.parametrize("bad", [1, 0, -3])
    def test_a_count_below_two_is_an_error(self, bad: int) -> None:
        with pytest.raises(ValidationError) as caught:
            PredictionAxisConfig(parameter="x", n_points=bad)

        assert caught.value.errors()[0]["loc"] == ("n_points",)

    @pytest.mark.parametrize("bad", [2.5, True, "5"])
    def test_a_count_that_is_not_a_whole_number_is_an_error(self, bad: object) -> None:
        with pytest.raises(ValidationError):
            PredictionAxisConfig(parameter="x", n_points=bad)  # type: ignore[arg-type]

    def test_an_empty_list_of_values_is_an_error(self) -> None:
        with pytest.raises(ValidationError) as caught:
            PredictionAxisConfig(parameter="x", values=[])

        assert caught.value.errors()[0]["loc"] == ("values",)

    def test_a_value_given_twice_is_an_error_that_names_it(self) -> None:
        with pytest.raises(ValidationError, match=r"\['0.2'\] repeat"):
            PredictionAxisConfig(parameter="x", values=[0.2, 0.5, 0.2])

    def test_an_unknown_field_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            PredictionAxisConfig(parameter="x", count=3)  # type: ignore[call-arg]

    def test_an_axis_is_frozen(self) -> None:
        axis = PredictionAxisConfig(parameter="x")

        with pytest.raises(ValidationError):
            axis.parameter = "y"  # type: ignore[misc]


class TestRoundTrip:
    @pytest.mark.parametrize(
        "axis",
        [
            PredictionAxisConfig(parameter="x"),
            PredictionAxisConfig(parameter="x", n_points=9),
            PredictionAxisConfig(parameter="kind", values=["b", "a"]),
            PredictionAxisConfig(parameter="n", values=[3, 1, 2]),
        ],
    )
    def test_an_axis_survives_a_dump_and_a_load_through_json(
        self, axis: PredictionAxisConfig
    ) -> None:
        dumped = axis.model_dump(mode="json")

        assert json.loads(json.dumps(dumped)) == dumped
        assert PredictionAxisConfig.model_validate_json(axis.model_dump_json()) == axis

    def test_the_values_keep_their_types_through_json(self) -> None:
        axis = PredictionAxisConfig(parameter="x", values=[1, 2.0, "3", False])

        loaded = PredictionAxisConfig.model_validate_json(axis.model_dump_json())

        assert [type(value) for value in loaded.values or []] == [int, float, str, bool]
