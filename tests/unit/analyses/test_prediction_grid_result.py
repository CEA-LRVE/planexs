"""Unit tests for the records of the prediction-grid result (roadmap task P7-06,
specification 5.10, 3.11): `GridAxis`, `FixedParameter`, `OutcomeGrid` and
`PredictionGridResult`.

What is tested: what each record refuses when it is built, the consistency of the result (the
shape, the flags and the outcomes describe one grid), immutability, comparison and hashing by
value, the derived properties, and the exact round trip through JSON.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from planexs.analyses.AnalysisResult import AnalysisResult
from planexs.analyses.FixedParameter import FixedParameter
from planexs.analyses.GridAxis import GridAxis
from planexs.analyses.OutcomeGrid import OutcomeGrid
from planexs.analyses.PredictionGridResult import PredictionGridResult
from planexs.core.ConfigError import ConfigError


def result(**changes: Any) -> PredictionGridResult:
    """A valid result: a 2 by 3 grid whose second point is not feasible."""
    fields: dict[str, Any] = {
        "analysis": "prediction_grid_v1",
        "history_version": 4,
        "space": "latent",
        "includes_observation_noise": False,
        "n_observations": 8,
        "is_low_data": False,
        "axes": (
            GridAxis(parameter="a", values=(0.0, 1.0)),
            GridAxis(parameter="b", values=(1, 2, 3)),
        ),
        "fixed": (FixedParameter(parameter="c", value="adam", source="default"),),
        "is_feasible": (True, False, True, True, True, True),
        "outcomes": (
            OutcomeGrid(
                outcome="y",
                mean=(1.0, None, 3.0, 4.0, 5.0, 6.0),
                std=(0.1, None, 0.3, 0.4, 0.5, 0.6),
            ),
        ),
    }
    fields.update(changes)
    return PredictionGridResult(**fields)


class TestGridAxis:
    def test_it_holds_the_values_in_order(self) -> None:
        axis = GridAxis(parameter="a", values=(0.5, 0.1, 0.9))

        assert axis.values == (0.5, 0.1, 0.9)

    def test_a_value_twice_is_an_error_that_names_it(self) -> None:
        with pytest.raises(ValidationError, match=r"\['1'\] repeat"):
            GridAxis(parameter="a", values=(1, 2, 1))

    def test_an_axis_has_at_least_one_value(self) -> None:
        with pytest.raises(ValidationError):
            GridAxis(parameter="a", values=())

    def test_a_value_that_is_not_finite_is_an_error(self) -> None:
        with pytest.raises(ValidationError):
            GridAxis(parameter="a", values=(float("nan"),))

    def test_it_is_frozen_and_compared_and_hashed_by_value(self) -> None:
        axis = GridAxis(parameter="a", values=(1, 2))

        with pytest.raises(ValidationError):
            axis.parameter = "b"  # type: ignore[misc]
        assert axis == GridAxis(parameter="a", values=(1, 2))
        assert hash(axis) == hash(GridAxis(parameter="a", values=(1, 2)))


class TestFixedParameter:
    @pytest.mark.parametrize("source", ["configured", "default"])
    def test_the_two_sources_are_accepted(self, source: str) -> None:
        assert FixedParameter(parameter="c", value=1.0, source=source).source == source  # type: ignore[arg-type]

    def test_any_other_source_is_an_error(self) -> None:
        with pytest.raises(ValidationError):
            FixedParameter(parameter="c", value=1.0, source="midpoint")  # type: ignore[arg-type]

    @pytest.mark.parametrize("value", [1, 0.5, "adam", True])
    def test_a_value_keeps_its_type(self, value: object) -> None:
        record = FixedParameter(parameter="c", value=value, source="default")  # type: ignore[arg-type]

        assert type(record.value) is type(value)


class TestOutcomeGrid:
    def test_it_holds_the_two_tables(self) -> None:
        grid = OutcomeGrid(outcome="y", mean=(1.0, None), std=(0.1, None))

        assert grid.mean == (1.0, None)
        assert grid.std == (0.1, None)

    def test_a_different_number_of_means_and_deviations_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="mean holds 2 entries and std holds 1"):
            OutcomeGrid(outcome="y", mean=(1.0, 2.0), std=(0.1,))

    def test_a_point_with_a_mean_and_no_deviation_is_an_error_that_names_it(self) -> None:
        with pytest.raises(
            ValidationError, match=r"point 1 has a mean of 2\.0 and a std of None"
        ):
            OutcomeGrid(outcome="y", mean=(1.0, 2.0), std=(0.1, None))

    def test_a_negative_deviation_is_an_error_that_names_the_point(self) -> None:
        with pytest.raises(ValidationError, match=r"-0\.5 at the point 1"):
            OutcomeGrid(outcome="y", mean=(1.0, 2.0), std=(0.1, -0.5))

    def test_a_zero_deviation_is_fine(self) -> None:
        assert OutcomeGrid(outcome="y", mean=(1.0,), std=(0.0,)).std == (0.0,)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_a_number_that_is_not_finite_is_an_error(self, bad: float) -> None:
        with pytest.raises(ValidationError):
            OutcomeGrid(outcome="y", mean=(bad,), std=(0.1,))


class TestTheResultIsConsistent:
    def test_a_valid_result_is_built(self) -> None:
        built = result()

        assert built.space == "latent"
        assert built.shape == (2, 3)

    def test_it_is_an_analysis_result_and_says_which_analysis_and_which_history(self) -> None:
        built = result()

        assert isinstance(built, AnalysisResult)
        assert (built.analysis, built.history_version) == ("prediction_grid_v1", 4)

    def test_a_parameter_that_is_an_axis_and_fixed_is_an_error_that_names_it(self) -> None:
        with pytest.raises(ValidationError, match=r"\['a'\] are named more than once"):
            result(fixed=(FixedParameter(parameter="a", value=0.5, source="configured"),))

    def test_two_axes_over_one_parameter_is_an_error(self) -> None:
        axes = (GridAxis(parameter="a", values=(0.0,)), GridAxis(parameter="a", values=(1.0,)))
        with pytest.raises(ValidationError, match="named more than once"):
            result(
                axes=axes,
                is_feasible=(True,),
                outcomes=(OutcomeGrid(outcome="y", mean=(1.0,), std=(0.1,)),),
            )

    def test_flags_that_do_not_match_the_shape_are_an_error_that_gives_both(self) -> None:
        with pytest.raises(ValidationError, match=r"holds 5 entries.*shape \(2, 3\) give 6"):
            result(is_feasible=(True,) * 5)

    def test_a_grid_with_no_feasible_point_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="no point of the grid is feasible"):
            result(
                is_feasible=(False,) * 6,
                outcomes=(OutcomeGrid(outcome="y", mean=(None,) * 6, std=(None,) * 6),),
            )

    def test_an_outcome_with_the_wrong_number_of_points_is_an_error_that_names_it(
        self,
    ) -> None:
        short = OutcomeGrid(outcome="y", mean=(1.0, None, 3.0), std=(0.1, None, 0.3))
        with pytest.raises(
            ValidationError, match="outcome 'y' holds 3 points, but the grid has 6"
        ):
            result(outcomes=(short,))

    def test_an_outcome_evaluated_at_other_points_than_the_flags_say_is_an_error(self) -> None:
        wrong = OutcomeGrid(outcome="y", mean=(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), std=(0.1,) * 6)
        with pytest.raises(
            ValidationError, match="evaluated at other points than is_feasible"
        ):
            result(outcomes=(wrong,))

    def test_two_outcomes_with_one_name_are_an_error(self) -> None:
        one = result().outcomes[0]
        with pytest.raises(ValidationError, match=r"\['y'\] repeat"):
            result(outcomes=(one, one))

    def test_at_least_one_outcome_is_needed(self) -> None:
        with pytest.raises(ValidationError):
            result(outcomes=())

    def test_there_may_be_no_fixed_parameter(self) -> None:
        assert result(fixed=()).fixed == ()

    def test_the_space_must_be_latent_or_response(self) -> None:
        with pytest.raises(ValidationError):
            result(space="posterior")

    def test_a_count_of_observations_cannot_be_negative(self) -> None:
        with pytest.raises(ValidationError):
            result(n_observations=-1)


class TestWhatItSaysAboutItself:
    def test_the_shape_is_the_number_of_values_of_each_axis_in_order(self) -> None:
        assert result().shape == (2, 3)

    def test_the_number_of_points_is_the_product_of_the_shape(self) -> None:
        assert result().n_points == 6

    def test_the_number_of_feasible_points_counts_the_flags(self) -> None:
        assert result().n_feasible == 5

    def test_it_says_which_outcomes_it_holds_and_gives_each_one(self) -> None:
        built = result()

        assert built.forOutcome("y") is built.outcomes[0]

    def test_an_outcome_it_does_not_hold_is_an_error_that_lists_those_it_does(self) -> None:
        with pytest.raises(ConfigError, match=r"'z' is not in the result; it holds \['y'\]"):
            result().forOutcome("z")

    def test_the_noise_and_the_fit_are_stated(self) -> None:
        built = result(includes_observation_noise=True, space="response", is_low_data=True)

        assert built.includes_observation_noise is True
        assert built.space == "response"
        assert built.is_low_data is True
        assert built.n_observations == 8


class TestImmutabilityAndComparison:
    def test_no_field_can_be_assigned(self) -> None:
        with pytest.raises(ValidationError):
            result().space = "response"  # type: ignore[misc]

    def test_everything_in_it_is_a_tuple_so_it_cannot_be_changed(self) -> None:
        built = result()

        for value in (built.axes, built.fixed, built.is_feasible, built.outcomes):
            assert isinstance(value, tuple)
        assert isinstance(built.outcomes[0].mean, tuple)

    def test_equal_results_are_equal_and_hash_alike(self) -> None:
        assert result() == result()
        assert hash(result()) == hash(result())

    def test_a_different_number_makes_a_different_result(self) -> None:
        other = OutcomeGrid(
            outcome="y",
            mean=(1.0, None, 3.0, 4.0, 5.0, 6.5),
            std=(0.1, None, 0.3, 0.4, 0.5, 0.6),
        )

        assert result() != result(outcomes=(other,))

    def test_it_can_be_a_member_of_a_set(self) -> None:
        assert len({result(), result()}) == 1


class TestRoundTrip:
    def test_to_dict_is_plain_json_and_none_is_written_as_null(self) -> None:
        data = result().toDict()

        assert json.loads(json.dumps(data)) == data
        assert data["outcomes"][0]["mean"][1] is None  # type: ignore[index]

    def test_from_dict_gives_back_an_equal_result(self) -> None:
        built = result()

        assert PredictionGridResult.fromDict(built.toDict()) == built

    def test_it_survives_a_trip_through_json_text(self) -> None:
        built = result(
            axes=(
                GridAxis(parameter="rate", values=(0.1, 1.0)),
                GridAxis(parameter="depth", values=(1, 2, 3)),
                GridAxis(parameter="solver", values=("adam", "sgd")),
            ),
            fixed=(),
            is_feasible=(True,) * 12,
            outcomes=(
                OutcomeGrid(
                    outcome="y", mean=tuple(float(k) for k in range(12)), std=(0.5,) * 12
                ),
            ),
        )

        loaded = PredictionGridResult.fromDict(json.loads(json.dumps(built.toDict())))

        assert loaded == built
        assert [type(value) for value in loaded.axes[1].values] == [int, int, int]
        assert [type(value) for value in loaded.axes[0].values] == [float, float]

    def test_a_dictionary_with_a_field_that_does_not_exist_is_refused(self) -> None:
        data = result().toDict()
        data["extra"] = 1

        with pytest.raises(ValidationError, match="Extra inputs"):
            PredictionGridResult.fromDict(data)

    def test_a_dictionary_that_breaks_the_consistency_is_refused(self) -> None:
        data = result().toDict()
        data["is_feasible"] = [True, True, True, True, True, True]

        with pytest.raises(ValidationError, match="evaluated at other points"):
            PredictionGridResult.fromDict(data)
