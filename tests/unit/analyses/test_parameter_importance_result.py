"""Unit tests for `ParameterImportanceResult` (roadmap task P7-05, specification 5.10, FR6).

What is tested: that a result holds what it was given and derives the names of the parameters
and the number of evaluations from it, that it is checked when it is built (distinct outcomes
over the same parameters), that nothing in it can be changed, that it finds an outcome by name,
and that it survives a JSON round trip exactly and refuses to load when what was stored says
otherwise.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from planexs.analyses.OutcomeImportance import OutcomeImportance
from planexs.analyses.ParameterImportanceResult import ParameterImportanceResult
from planexs.core.ConfigError import ConfigError


def outcome(
    name: str = "y", parameters: tuple[str, ...] = ("a", "b", "c")
) -> OutcomeImportance:
    """A record for an outcome that varies, over the given parameters."""
    return OutcomeImportance(
        outcome=name,
        variance=2.0,
        first_order={p: 0.25 for p in parameters},
        total_order={p: 0.5 for p in parameters},
    )


def result(**overrides: Any) -> ParameterImportanceResult:
    """A valid result: three parameters, one outcome, from 1024 samples."""
    fields: dict[str, Any] = {
        "analysis": "parameter_importance_v1",
        "history_version": 6,
        "space": "latent",
        "n_samples": 1024,
        "n_observations": 20,
        "is_low_data": False,
        "outcomes": (outcome(),),
    }
    fields.update(overrides)
    return ParameterImportanceResult(**fields)


class TestAValidResult:
    def test_it_holds_what_it_was_given(self) -> None:
        built = result()

        assert built.analysis == "parameter_importance_v1"
        assert built.history_version == 6
        assert built.space == "latent"
        assert (built.n_samples, built.n_observations, built.is_low_data) == (1024, 20, False)
        assert built.outcomes == (outcome(),)

    def test_the_parameter_names_are_those_of_the_outcomes_in_order(self) -> None:
        assert result().parameter_names == ("a", "b", "c")

    def test_the_number_of_evaluations_is_n_times_the_parameters_plus_two(self) -> None:
        assert result().n_evaluations == 1024 * (3 + 2)
        assert result(n_samples=2).n_evaluations == 2 * 5

    def test_several_outcomes_over_the_same_parameters_are_allowed(self) -> None:
        built = result(outcomes=(outcome("y"), outcome("z")))

        assert [record.outcome for record in built.outcomes] == ["y", "z"]

    def test_the_space_must_be_a_prediction_space(self) -> None:
        assert result(space="response").space == "response"
        with pytest.raises(ValidationError):
            result(space="probability")

    def test_the_result_says_whether_the_model_was_fitted_on_too_little_data(self) -> None:
        built = result(n_observations=3, is_low_data=True)

        assert built.is_low_data is True and built.n_observations == 3


class TestForOutcome:
    def test_it_finds_an_outcome_by_name(self) -> None:
        built = result(outcomes=(outcome("y"), outcome("z")))

        assert built.forOutcome("z").outcome == "z"
        assert built.forOutcome("y") is built.outcomes[0]

    def test_an_outcome_that_was_not_analysed_is_an_error_that_lists_those_that_were(
        self,
    ) -> None:
        built = result(outcomes=(outcome("y"), outcome("z")))

        with pytest.raises(ConfigError, match=r"'w' was not analysed") as caught:
            built.forOutcome("w")

        assert "['y', 'z']" in str(caught.value)
        assert caught.value.field_path == "outcome"


class TestWhatItRefuses:
    def test_two_outcomes_with_the_same_name(self) -> None:
        with pytest.raises(ValidationError, match=r"distinct, but \['y'\] repeat"):
            result(outcomes=(outcome("y"), outcome("y")))

    def test_an_outcome_over_other_parameters(self) -> None:
        with pytest.raises(ValidationError, match=r"every outcome is analysed over the same"):
            result(outcomes=(outcome("y"), outcome("z", ("a", "b", "x"))))

    def test_an_outcome_over_the_same_parameters_in_another_order(self) -> None:
        with pytest.raises(ValidationError, match=r"same parameters"):
            result(outcomes=(outcome("y"), outcome("z", ("c", "b", "a"))))

    def test_no_outcome(self) -> None:
        with pytest.raises(ValidationError) as caught:
            result(outcomes=())

        assert caught.value.errors()[0]["loc"] == ("outcomes",)

    @pytest.mark.parametrize("bad", [1, 0, -5, 1.5, True])
    def test_a_sample_size_below_two_or_not_whole(self, bad: object) -> None:
        with pytest.raises(ValidationError):
            result(n_samples=bad)

    def test_a_negative_number_of_observations(self) -> None:
        with pytest.raises(ValidationError):
            result(n_observations=-1)

    def test_a_low_data_flag_that_is_not_a_boolean(self) -> None:
        with pytest.raises(ValidationError):
            result(is_low_data="no")


class TestNothingCanBeChanged:
    @pytest.mark.parametrize("field", ["space", "n_samples", "n_observations", "outcomes"])
    def test_no_field_can_be_assigned(self, field: str) -> None:
        with pytest.raises(ValidationError, match="frozen"):
            setattr(result(), field, getattr(result(), field))

    def test_the_outcomes_are_a_tuple(self) -> None:
        assert isinstance(result().outcomes, tuple)

    def test_a_record_inside_cannot_be_changed(self) -> None:
        with pytest.raises(ValidationError, match="frozen"):
            result().outcomes[0].variance = 9.0  # type: ignore[misc]

    def test_equal_results_are_equal_and_hash_alike(self) -> None:
        assert result() == result()
        assert hash(result()) == hash(result())

    def test_a_different_sample_size_makes_a_different_result(self) -> None:
        assert result(n_samples=2048) != result()
        assert hash(result(n_samples=2048)) != hash(result())


class TestJson:
    def test_it_writes_plain_json_data_and_reads_it_back_exactly(self) -> None:
        original = result(outcomes=(outcome("y"), outcome("z")))

        restored = ParameterImportanceResult.fromDict(
            json.loads(json.dumps(original.toDict()))
        )

        assert restored == original

    def test_the_indices_are_written_as_plain_dictionaries(self) -> None:
        dumped = result().toDict()

        outcomes = dumped["outcomes"]
        assert isinstance(outcomes, list)
        assert type(outcomes[0]["first_order"]) is dict  # type: ignore[index, call-overload]

    def test_floats_that_do_not_print_short_survive_the_round_trip(self) -> None:
        awkward = OutcomeImportance(
            outcome="y",
            variance=1 / 3,
            first_order={"a": 0.1 + 0.2, "b": -1e-17},
            total_order={"a": 2 / 3, "b": 1.0000000000000002},
        )
        original = result(outcomes=(awkward,))

        restored = ParameterImportanceResult.fromDict(
            json.loads(json.dumps(original.toDict()))
        )

        assert restored == original

    def test_an_outcome_with_no_variance_survives_the_round_trip(self) -> None:
        flat = OutcomeImportance(
            outcome="y",
            variance=0.0,
            first_order={"a": None},
            total_order={"a": None},
        )
        original = result(outcomes=(flat,))

        restored = ParameterImportanceResult.fromDict(
            json.loads(json.dumps(original.toDict()))
        )

        assert restored == original
        assert restored.outcomes[0].first_order["a"] is None

    def test_a_stored_result_whose_outcomes_were_made_to_disagree_does_not_load(self) -> None:
        data = result(outcomes=(outcome("y"), outcome("z"))).toDict()
        data["outcomes"][1]["outcome"] = "y"  # type: ignore[index, call-overload]

        with pytest.raises(ValidationError, match="distinct"):
            ParameterImportanceResult.fromDict(data)

    def test_a_stored_result_with_an_index_that_does_not_match_the_variance_does_not_load(
        self,
    ) -> None:
        data = result().toDict()
        data["outcomes"][0]["variance"] = 0.0  # type: ignore[index, call-overload]

        with pytest.raises(ValidationError, match="None if it does not"):
            ParameterImportanceResult.fromDict(data)
