"""The result of the best-point analyses (roadmap task P7-02, specification 5.10, 3.11)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from pydantic import ValidationError

from planexs.analyses.AnalysisResult import AnalysisResult
from planexs.analyses.BestPointResult import BestPointResult


def observedResult(**changes: Any) -> BestPointResult:
    """A complete observed answer: trial 3 measured 5.0, and trial 4 tied with it."""
    fields: dict[str, Any] = {
        "analysis": "best_observed_v1",
        "history_version": 6,
        "source": "observed",
        "n_completed": 4,
        "n_feasible": 3,
        "trial_id": 3,
        "tied_trial_ids": (3, 4),
        "parameters": {"x0": 0.25, "n": 2, "kind": "A", "on": True},
        "values": {"yield": 5.0, "qps": 120.0},
    }
    fields.update(changes)
    return BestPointResult(**fields)


def predictedResult(**changes: Any) -> BestPointResult:
    """A complete posterior-mean answer that is a candidate and no trial."""
    fields: dict[str, Any] = {
        "analysis": "best_posterior_mean_v1",
        "history_version": 6,
        "source": "posterior_mean",
        "n_completed": 4,
        "n_feasible": 4,
        "parameters": {"x0": 0.3},
        "values": {"yield": 0.5},
        "std": {"yield": 0.1},
    }
    fields.update(changes)
    return BestPointResult(**fields)


def emptyResult(**changes: Any) -> BestPointResult:
    """An answer with no best point."""
    fields: dict[str, Any] = {
        "analysis": "best_observed_v1",
        "history_version": 0,
        "source": "observed",
        "n_completed": 0,
        "n_feasible": 0,
    }
    fields.update(changes)
    return BestPointResult(**fields)


class TestWhatAResultIs:
    """A result is an `AnalysisResult` that names its analysis and the history it is for."""

    def test_it_is_an_analysis_result(self) -> None:
        assert isinstance(observedResult(), AnalysisResult)

    def test_it_names_the_analysis_and_the_version_of_the_history(self) -> None:
        result = observedResult()
        assert result.analysis == "best_observed_v1"
        assert result.history_version == 6

    def test_the_fields_of_a_complete_answer_are_kept(self) -> None:
        result = observedResult()
        assert result.source == "observed"
        assert (result.n_completed, result.n_feasible) == (4, 3)
        assert result.trial_id == 3
        assert result.tied_trial_ids == (3, 4)
        assert result.parameters == {"x0": 0.25, "n": 2, "kind": "A", "on": True}
        assert result.values == {"yield": 5.0, "qps": 120.0}
        assert result.std is None

    def test_a_candidate_has_no_trial_and_a_standard_deviation(self) -> None:
        result = predictedResult()
        assert result.trial_id is None
        assert result.tied_trial_ids == ()
        assert result.std == {"yield": 0.1}

    def test_an_empty_answer_has_only_the_counts(self) -> None:
        result = emptyResult(n_completed=2)
        assert result.parameters is None
        assert result.values is None
        assert result.std is None
        assert result.trial_id is None
        assert result.tied_trial_ids == ()
        assert result.n_completed == 2

    def test_the_source_is_one_of_the_two(self) -> None:
        with pytest.raises(ValidationError, match="source"):
            emptyResult(source="guessed")

    def test_the_parameter_types_survive(self) -> None:
        parameters = observedResult().parameters
        assert parameters is not None
        assert type(parameters["n"]) is int
        assert type(parameters["x0"]) is float
        assert type(parameters["on"]) is bool
        assert type(parameters["kind"]) is str


class TestCounts:
    """The counts are whole numbers from zero, and the feasible ones are some of the
    completed ones.
    """

    @pytest.mark.parametrize("field", ["n_completed", "n_feasible"])
    def test_a_negative_count_is_refused(self, field: str) -> None:
        with pytest.raises(ValidationError, match=field):
            emptyResult(**{field: -1})

    @pytest.mark.parametrize("field", ["n_completed", "n_feasible", "trial_id"])
    def test_a_count_that_is_not_a_whole_number_is_refused(self, field: str) -> None:
        with pytest.raises(ValidationError, match=field):
            observedResult(**{field: 1.5})

    def test_the_feasible_trials_cannot_outnumber_the_completed_ones(self) -> None:
        with pytest.raises(ValidationError, match="n_feasible is 5, more than n_completed"):
            emptyResult(n_completed=4, n_feasible=5)


class TestTheAnswerIsOnePoint:
    """The pieces of an answer describe one point or none."""

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("values", {"yield": 1.0}),
            ("std", {"yield": 1.0}),
            ("trial_id", 0),
            ("tied_trial_ids", (0,)),
        ],
    )
    def test_a_piece_of_a_point_without_parameters_is_refused(
        self, field: str, value: Any
    ) -> None:
        with pytest.raises(ValidationError, match=f"There is no best point.*{field}"):
            emptyResult(**{field: value})

    def test_parameters_without_values_are_refused(self) -> None:
        with pytest.raises(ValidationError, match="values is None, but there is a best point"):
            observedResult(values=None)

    def test_the_answer_must_be_one_of_the_tied_trials(self) -> None:
        with pytest.raises(ValidationError, match=r"trial_id 3 is not in tied_trial_ids"):
            observedResult(trial_id=3, tied_trial_ids=(4, 5))

    @pytest.mark.parametrize("tied", [(4, 3), (3, 3, 4)])
    def test_the_tied_trials_are_ascending_without_repeats(
        self, tied: tuple[int, ...]
    ) -> None:
        with pytest.raises(ValidationError, match="ascending order with no repeats"):
            observedResult(tied_trial_ids=tied)

    def test_a_measured_value_has_no_standard_deviation(self) -> None:
        with pytest.raises(ValidationError, match="std is given for observed values"):
            observedResult(std={"yield": 0.1, "qps": 0.1})

    def test_the_standard_deviations_cover_the_outcomes_of_the_values(self) -> None:
        with pytest.raises(ValidationError, match="std has the outcomes"):
            predictedResult(std={"qps": 0.1})

    def test_a_tie_among_candidates_only_is_allowed(self) -> None:
        assert predictedResult(tied_trial_ids=()).tied_trial_ids == ()


class TestNumbersAreFinite:
    """JSON has no nan or infinity, so a result never holds one."""

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    @pytest.mark.parametrize("field", ["values", "std"])
    def test_a_value_that_is_not_finite_is_refused(self, field: str, bad: float) -> None:
        with pytest.raises(ValidationError):
            predictedResult(**{field: {"yield": bad}})


class TestImmutability:
    """A result is frozen and so are the mappings it holds."""

    def test_a_field_cannot_be_assigned(self) -> None:
        result = observedResult()
        with pytest.raises(ValidationError, match="frozen"):
            result.trial_id = 9  # type: ignore[misc]

    @pytest.mark.parametrize("field", ["parameters", "values"])
    def test_a_mapping_cannot_be_changed(self, field: str) -> None:
        mapping = getattr(observedResult(), field)
        with pytest.raises(TypeError):
            mapping["x0"] = 9.0

    def test_the_std_mapping_cannot_be_changed(self) -> None:
        std = predictedResult().std
        assert std is not None
        with pytest.raises(TypeError):
            std["yield"] = 9.0  # type: ignore[index]

    def test_the_result_does_not_follow_the_dictionary_it_was_built_from(self) -> None:
        values = {"yield": 1.0}
        result = predictedResult(values=values, std={"yield": 0.1})
        values["yield"] = 99.0
        assert result.values == {"yield": 1.0}

    def test_an_unknown_field_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="extra_field"):
            observedResult(extra_field=1)

    def test_a_list_given_for_the_tied_trials_is_stored_as_a_tuple(self) -> None:
        assert observedResult(tied_trial_ids=[3, 4]).tied_trial_ids == (3, 4)


class TestEqualityAndHash:
    """A result is compared by value and can be hashed."""

    def test_equal_results_are_equal_and_hash_alike(self) -> None:
        a, b = observedResult(), observedResult()
        assert a == b
        assert hash(a) == hash(b)

    def test_results_of_other_values_differ(self) -> None:
        assert observedResult() != observedResult(values={"yield": 6.0, "qps": 120.0})
        assert predictedResult() != predictedResult(std={"yield": 0.2})

    def test_the_order_of_the_items_of_a_mapping_does_not_matter(self) -> None:
        a = observedResult(values={"yield": 5.0, "qps": 120.0})
        b = observedResult(values={"qps": 120.0, "yield": 5.0})
        assert a == b
        assert hash(a) == hash(b)

    def test_every_kind_of_answer_can_be_hashed(self) -> None:
        assert {hash(observedResult()), hash(predictedResult()), hash(emptyResult())}


class TestSerialization:
    """A result is data: `toDict` gives JSON, and `fromDict` gives the same result back."""

    @pytest.mark.parametrize("make", [observedResult, predictedResult, emptyResult])
    def test_the_round_trip_is_exact(self, make: Any) -> None:
        result = make()
        data = result.toDict()
        assert BestPointResult.fromDict(data) == result
        assert BestPointResult.fromDict(json.loads(json.dumps(data))) == result

    def test_the_dictionary_holds_only_plain_data(self) -> None:
        data = observedResult().toDict()
        assert data["tied_trial_ids"] == [3, 4]
        assert data["parameters"] == {"x0": 0.25, "n": 2, "kind": "A", "on": True}
        assert type(data["parameters"]) is dict
        assert data["std"] is None
        json.dumps(data)

    def test_the_parameter_types_survive_the_json_round_trip(self) -> None:
        loaded = BestPointResult.fromDict(json.loads(json.dumps(observedResult().toDict())))
        parameters = loaded.parameters
        assert parameters is not None
        assert [type(parameters[k]) for k in ("x0", "n", "on", "kind")] == [
            float,
            int,
            bool,
            str,
        ]

    def test_data_that_is_not_a_result_is_refused_with_the_field(self) -> None:
        data = observedResult().toDict()
        data["n_completed"] = "many"
        with pytest.raises(ValidationError, match="n_completed"):
            BestPointResult.fromDict(data)
