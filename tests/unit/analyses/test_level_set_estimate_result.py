"""Unit tests for `LevelSetEstimateResult` (roadmap task P7-04, specification 5.10, FR20).

What is tested: that a result is checked when it is built (every label must follow from the
band and the latent level, every band from the mean, the standard deviation and the band
width, the counts from the labels, the boundary from the candidates), that nothing in it can be
changed, and that it survives a JSON round trip exactly, and refuses to load when what was
stored says otherwise.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from planexs.analyses.LevelSetEstimateResult import LevelSetEstimateResult
from planexs.analyses.LevelSetPoint import LevelSetPoint

BAND = 1.0
LEVEL = 0.5


def candidate(
    x: float, mean: float, std: float, *, band: float = BAND, level: float = LEVEL
) -> LevelSetPoint:
    """A candidate with the band and the label that its mean and std give, worked out here.

    The comparisons are written out and do not call `levelSetLabel`, so that the code under
    test is not used to make its own expectations.
    """
    lower, upper = mean - band * std, mean + band * std
    if lower > level:
        label = "above"
    elif upper < level:
        label = "below"
    else:
        label = "uncertain"
    return LevelSetPoint(
        parameters={"x": x}, mean=mean, std=std, lower=lower, upper=upper, label=label
    )


#: Five candidates with a band half-width of `std`: below, below, uncertain, uncertain, above.
POINTS = (
    candidate(0.0, 0.0, 0.1),
    candidate(0.25, 0.25, 0.1),
    candidate(0.5, 0.5, 0.1),
    candidate(0.6, 0.6, 0.2),
    candidate(1.0, 1.0, 0.1),
)


def result(**overrides: Any) -> LevelSetEstimateResult:
    """A valid result over `POINTS`, with the three nearest to the level as the boundary."""
    fields: dict[str, Any] = {
        "analysis": "level_set_estimate_v1",
        "history_version": 4,
        "outcome": "y",
        "level": LEVEL,
        "latent_level": LEVEL,
        "space": "latent",
        "band_width": BAND,
        "candidate_source": "sample",
        "n_above": 1,
        "n_below": 2,
        "n_uncertain": 2,
        "candidates": POINTS,
        "boundary": (POINTS[2], POINTS[3], POINTS[1]),
    }
    fields.update(overrides)
    return LevelSetEstimateResult(**fields)


class TestAValidResult:
    def test_it_holds_what_it_was_given(self) -> None:
        built = result()

        assert built.analysis == "level_set_estimate_v1"
        assert built.history_version == 4
        assert built.outcome == "y"
        assert (built.level, built.latent_level, built.space) == (0.5, 0.5, "latent")
        assert built.candidates == POINTS

    def test_the_number_of_candidates_is_how_many_were_classified(self) -> None:
        assert result().n_candidates == 5

    def test_the_uncertain_fraction_is_their_share(self) -> None:
        assert result().fraction_uncertain == pytest.approx(2 / 5)

    def test_it_is_a_result_that_names_the_space_of_its_numbers(self) -> None:
        # Specification 3.11: a prediction says what it describes.
        assert result(space="latent").space == "latent"
        with pytest.raises(ValidationError):
            result(space="probability")

    def test_the_labels_are_judged_against_the_latent_level_and_not_the_level_of_the_goal(
        self,
    ) -> None:
        # A classifier: the goal's level is a probability, 0.5, and the band is on the latent
        # scale, where the same level is the threshold 0.0. The means below are around 0.
        points = (
            candidate(0.1, -1.0, 0.1, level=0.0),  # below: the band ends at -0.9
            candidate(0.4, 0.0, 0.1, level=0.0),  # uncertain: the band holds 0
            candidate(0.9, 1.2, 0.1, level=0.0),  # above: the band starts at 1.1
        )

        built = result(
            level=0.5,
            latent_level=0.0,
            candidates=points,
            boundary=(points[1], points[0], points[2]),
            n_above=1,
            n_below=1,
            n_uncertain=1,
        )

        assert (built.level, built.latent_level) == (0.5, 0.0)
        assert [p.label for p in built.candidates] == ["below", "uncertain", "above"]

    def test_the_same_points_are_refused_when_judged_against_the_wrong_level(self) -> None:
        # The labels above follow from the latent level 0.0. Against the level 0.5 of the goal
        # the middle candidate is below, so a result that says latent_level = 0.5 cannot hold
        # them: the check uses the latent level and nothing else.
        points = (
            candidate(0.1, -1.0, 0.1, level=0.0),
            candidate(0.4, 0.0, 0.1, level=0.0),
            candidate(0.9, 1.2, 0.1, level=0.0),
        )

        with pytest.raises(ValidationError, match=r"label of candidate 1 is 'uncertain'"):
            result(
                level=0.5,
                latent_level=0.5,
                candidates=points,
                boundary=(points[1],),
                n_above=1,
                n_below=1,
                n_uncertain=1,
            )


class TestWhatItRefuses:
    def test_a_label_that_does_not_follow_from_the_band(self) -> None:
        wrong = POINTS[0].model_copy(update={"label": "above"})

        with pytest.raises(ValidationError, match=r"label of candidate 0 is 'above'"):
            result(
                candidates=(wrong, *POINTS[1:]), boundary=(POINTS[2],), n_above=2, n_below=1
            )

    def test_a_band_that_is_not_the_one_the_mean_std_and_width_give(self) -> None:
        wrong = POINTS[2].model_copy(update={"lower": 0.35, "upper": 0.65})

        with pytest.raises(ValidationError, match=r"band of candidate 2"):
            result(candidates=(*POINTS[:2], wrong, *POINTS[3:]), boundary=(POINTS[1],))

    def test_a_band_width_that_does_not_give_the_stored_bands(self) -> None:
        with pytest.raises(ValidationError, match=r"band_width"):
            result(band_width=2.0)

    def test_counts_that_do_not_match_the_labels(self) -> None:
        with pytest.raises(ValidationError, match=r"counts n_above, n_below and n_uncertain"):
            result(n_above=2, n_uncertain=1)

    def test_a_boundary_with_more_points_than_there_are_candidates(self) -> None:
        with pytest.raises(ValidationError, match=r"more than the 5 candidates"):
            result(boundary=(*POINTS, POINTS[0]))

    def test_a_boundary_out_of_the_order_of_the_distance_to_the_level(self) -> None:
        with pytest.raises(ValidationError, match=r"nearest first"):
            result(boundary=(POINTS[1], POINTS[2]))

    def test_a_boundary_point_that_is_not_a_candidate(self) -> None:
        stranger = candidate(0.55, 0.5, 0.1)  # valid, but not one of POINTS

        with pytest.raises(
            ValidationError, match=r"Boundary point 0 is not one of the candidates"
        ):
            result(boundary=(stranger,))

    def test_no_candidates(self) -> None:
        with pytest.raises(ValidationError) as caught:
            result(candidates=(), n_above=0, n_below=0, n_uncertain=0)

        assert caught.value.errors()[0]["loc"] == ("candidates",)

    def test_no_boundary(self) -> None:
        with pytest.raises(ValidationError) as caught:
            result(boundary=())

        assert caught.value.errors()[0]["loc"] == ("boundary",)

    def test_a_negative_band_width(self) -> None:
        with pytest.raises(ValidationError):
            result(band_width=-1.0)

    def test_a_candidate_source_that_is_not_a_sample_or_a_grid(self) -> None:
        with pytest.raises(ValidationError):
            result(candidate_source="observed")

    @pytest.mark.parametrize("field", ["n_above", "n_below", "n_uncertain"])
    def test_a_count_that_is_negative_or_not_whole(self, field: str) -> None:
        with pytest.raises(ValidationError):
            result(**{field: -1})
        with pytest.raises(ValidationError):
            result(**{field: 1.5})

    def test_an_outcome_that_is_not_a_string(self) -> None:
        with pytest.raises(ValidationError):
            result(outcome=3)

    @pytest.mark.parametrize("field", ["level", "latent_level"])
    def test_a_level_that_is_not_finite(self, field: str) -> None:
        with pytest.raises(ValidationError):
            result(**{field: float("nan")})


class TestNothingCanBeChanged:
    @pytest.mark.parametrize(
        "field", ["outcome", "level", "n_above", "candidates", "boundary"]
    )
    def test_no_field_can_be_assigned(self, field: str) -> None:
        with pytest.raises(ValidationError, match="frozen"):
            setattr(result(), field, getattr(result(), field))

    def test_the_candidates_are_a_tuple_so_they_cannot_be_appended_to(self) -> None:
        assert isinstance(result().candidates, tuple)
        assert isinstance(result().boundary, tuple)

    def test_a_point_inside_cannot_be_changed(self) -> None:
        with pytest.raises(ValidationError, match="frozen"):
            result().candidates[0].mean = 9.0  # type: ignore[misc]

    def test_equal_results_are_equal_and_hash_alike(self) -> None:
        assert result() == result()
        assert hash(result()) == hash(result())

    def test_a_different_history_version_is_a_different_result(self) -> None:
        assert result(history_version=5) != result()
        assert hash(result(history_version=5)) != hash(result())


class TestJson:
    def test_it_writes_plain_json_data_and_reads_it_back_exactly(self) -> None:
        original = result()

        restored = LevelSetEstimateResult.fromDict(json.loads(json.dumps(original.toDict())))

        assert restored == original

    def test_the_parameterizations_are_written_as_plain_dictionaries(self) -> None:
        dumped = result().toDict()

        candidates = dumped["candidates"]
        assert isinstance(candidates, list)
        assert type(candidates[0]["parameters"]) is dict  # type: ignore[index, call-overload]

    def test_floats_that_do_not_print_short_survive_the_round_trip(self) -> None:
        awkward = candidate(0.1 + 0.2, 0.1 + 0.2, 1 / 3)
        original = result(
            candidates=(awkward,),
            boundary=(awkward,),
            n_above=0,
            n_below=0,
            n_uncertain=1,
        )

        restored = LevelSetEstimateResult.fromDict(json.loads(json.dumps(original.toDict())))

        assert restored == original

    def test_a_stored_result_whose_label_was_changed_does_not_load(self) -> None:
        data = result().toDict()
        data["candidates"][0]["label"] = "above"  # type: ignore[index, call-overload]

        with pytest.raises(ValidationError, match="label of candidate 0"):
            LevelSetEstimateResult.fromDict(data)

    def test_a_stored_result_whose_counts_were_changed_does_not_load(self) -> None:
        data = result().toDict()
        data["n_uncertain"] = 4

        with pytest.raises(ValidationError, match="counts"):
            LevelSetEstimateResult.fromDict(data)
