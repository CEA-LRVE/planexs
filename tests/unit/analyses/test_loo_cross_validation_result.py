"""Unit tests for the leave-one-out result and its coverage rule (roadmap task P7-07).

What is tested: the coverage of hand-chosen residuals, what a result refuses when it is built
or loaded, that it is immutable, and that it round trips through JSON.
"""

from __future__ import annotations

import json
from statistics import NormalDist
from typing import Any

import pytest
from loo_fakes import evenly, fitSurrogate, makeHistory, makeProblem, runLoo
from pydantic import ValidationError

from planexs.analyses.AnalysisResult import AnalysisResult
from planexs.analyses.HeldOutPoint import HeldOutPoint
from planexs.analyses.LooCrossValidationResult import LooCrossValidationResult
from planexs.analyses.OutcomeCrossValidation import OutcomeCrossValidation
from planexs.core.ConfigError import ConfigError

#: Half-widths of central normal intervals, from tables: they do not come from the code.
HALF_WIDTH_50 = 0.6744897501960817
HALF_WIDTH_95 = 1.959963984540054


def point(residual: float, trial_id: int = 0) -> HeldOutPoint:
    """A held-out point with the given standardized residual."""
    return HeldOutPoint(
        trial_id=trial_id, observed=residual, mean=0.0, std=1.0, standardized_residual=residual
    )


def record(outcome: str = "y", coverage: tuple[float, ...] = (0.5,)) -> OutcomeCrossValidation:
    """Two points, one inside the 50 percent interval and one outside it."""
    return OutcomeCrossValidation(
        outcome=outcome, points=(point(0.1, 0), point(-3.0, 1)), coverage=coverage
    )


def fields(**changed: Any) -> dict[str, Any]:
    """The fields of a consistent result, with some replaced."""
    return {
        "analysis": "loo_cross_validation_v1",
        "history_version": 3,
        "space": "response",
        "includes_observation_noise": True,
        "n_observations": 2,
        "is_low_data": True,
        "coverage_levels": (0.5,),
        "outcomes": (record(),),
        **changed,
    }


class TestEmpiricalCoverage:
    @pytest.mark.parametrize(
        ("level", "half_width"), [(0.5, HALF_WIDTH_50), (0.95, HALF_WIDTH_95)]
    )
    def test_a_point_counts_when_its_residual_is_inside_the_central_interval(
        self, level: float, half_width: float
    ) -> None:
        inside = [point(0.999 * half_width), point(-0.999 * half_width)]
        outside = [point(1.001 * half_width), point(-1.001 * half_width)]

        assert OutcomeCrossValidation.empiricalCoverage(inside, level) == 1.0
        assert OutcomeCrossValidation.empiricalCoverage(outside, level) == 0.0
        assert OutcomeCrossValidation.empiricalCoverage(inside + outside, level) == 0.5

    def test_the_ends_of_the_interval_are_inside(self) -> None:
        end = -NormalDist().inv_cdf(0.25)

        assert OutcomeCrossValidation.empiricalCoverage([point(end), point(-end)], 0.5) == 1.0

    def test_a_level_next_to_one_is_computed(self) -> None:
        # (1 + level) / 2 rounds to 1.0 there, whose quantile does not exist.
        level = 0.9999999999999999

        coverage = OutcomeCrossValidation.empiricalCoverage([point(8.0), point(9.0)], level)

        assert coverage == 0.5


class TestAResult:
    def test_a_consistent_one_is_built(self) -> None:
        result = LooCrossValidationResult(**fields())

        assert isinstance(result, AnalysisResult)
        assert result.forOutcome("y").coverage == (0.5,)

    def test_an_outcome_it_does_not_hold(self) -> None:
        with pytest.raises(ConfigError, match=r"no outcome 'z'; it holds \['y'\]"):
            LooCrossValidationResult(**fields()).forOutcome("z")

    @pytest.mark.parametrize(
        ("changed", "message"),
        [
            ({"outcomes": (record(coverage=(1.0,)),)}, "reports the coverage"),
            ({"outcomes": (record(coverage=(0.5, 0.5)),)}, "reports the coverage"),
            ({"coverage_levels": (0.5, 0.5)}, "levels must be distinct"),
            ({"outcomes": (record(), record())}, "outcomes of a result must be distinct"),
            ({"n_observations": 3}, "holds out the trials"),
            (
                {
                    "outcomes": (
                        record(),
                        OutcomeCrossValidation(
                            outcome="z",
                            points=(point(0.1, 0), point(-3.0, 7)),
                            coverage=(0.5,),
                        ),
                    )
                },
                "holds out the trials",
            ),
            (
                {
                    "outcomes": (
                        OutcomeCrossValidation(
                            outcome="y",
                            points=(point(0.1, 0), point(-3.0, 0)),
                            coverage=(0.5,),
                        ),
                    )
                },
                "held out once",
            ),
            ({"coverage_levels": (1.0,)}, "less than 1"),
            ({"coverage_levels": (0.0,)}, "greater than 0"),
            ({"coverage_levels": ()}, "at least 1"),
            ({"outcomes": ()}, "at least 1"),
            ({"space": "latent"}, "response"),
            ({"includes_observation_noise": False}, "True"),
        ],
        ids=[
            "another coverage",
            "too many coverages",
            "a level twice",
            "an outcome twice",
            "a point short",
            "other trials",
            "a trial twice",
            "level one",
            "level zero",
            "no level",
            "no outcome",
            "latent space",
            "without noise",
        ],
    )
    def test_an_inconsistent_one_is_refused(
        self, changed: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            LooCrossValidationResult(**fields(**changed))

    @pytest.mark.parametrize("value", [float("nan"), float("inf")])
    def test_a_number_that_is_not_finite_is_refused(self, value: float) -> None:
        with pytest.raises(ValidationError, match="finite"):
            point(value)

    def test_a_negative_standard_deviation_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="std"):
            HeldOutPoint(
                trial_id=0, observed=0.0, mean=0.0, std=-1.0, standardized_residual=0.0
            )

    def test_it_is_frozen_through_and_through(self) -> None:
        result = LooCrossValidationResult(**fields())

        with pytest.raises(ValidationError):
            result.n_observations = 5  # type: ignore[misc]
        with pytest.raises(ValidationError):
            result.outcomes[0].coverage = (1.0,)  # type: ignore[misc]
        with pytest.raises(ValidationError):
            result.outcomes[0].points[0].mean = 1.0  # type: ignore[misc]
        assert hash(result) == hash(LooCrossValidationResult(**fields()))


class TestRoundTrip:
    def test_a_computed_result_loads_back_from_json_as_it_was(self) -> None:
        problem = makeProblem("y", "z")
        trials = makeHistory(problem, evenly(12))
        result = runLoo(
            problem, trials, fitSurrogate(problem, trials), coverage_levels=[0.2, 0.9]
        )

        written = json.dumps(result.toDict())
        loaded = LooCrossValidationResult.model_validate(json.loads(written))

        assert loaded == result

    def test_a_stored_result_whose_residual_was_changed_does_not_load(self) -> None:
        stored = json.loads(json.dumps(LooCrossValidationResult(**fields()).toDict()))
        stored["outcomes"][0]["points"][0]["standardized_residual"] = 5.0

        with pytest.raises(ValidationError, match="reports the coverage"):
            LooCrossValidationResult.model_validate(stored)
