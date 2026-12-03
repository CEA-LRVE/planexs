"""Unit tests for the `level_set_estimate_v1` analysis (roadmap task P7-04, spec 5.10, FR20).

What is tested: the registration and the tags; the labels and the band, worked out by hand on a
model whose mean and standard deviation are known functions; the boundary; the two sources of
candidates; the latent and the response space; what the analysis refuses and when it asks for
the surrogate; reproducibility; and, for the done-when boxes of the card, the real exact GP on
a one-dimensional function with a known crossing and the real classifier on a half-plane.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import pytest
import torch
from best_point_fakes import FunctionModel, makeProblem, makeSurrogate
from best_point_fakes import makeState as makeOptimizeState
from level_set_fakes import (
    ProfileModel,
    buildEstimate,
    line,
    makeLevelGoal,
    makeLevelState,
    makeLine,
    makePlane,
    makeProfileSurrogate,
    providerOf,
    rising,
)
from torch.distributions import Normal

from planexs import Integer, LinearConstraint, SearchSpace
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.LevelSetEstimate import LevelSetEstimate
from planexs.analyses.LevelSetEstimateResult import LevelSetEstimateResult
from planexs.core.ConfigError import ConfigError
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.domain.Outcome import Outcome
from planexs.domain.ParameterizationError import ParameterizationError
from planexs.domain.Problem import Problem

#: The grid of the hand-worked tests: seven points on the line, the model's mean being `x`.
GRID = line(0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0)


def run(
    *,
    std: float = 0.1,
    problem: Problem | None = None,
    level: float = 0.5,
    **fields: Any,
) -> LevelSetEstimateResult:
    """The analysis over the rising model on the line, at `level`, with the given settings."""
    bound = makeLine() if problem is None else problem
    goal = makeLevelGoal("y", level)
    surrogate = makeProfileSurrogate(bound, rising(std))
    estimate = buildEstimate(bound, goal, **fields)
    return estimate.compute(makeLevelState(bound, goal), providerOf(surrogate))


def labels(result: LevelSetEstimateResult) -> list[str]:
    """The labels of the candidates, in order."""
    return [point.label for point in result.candidates]


def xs(points: Any) -> list[float]:
    """The `x` of each point of a result."""
    return [point.parameters["x"] for point in points]


class TestRegistration:
    def test_the_entry_holds_the_name_the_schema_and_the_tags(self) -> None:
        entry = analysisRegistry().lookup("level_set_estimate_v1")

        assert entry.name == "level_set_estimate_v1"
        assert entry.needs == {"goal:level_set", "posterior:marginal_normal"}
        assert entry.supports == frozenset()

    def test_the_description_is_one_line(self) -> None:
        description = analysisRegistry().lookup("level_set_estimate_v1").description

        assert description and "\n" not in description

    def test_the_builder_makes_the_analysis_a_study_asks_for(self) -> None:
        analysis = buildEstimate(n_candidates=8)

        assert isinstance(analysis, LevelSetEstimate)
        assert analysis.config.n_candidates == 8
        assert analysis.label == "analysis 'level_set_estimate_v1'"

    def test_importing_the_package_in_a_fresh_interpreter_registers_it(self) -> None:
        # The population rule (specification 5.12).
        program = (
            "import planexs.analyses\n"
            "from planexs.analyses.analysisRegistry import analysisRegistry\n"
            "print('level_set_estimate_v1' in analysisRegistry())\n"
        )

        result = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, check=False
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "True"


class TestTheLabels:
    """A candidate is above when its whole band is above the level, below when its whole band
    is below it, uncertain when the band holds it: worked out here by hand, for a model whose
    mean is `x` and whose standard deviation is 0.1, so that the band is `x +- 0.196`.
    """

    def test_each_candidate_of_the_hand_worked_grid(self) -> None:
        result = run(grid=GRID)

        # x = 0.0: band [-0.196, 0.196] below 0.5. x = 0.2: [0.004, 0.396] below.
        # x = 0.4: [0.204, 0.596] holds 0.5. x = 0.5, 0.6: hold it.
        # x = 0.8: [0.604, 0.996] above. x = 1.0: above.
        assert labels(result) == [
            "below",
            "below",
            "uncertain",
            "uncertain",
            "uncertain",
            "above",
            "above",
        ]
        assert (result.n_above, result.n_below, result.n_uncertain) == (2, 2, 3)

    def test_labels_follow_the_band_for_every_candidate_of_a_sample(self) -> None:
        # Recomputed here with plain comparisons, from the mean and the std of the model.
        result = run(std=0.15, n_candidates=200)

        for point in result.candidates:
            lower = point.parameters["x"] - 1.96 * 0.15
            upper = point.parameters["x"] + 1.96 * 0.15
            if lower > 0.5:
                assert point.label == "above"
            elif upper < 0.5:
                assert point.label == "below"
            else:
                assert point.label == "uncertain"

    def test_a_candidate_whose_mean_is_the_level_with_no_spread_is_uncertain(self) -> None:
        # Strict comparisons: a band that is a single point at the level holds it.
        result = run(std=0.0, grid=line(0.3, 0.5, 0.7))

        assert labels(result) == ["below", "uncertain", "above"]

    def test_with_no_band_a_candidate_is_decided_by_its_mean_alone(self) -> None:
        result = run(std=0.4, band_width=0.0, grid=GRID)

        assert labels(result) == [
            "below",
            "below",
            "below",
            "uncertain",
            "above",
            "above",
            "above",
        ]

    def test_a_wider_band_never_decides_more_candidates(self) -> None:
        uncertain = [
            run(band_width=width, grid=GRID).n_uncertain
            for width in (0.0, 1.0, 1.96, 3.0, 10.0)
        ]

        assert uncertain == sorted(uncertain)
        assert uncertain[0] < uncertain[-1]
        assert uncertain[-1] == 7  # a band of 10 std holds the level at every candidate

    def test_a_candidate_that_the_model_is_sure_about_is_decided_where_a_vague_one_is_not(
        self,
    ) -> None:
        # The standard deviation grows with x: sure at small x, vague at large x.
        problem = makeLine()
        goal = makeLevelGoal("y", 0.5)
        model = ProfileModel(lambda X: X[..., 0], lambda X: 0.05 + 0.5 * X[..., 0])
        result = buildEstimate(problem, goal, grid=line(0.1, 0.9)).compute(
            makeLevelState(problem, goal), providerOf(makeProfileSurrogate(problem, model))
        )

        # x = 0.1: std 0.1, band [-0.096, 0.296]: below. x = 0.9: std 0.5, band [-0.08, 1.88].
        assert labels(result) == ["below", "uncertain"]

    @pytest.mark.parametrize(
        ("level", "expected"),
        [
            (0.3, ["below", "uncertain", "uncertain", "above", "above", "above", "above"]),
            (0.7, ["below", "below", "below", "below", "uncertain", "uncertain", "above"]),
            (-1.0, ["above"] * 7),
            (2.0, ["below"] * 7),
        ],
    )
    def test_the_level_decides_which_side_each_candidate_is_on(
        self, level: float, expected: list[str]
    ) -> None:
        assert labels(run(level=level, grid=GRID)) == expected


class TestTheBand:
    def test_the_mean_the_std_and_the_band_are_those_of_the_model(self) -> None:
        result = run(std=0.1, band_width=2.0, grid=GRID)

        for point in result.candidates:
            x = point.parameters["x"]
            assert point.mean == pytest.approx(x)
            assert point.std == pytest.approx(0.1)
            assert point.lower == pytest.approx(x - 0.2)
            assert point.upper == pytest.approx(x + 0.2)

    def test_the_band_width_is_in_the_result(self) -> None:
        assert run(band_width=2.5, grid=GRID).band_width == 2.5

    def test_no_band_collapses_to_the_mean(self) -> None:
        for point in run(band_width=0.0, grid=GRID).candidates:
            assert point.lower == point.mean == point.upper

    def test_the_std_is_the_one_of_the_latent_function_with_no_observation_noise(self) -> None:
        # The fake model gives a different value with observation noise: it must not be asked.
        problem = makeLine()
        asked: list[bool] = []

        class Noisy(ProfileModel):
            def posterior(
                self,
                X: Any,
                output_indices: Any = None,
                observation_noise: Any = False,
                posterior_transform: Any = None,
            ) -> Any:
                asked.append(bool(observation_noise))
                return super().posterior(
                    X, output_indices, observation_noise, posterior_transform
                )

        goal = makeLevelGoal("y", 0.5)
        surrogate = makeProfileSurrogate(problem, Noisy(lambda X: X[..., 0]))

        buildEstimate(problem, goal, grid=GRID).compute(
            makeLevelState(problem, goal), providerOf(surrogate)
        )

        assert asked == [False]


class TestTheBoundary:
    def test_it_is_the_candidates_nearest_to_the_level_nearest_first(self) -> None:
        result = run(grid=GRID, n_boundary_points=3)

        assert xs(result.boundary) == [0.5, 0.4, 0.6]  # a tie of 0.4 and 0.6 goes to 0.4

    def test_a_tie_goes_to_the_candidate_that_came_first(self) -> None:
        # 0.4 and 0.6 are as far from 0.5 as each other, and which is listed first wins.
        first = run(grid=line(0.6, 0.4, 0.5), n_boundary_points=3)
        second = run(grid=line(0.4, 0.6, 0.5), n_boundary_points=3)

        assert xs(first.boundary)[1:] == [0.6, 0.4]
        assert xs(second.boundary)[1:] == [0.4, 0.6]

    def test_it_has_the_number_of_points_the_configuration_asks_for(self) -> None:
        assert len(run(n_candidates=100, n_boundary_points=7).boundary) == 7

    def test_it_has_all_the_candidates_when_there_are_fewer_than_asked_for(self) -> None:
        result = run(grid=line(0.2, 0.8), n_boundary_points=32)

        assert len(result.boundary) == 2

    def test_each_point_of_it_is_a_candidate_with_its_label(self) -> None:
        result = run(n_candidates=100, n_boundary_points=10)

        for point in result.boundary:
            assert point in result.candidates

    def test_the_distances_to_the_level_never_decrease(self) -> None:
        result = run(n_candidates=200, n_boundary_points=20)

        distances = [abs(point.mean - result.latent_level) for point in result.boundary]
        assert distances == sorted(distances)

    def test_it_is_the_nearest_of_all_the_candidates_and_not_only_of_the_uncertain_ones(
        self,
    ) -> None:
        result = run(n_candidates=300, n_boundary_points=5)

        nearest = sorted(result.candidates, key=lambda point: abs(point.mean - 0.5))[:5]
        assert [p.parameters for p in result.boundary] == [p.parameters for p in nearest]

    def test_a_level_the_function_never_reaches_gives_the_nearest_points_none_uncertain(
        self,
    ) -> None:
        # The mean is `x`, in [0, 1]: the level 2.0 is never reached, so every candidate is
        # below it, and the boundary is the three that come nearest to it.
        result = run(std=0.01, level=2.0, grid=GRID, n_boundary_points=3)

        assert xs(result.boundary) == [1.0, 0.8, 0.6]
        assert (result.n_above, result.n_below, result.n_uncertain) == (0, 7, 0)
        assert {p.label for p in result.boundary} == {"below"}


class TestTheCandidates:
    def test_a_sample_has_the_size_that_the_configuration_asks_for(self) -> None:
        result = run(n_candidates=64)

        assert result.n_candidates == 64
        assert result.candidate_source == "sample"

    def test_a_sample_covers_the_search_space(self) -> None:
        values = xs(run(n_candidates=128).candidates)

        assert min(values) < 0.05 and max(values) > 0.95

    def test_a_sample_has_no_repeated_point(self) -> None:
        values = xs(run(n_candidates=128).candidates)

        assert len(set(values)) == len(values)

    def test_the_repeats_of_a_sample_in_a_space_of_few_points_are_removed(self) -> None:
        problem = Problem(
            search_space=SearchSpace([Integer("n", 0, 3)]),
            outcomes=[Outcome(name="y", type="continuous")],
        )
        goal = makeLevelGoal("y", 1.5)
        surrogate = makeProfileSurrogate(problem, ProfileModel(lambda X: 3.0 * X[..., 0], 0.2))

        result = buildEstimate(problem, goal, n_candidates=512).compute(
            makeLevelState(problem, goal), providerOf(surrogate)
        )

        # Four points exist, and 512 draws of them are classified four times, not 512.
        assert result.n_candidates == 4
        assert sorted(p.parameters["n"] for p in result.candidates) == [0, 1, 2, 3]

    def test_a_sample_keeps_to_the_constraints_of_the_search_space(self) -> None:
        problem = makePlane(constraints=[LinearConstraint({"x0": 1.0, "x1": 1.0}, 1.0, "<=")])
        goal = makeLevelGoal("y", 0.5)
        surrogate = makeProfileSurrogate(problem, rising())

        result = buildEstimate(problem, goal, n_candidates=64).compute(
            makeLevelState(problem, goal), providerOf(surrogate)
        )

        for point in result.candidates:
            assert point.parameters["x0"] + point.parameters["x1"] <= 1.0 + 1e-5

    def test_a_grid_is_classified_as_it_is_in_its_own_order(self) -> None:
        result = run(grid=line(0.9, 0.1, 0.5))

        assert xs(result.candidates) == [0.9, 0.1, 0.5]
        assert result.candidate_source == "grid"

    def test_a_grid_keeps_its_repeats(self) -> None:
        result = run(grid=line(0.3, 0.3, 0.7))

        assert result.n_candidates == 3

    def test_a_grid_makes_the_sample_settings_unused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("the sampler must not be called when a grid is given")

        monkeypatch.setattr(
            "planexs.analyses.sampleCandidateParameterizations.sampleFeasibleEncoded", refuse
        )

        assert run(grid=GRID, n_candidates=10_000).n_candidates == 7

    def test_a_grid_point_that_is_not_legal_is_an_error_that_names_its_position(self) -> None:
        with pytest.raises(ParameterizationError, match="Parameterization 1 of 3"):
            run(grid=line(0.2, 1.5, 0.4))

    def test_the_constraints_of_the_search_space_apply_to_a_grid_too(
        self,
    ) -> None:
        problem = makePlane(constraints=[LinearConstraint({"x0": 1.0, "x1": 1.0}, 1.0, "<=")])
        goal = makeLevelGoal("y", 0.5)
        surrogate = makeProfileSurrogate(problem, rising())
        estimate = buildEstimate(problem, goal, grid=[{"x0": 0.9, "x1": 0.9}])

        with pytest.raises(ParameterizationError):
            estimate.compute(makeLevelState(problem, goal), providerOf(surrogate))

    def test_the_surrogate_predicts_all_the_candidates_in_one_batched_call(self) -> None:
        problem = makeLine()
        model = rising()
        goal = makeLevelGoal("y", 0.5)

        buildEstimate(problem, goal, n_candidates=64).compute(
            makeLevelState(problem, goal), providerOf(makeProfileSurrogate(problem, model))
        )

        assert len(model.inputs) == 1
        assert tuple(model.inputs[0].shape) == (64, 1, 1)

    def test_a_region_with_no_feasible_point_is_an_error_that_names_the_analysis(self) -> None:
        problem = makePlane(constraints=[LinearConstraint({"x0": 1.0, "x1": 1.0}, -1.0, "<=")])
        goal = makeLevelGoal("y", 0.5)
        surrogate = makeProfileSurrogate(problem, rising())

        with pytest.raises(ConfigError, match="could not draw a candidate point") as caught:
            buildEstimate(problem, goal).compute(
                makeLevelState(problem, goal), providerOf(surrogate)
            )

        assert caught.value.component == "analysis 'level_set_estimate_v1'"
        assert caught.value.field_path == "n_candidates"
        assert "grid" in (caught.value.suggestion or "")


class TestWhatTheAnalysisAsksTheSamplerFor:
    """The analysis hands its own settings to the sampler that it shares with other analyses:
    a setting that is configured must reach it, or it is a setting that does nothing.
    """

    @staticmethod
    def spied(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
        from planexs.analyses.sampleCandidateParameterizations import (
            sampleCandidateParameterizations,
        )

        calls: list[dict[str, Any]] = []

        def spy(*args: Any, **kwargs: Any) -> Any:
            calls.append(kwargs)
            return sampleCandidateParameterizations(*args, **kwargs)

        monkeypatch.setattr(
            "planexs.analyses.LevelSetEstimate.sampleCandidateParameterizations", spy
        )
        return calls

    def test_the_configured_sampling_settings_and_size_reach_the_sampler(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig

        calls = self.spied(monkeypatch)
        settings = FeasibleSamplingConfig(polytope_burn_in=7, max_rounds=3)

        run(n_candidates=24, sampling=settings.model_dump())

        assert len(calls) == 1
        assert calls[0]["sampling"] == settings
        assert calls[0]["count"] == 24

    def test_it_names_itself_in_the_stream_the_error_and_the_field(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = self.spied(monkeypatch)

        run(n_candidates=8)

        assert calls[0]["component"] == "analysis 'level_set_estimate_v1'"
        assert calls[0]["path"] == "analysis.level_set_estimate_v1"
        assert calls[0]["field_path"] == "n_candidates"

    def test_a_grid_asks_the_sampler_for_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = self.spied(monkeypatch)

        run(grid=GRID)

        assert calls == []


class TestTheSpaceAndTheLevel:
    """The comparison is made on the latent function, with the level converted by the
    surrogate (specification 3.11, FR24).
    """

    @staticmethod
    def estimate(level: float | None, *, with_link: bool, std: float = 0.1) -> Any:
        problem = makeLine(kind="binary" if with_link else "continuous")
        goal = makeLevelGoal("y", level)
        model = ProfileModel(lambda X: 2.0 * X[..., 0] - 1.0, std)  # latent mean in [-1, 1]
        surrogate = makeProfileSurrogate(problem, model, with_link=with_link)
        return buildEstimate(problem, goal, grid=GRID).compute(
            makeLevelState(problem, goal), providerOf(surrogate)
        )

    def test_a_surrogate_with_no_link_compares_with_the_level_as_it_is(self) -> None:
        result = self.estimate(0.5, with_link=False)

        assert result.level == result.latent_level == 0.5
        assert result.space == "latent"

    def test_a_probit_link_turns_the_level_one_half_into_the_latent_threshold_zero(
        self,
    ) -> None:
        result = self.estimate(0.5, with_link=True)

        assert result.level == 0.5
        assert result.latent_level == pytest.approx(0.0, abs=1e-12)

    def test_another_probability_is_turned_into_its_probit(self) -> None:
        result = self.estimate(0.8, with_link=True)

        assert result.level == 0.8
        assert result.latent_level == pytest.approx(
            float(Normal(0.0, 1.0).icdf(torch.tensor(0.8)))
        )

    def test_the_band_and_the_labels_are_on_the_latent_scale(self) -> None:
        result = self.estimate(0.5, with_link=True, std=0.1)

        # The latent mean is 2x - 1, so at x = 0.5 it is exactly the threshold 0.
        by_x = {p.parameters["x"]: p for p in result.candidates}
        assert by_x[0.5].mean == pytest.approx(0.0)
        assert by_x[0.5].label == "uncertain"
        assert by_x[0.0].mean == pytest.approx(-1.0)  # a latent value, not a probability
        assert by_x[0.0].label == "below"
        assert by_x[1.0].label == "above"

    def test_the_latent_threshold_moves_the_labels_with_the_probability(self) -> None:
        low = self.estimate(0.2, with_link=True)
        high = self.estimate(0.8, with_link=True)

        assert low.n_above > high.n_above  # a lower probability is crossed earlier
        assert low.latent_level < 0.0 < high.latent_level

    def test_a_binary_outcome_with_no_level_uses_the_default_probability(self) -> None:
        result = self.estimate(None, with_link=True)

        assert result.level == 0.5
        assert result.latent_level == pytest.approx(0.0, abs=1e-12)

    def test_the_boundary_is_nearest_to_the_latent_threshold(self) -> None:
        result = self.estimate(0.8, with_link=True)

        nearest = min(result.candidates, key=lambda p: abs(p.mean - result.latent_level))
        assert result.boundary[0] == nearest


class TestTheGoalAndTheSurrogate:
    def test_a_goal_that_is_not_a_level_set_goal_is_refused_naming_the_analysis(self) -> None:
        provider = providerOf(makeProfileSurrogate(makeLine(), rising()))
        state = makeOptimizeState([])  # an optimize goal

        with pytest.raises(ConfigError, match="answers a level-set goal") as caught:
            buildEstimate().compute(state, provider)

        assert caught.value.component == "analysis 'level_set_estimate_v1'"
        assert caught.value.field_path == "goal"

    def test_no_surrogate_is_asked_for_a_goal_it_cannot_answer(self) -> None:
        provider = providerOf(makeProfileSurrogate(makeLine(), rising()))

        with pytest.raises(ConfigError):
            buildEstimate().compute(makeOptimizeState([]), provider)

        assert provider.calls == 0

    def test_the_surrogate_is_asked_for_exactly_once(self) -> None:
        problem = makeLine()
        provider = providerOf(makeProfileSurrogate(problem, rising()))

        buildEstimate(problem, n_candidates=16).compute(makeLevelState(problem), provider)

        assert provider.calls == 1

    def test_a_surrogate_that_does_not_model_the_outcome_is_refused(self) -> None:
        problem = makeLine(outcome="y")
        other = makeLine(outcome="z")
        provider = providerOf(makeProfileSurrogate(other, rising()))

        with pytest.raises(ConfigError, match="models only") as caught:
            buildEstimate(problem).compute(makeLevelState(problem), provider)

        assert caught.value.field_path == "goal.outcome"
        assert "'z'" in str(caught.value)

    def test_a_model_that_cannot_be_fitted_yet_is_passed_on(self) -> None:
        class TooLittleData:
            def surrogate(self) -> Any:
                raise ModelNotReadyError("Too few completed trials to fit a surrogate.")

        with pytest.raises(ModelNotReadyError):
            buildEstimate().compute(makeLevelState(makeLine()), TooLittleData())  # type: ignore[arg-type]

    def test_the_outcome_of_the_goal_is_the_one_estimated_when_the_surrogate_models_more(
        self,
    ) -> None:
        # Two outcomes: `a` is constantly 0.9, `b` is the first coordinate. The goal is on `b`.
        problem = makeProblem(("a", "b"))
        model = FunctionModel(
            [lambda X: X[..., 0] * 0.0 + 0.9, lambda X: X[..., 0]], [0.01, 0.01]
        )
        surrogate = makeSurrogate(model, problem=problem, outcome_names=("a", "b"))
        goal = makeLevelGoal("b", 0.5)

        result = buildEstimate(
            problem, goal, grid=[{"x0": 0.1, "x1": 0.5}, {"x0": 0.9, "x1": 0.5}]
        ).compute(makeLevelState(problem, goal), providerOf(surrogate))

        assert result.outcome == "b"
        assert labels(result) == ["below", "above"]  # `a` would have said above twice

    def test_the_result_carries_the_history_version_and_the_name_of_the_analysis(self) -> None:
        problem = makeLine()
        goal = makeLevelGoal("y", 0.5)
        provider = providerOf(makeProfileSurrogate(problem, rising()))

        result = buildEstimate(problem, goal, n_candidates=16).compute(
            makeLevelState(problem, goal, history_version=11), provider
        )

        assert (result.analysis, result.history_version) == ("level_set_estimate_v1", 11)
        assert result.outcome == "y"


class TestReproducibility:
    def test_the_same_state_gives_the_same_estimate(self) -> None:
        first = run(n_candidates=64)
        second = run(n_candidates=64)

        assert first == second

    def test_another_seed_gives_other_candidates(self) -> None:
        problem = makeLine()
        goal = makeLevelGoal("y", 0.5)
        surrogate = makeProfileSurrogate(problem, rising())
        estimate = buildEstimate(problem, goal, n_candidates=64)

        first = estimate.compute(makeLevelState(problem, goal, seed=1), providerOf(surrogate))
        second = estimate.compute(makeLevelState(problem, goal, seed=2), providerOf(surrogate))

        assert xs(first.candidates) != xs(second.candidates)

    def test_the_global_random_state_neither_matters_nor_changes(self) -> None:
        torch.manual_seed(0)
        first = run(n_candidates=64)
        torch.manual_seed(99)
        before = torch.get_rng_state()
        second = run(n_candidates=64)

        assert first == second
        assert torch.equal(before, torch.get_rng_state())

    def test_the_analysis_never_changes_the_state_or_itself(self) -> None:
        problem = makeLine()
        goal = makeLevelGoal("y", 0.5)
        state = makeLevelState(problem, goal)
        estimate = buildEstimate(problem, goal, n_candidates=32)
        config = estimate.config.model_dump()

        estimate.compute(state, providerOf(makeProfileSurrogate(problem, rising())))

        assert estimate.config.model_dump() == config
        assert state.history_version == 0

    def test_the_result_survives_a_json_round_trip(self) -> None:
        result = run(n_candidates=64)

        assert (
            LevelSetEstimateResult.fromDict(json.loads(json.dumps(result.toDict()))) == result
        )


class TestTheValuesAreConfiguration:
    """The third done-when box: the candidate-set size and the band width are configuration,
    and they change what the analysis does.
    """

    @pytest.mark.parametrize("size", [8, 50, 300])
    def test_the_candidate_set_size_decides_how_many_candidates_are_classified(
        self, size: int
    ) -> None:
        assert run(n_candidates=size).n_candidates == size

    def test_the_band_width_decides_the_band_and_how_many_candidates_are_uncertain(
        self,
    ) -> None:
        narrow = run(band_width=0.5, grid=GRID)
        wide = run(band_width=3.0, grid=GRID)

        assert narrow.candidates[2].upper - narrow.candidates[2].lower == pytest.approx(0.1)
        assert wide.candidates[2].upper - wide.candidates[2].lower == pytest.approx(0.6)
        assert narrow.n_uncertain < wide.n_uncertain

    def test_both_come_from_a_mapping_the_way_a_file_gives_them(self) -> None:
        analysis = buildEstimate(band_width=2.5, n_candidates=32)

        assert (analysis.config.band_width, analysis.config.n_candidates) == (2.5, 32)
