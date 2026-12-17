"""UC-7: a surrogate with no study (roadmap task P9-07; specification 7, FR6, FR7, FR8, FR22).

The scenario is a table of measurements that already exists: 200 rows, each with the settings
`x1`, `x2` and `x3` and the response `y` that was read there, and no study behind it. The
caller wants the model that those rows give, and nothing else: no point to suggest, no loop to
run. So the test builds a `Surrogate` from the rows (`buildSurrogate`), predicts with it, draws
samples from it, and runs three analyses of the model that the registry offers,
`parameter_importance_v1`, `loo_cross_validation_v1` and `prediction_grid_v1`, on the surrogate
and the rows alone. No `Study` is created and no ask or tell is called. Everything is selected
by name or by configuration (the surrogate, the analyses, the goal that the state of an
analysis holds), so the test also stands for the rule that a use case runs from configuration
plus registered components (specification 7.2).

The function is the Ishigami function, `sin(x1) + 7 sin(x2)^2 + 0.1 x3^4 sin(x1)`, with each
setting in [-pi, pi]. It is the usual test of a sensitivity analysis because its importance is
known in closed form: `x2` matters most on its own, `x1` matters alone and through an
interaction, and `x3` does nothing alone and matters only through its interaction with `x1`.
The rows carry a measurement noise of 0.5 (a standard deviation; the function itself has one of
3.7), which the model has to infer, so that the difference between the latent function and a
new measurement is a real one (FR8).

What is checked, in the order of the card:

- predict (FR7, FR8): the model is accurate at points that are not in the table, its
  uncertainty is calibrated (the intervals cover the true function about as often as they say),
  and every prediction states the space it is in and whether it includes the observation noise;
- sample (FR22): joint draws have the shape asked for, agree with the prediction, depend only
  on the generator they are given, and read no global random state;
- `parameter_importance_v1` (FR6): the indices are compared with the known ones of the
  function;
- `loo_cross_validation_v1`: the empirical coverage of each level is near the level, and the
  standardized residuals have a spread near 1;
- `prediction_grid_v1`: a slice and a map of the model agree with the function, hold the other
  parameters where the configuration says, and state their space;
- there is no study: `Study` cannot be created, asked or told while the scenario runs, and in a
  fresh interpreter the whole example runs without the study module being imported;
- the refusals: a table row outside the search space, a table too small to fit, and an analysis
  whose need the surrogate does not meet, each before anything is computed.

What is not checked: a table with a categorical parameter, a binary outcome, several outcomes,
and a model other than the exact GP. The analyses are run by hand on the surrogate (see
`runAnalysis`), which is how the card reaches them: the library has no entry that runs an
analysis on a surrogate alone (finding (a) of P9-07 in docs/ROADMAP.md).

"""

from __future__ import annotations

import importlib.util
import math
import re
import statistics
import subprocess
import sys
import textwrap
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy
import pytest
import torch

from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.LooCrossValidationResult import LooCrossValidationResult
from planexs.analyses.ParameterImportanceResult import ParameterImportanceResult
from planexs.core.checkCompatibility import checkCompatibility
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ConfigError import ConfigError
from planexs.core.DeclaredParticipant import DeclaredParticipant
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RngTree import RngTree
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.core.validateConfig import validateConfig
from planexs.domain.Observation import Observation
from planexs.domain.ParameterizationError import ParameterizationError
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.encoding.torch_runtime import torchGenerator
from planexs.goals.goalRegistry import goalRegistry
from planexs.study.Study import Study
from planexs.surrogates.buildSurrogate import buildSurrogate
from planexs.surrogates.PredictionConfig import PredictionConfig
from planexs.surrogates.SamplingConfig import SamplingConfig
from planexs.surrogates.Surrogate import Surrogate
from planexs.surrogates.SurrogateContextError import SurrogateContextError
from planexs.surrogates.surrogateRegistry import surrogateRegistry

# ---------------------------------------------------------------------------------------------
# The acceptance numbers, and how they were chosen.
#
# The scenario. The Ishigami function of three settings on [-pi, pi], whose importance is
# known: with a = 7 and b = 0.1 its variance is 13.84, the first-order indices are 0.314, 0.442
# and 0, and the total-order indices are 0.558, 0.442 and 0.244. A table of 200 rows is drawn
# uniformly at random (the way a table of past measurements is not designed), with a noise of
# 0.5 on each response. The surrogate is the exact GP, `single_task_gp_v1`, with its defaults.
# The accuracy and the calibration of the surrogate are measured on 400 other points, drawn
# from their own seed, with the true function, and not on the table.
#
# The size of the table was chosen after a first measurement, with the noise at 0.5. A table of
# 60 rows gave indices that were off by up to 0.35 (without noise) and one of 100 rows by 0.07
# to 0.13 (without noise), so a table needs some size. From 150 rows on, with the noise, the
# worst error of the six indices of a table is about 0.10 whether the table has 150, 200, 250
# or 300 rows: what is left is the error of the model on a function with this much curvature,
# and not of the table, so 200 is a round number past the knee and not a threshold. The fit and
# the analyses of a table take about a second.
#
# The numbers, measured for the table seeds 0 to 4 (the same in a second process, as the
# measurements of the first one were):
#   - error of the mean on the held-out points, as a share of the spread of the true function
#     there: 0.26 to 0.32 (the root mean squared error is 0.96 to 1.18 on a spread of 3.7);
#   - share of the held-out points inside the central 95 % interval of the latent prediction:
#     0.89 to 0.95;
#   - the noise implied by the difference of the two spaces, the square root of the variance of
#     a new measurement minus that of the latent function, which is the same at every point:
#     0.44 to 0.58, for a true 0.5;
#   - indices against the closed forms: the worst error of the six indices of a table is 0.03
#     to 0.10; the first-order index of `x3` is at most 0.012 and its total-order index at
#     least 0.189; the first-order index of `x2` is above that of `x1` by 0.08 at the least;
#   - leave-one-out coverage of the levels 0.5, 0.9 and 0.95: 0.49 to 0.54, 0.87 to 0.90 and
#     0.93 to 0.95, and a spread of the standardized residuals of 1.01 to 1.11;
#   - slice of `7 sin(x2)^2` at x1 = x3 = 0, on 25 points of amplitude 7: root mean squared
#     error 0.33 to 0.70; map of `sin(x1) + 7 sin(x2)^2` at x3 = 0, on 12 by 12 points of
#     amplitude 8: 0.46 to 0.67 (a model of this function is least accurate at the edges, where
#     the `x3^4` term grows, and both grids reach them);
#   - samples (2000 of them, at 5 points): the mean of the samples is within 1.3 standard
#     errors of the predicted mean, and their spread is 0.96 to 1.01 times the predicted one.
#
# The bars follow from them and are loose on purpose, since a bar that a legitimate change of
# the model's defaults could cross would fail for a reason that is not a defect: `ERROR_SHARE`
# 0.4, `COVERAGE_BAND` 0.85 to 0.99, `NOISE_BAND` 0.2 around the true noise, `INDEX_ERROR`
# 0.15, `ALONE_BOUND` 0.05 and `INTERACTION_BOUND` 0.1 for the settings that do nothing alone,
# `LOO_BAND` 0.1 around each level, `RESIDUAL_SPREAD` 0.8 to 1.3, `SLICE_ERROR` and `MAP_ERROR`
# 1.0, and `SAMPLE_Z` 4.5 standard errors and `SAMPLE_SPREAD` 10 % for the samples.
# ---------------------------------------------------------------------------------------------

#: The shape of the Ishigami function: `sin(x1) + A sin(x2)^2 + B x3^4 sin(x1)`.
A = 7.0
B = 0.1

#: The searched parameters, the outcome, and the bounds of every parameter.
PARAMETERS = ("x1", "x2", "x3")
OUTCOME = "y"
LOWER = -math.pi
UPPER = math.pi

#: The number of rows of a table, and the standard deviation of the noise on each response.
N_ROWS = 200
NOISE_STD = 0.5

#: The seeds of the tables. The noise of a table is drawn from the seed plus `NOISE_OFFSET`, so
#: that the noise is not the same stream as the settings.
TABLE_SEEDS = (0, 1, 2, 3, 4)
NOISE_OFFSET = 1000

#: The seed of the held-out points, which is none of the table seeds.
HELD_OUT_SEED = 99
N_HELD_OUT = 400

#: The surrogate, by name, with all its defaults.
SURROGATE: dict[str, Any] = {"type": "single_task_gp_v1"}

#: The seed of the analyses and of the draws of samples.
ANALYSIS_SEED = 0
SAMPLE_SEED = 123

#: How many samples are drawn, and at how many points.
N_SAMPLES = 2000
N_SAMPLE_POINTS = 5

#: The largest error of the mean on the held-out points, as a share of the spread of the true
#: function there.
ERROR_SHARE = 0.4

#: The share of the held-out points that the central 95 % interval of the latent prediction may
#: cover: at least this, and at most that.
COVERAGE_BAND = (0.85, 0.99)

#: How far the noise implied by the two spaces may be from the noise of the table.
NOISE_BAND = 0.2

#: How far an index may be from the closed form, and the bounds for the setting that does
#: nothing alone: its first-order index is below `ALONE_BOUND` and its total-order index above
#: `INTERACTION_BOUND`.
INDEX_ERROR = 0.15
ALONE_BOUND = 0.05
INTERACTION_BOUND = 0.1

#: How far the empirical coverage of a leave-one-out level may be from the level, and the band
#: of the spread of the standardized residuals.
LOO_BAND = 0.1
RESIDUAL_SPREAD = (0.8, 1.3)

#: The largest root mean squared error of a slice (amplitude 7) and of a map (amplitude 8).
SLICE_ERROR = 1.0
MAP_ERROR = 1.0

#: How many standard errors the mean of the samples may be from the predicted mean, and how far
#: the spread of the samples may be from the predicted one, as a share of it.
SAMPLE_Z = 4.5
SAMPLE_SPREAD = 0.1

#: The size of the table of the run of the example that the test makes, and of the maps.
EXAMPLE = Path(__file__).parents[2] / "examples" / "uc07_surrogate_only.py"
EXAMPLE_ROWS = 60

PROBLEM_CONFIG: dict[str, Any] = {
    "search_space": {
        "parameters": [
            {"type": "range", "name": name, "bounds": [LOWER, UPPER]} for name in PARAMETERS
        ]
    },
    "outcomes": [{"name": OUTCOME, "type": "continuous"}],
}


#: The configuration of the two grids of the scenario: a slice along `x2`, which holds `x1` and
#: `x3` at 0 (where the function is `7 sin(x2)^2`), and a map over `x1` and `x2`, which holds
#: `x3` at 0 (where it is `sin(x1) + 7 sin(x2)^2`).
SLICE_GRID: dict[str, Any] = {
    "type": "prediction_grid_v1",
    "axes": [{"parameter": "x2"}],
    "fixed": {"x1": 0.0, "x3": 0.0},
}
MAP_GRID: dict[str, Any] = {
    "type": "prediction_grid_v1",
    "axes": [{"parameter": "x1", "n_points": 12}, {"parameter": "x2", "n_points": 12}],
    "fixed": {"x3": 0.0},
}


def ishigami(x1: float, x2: float, x3: float) -> float:
    """The function that the table measures, without noise."""
    return math.sin(x1) + A * math.sin(x2) ** 2 + B * x3**4 * math.sin(x1)


def knownImportance() -> tuple[float, dict[str, float], dict[str, float]]:
    """The variance of the function and its first-order and total-order indices.

    They are the closed forms of the literature, and not the result of a run.
    """
    variance = A**2 / 8 + B * math.pi**4 / 5 + B**2 * math.pi**8 / 18 + 0.5
    v1 = (1 + B * math.pi**4 / 5) ** 2 / 2
    v2 = A**2 / 8
    v13 = B**2 * math.pi**8 * (1 / 18 - 1 / 50)
    first = {"x1": v1 / variance, "x2": v2 / variance, "x3": 0.0}
    total = {"x1": (v1 + v13) / variance, "x2": v2 / variance, "x3": v13 / variance}
    return variance, first, total


def makeProblem() -> Problem:
    """The problem of the table, from its configuration."""
    return validateConfig(Problem, PROBLEM_CONFIG, label="the problem")


def makeRows(seed: int, n_rows: int = N_ROWS) -> list[dict[str, float]]:
    """A table of measurements, from a seed: the settings and the noisy response of a row."""
    points = numpy.random.default_rng(seed).uniform(
        LOWER, UPPER, size=(n_rows, len(PARAMETERS))
    )
    noise = numpy.random.default_rng(seed + NOISE_OFFSET).standard_normal(n_rows) * NOISE_STD
    rows = []
    for point, error in zip(points, noise, strict=True):
        row = {name: float(value) for name, value in zip(PARAMETERS, point, strict=True)}
        row[OUTCOME] = ishigami(*row.values()) + float(error)
        rows.append(row)
    return rows


def trialsFromRows(problem: Problem, rows: Sequence[Mapping[str, float]]) -> list[Trial]:
    """The rows of a table as completed trials, which is what `buildSurrogate` takes: a point
    with its measurement is a completed trial. The first row is trial 0, and so on."""
    return [
        Trial(
            id=position,
            parameters={name: float(row[name]) for name in PARAMETERS},
            state=TrialState.completed,
            observation=Observation.create(problem.outcomes, {OUTCOME: float(row[OUTCOME])}),
        )
        for position, row in enumerate(rows)
    ]


def heldOutPoints() -> list[dict[str, float]]:
    """Points that are in no table, drawn from their own seed."""
    points = numpy.random.default_rng(HELD_OUT_SEED).uniform(
        LOWER, UPPER, size=(N_HELD_OUT, len(PARAMETERS))
    )
    return [
        {name: float(value) for name, value in zip(PARAMETERS, point, strict=True)}
        for point in points
    ]


def truthAt(points: Sequence[Mapping[str, float]]) -> numpy.ndarray:
    """The true function at points."""
    return numpy.array([ishigami(p["x1"], p["x2"], p["x3"]) for p in points])


def runAnalysis(
    surrogate: Surrogate,
    trials: Sequence[Trial],
    config: Mapping[str, Any],
    seed: int = ANALYSIS_SEED,
) -> Any:
    """Runs a registered analysis on a surrogate, with no study.

    An analysis is built from its configuration through the `analysis` registry, and computed
    on the state that a study would give it and a provider of the surrogate. With no study the
    caller makes both: the state holds the problem, the trials and the seeds, and a goal that
    these analyses do not read (the state has one, so it is the goal that asks for nothing
    about a direction, `explore_v1`); the provider is any object with a `surrogate()` method.
    """
    problem = surrogate.problem
    goal_entry = resolveComponent(goalRegistry(), {"type": "explore_v1"})
    goal = goal_entry.entry.builder(goal_entry.config)
    resolved = resolveComponent(analysisRegistry(), dict(config))
    analysis = resolved.entry.builder(
        resolved.config, problem=problem, goal=goal, runtime=RuntimeConfig()
    )

    class Provider:
        def surrogate(self) -> Surrogate:
            return surrogate

    state = AnalysisState(
        problem=problem,
        goal=goal,
        trials=trials,
        history_version=0,
        ask_index=0,
        random_sources=RngTree(seed),
    )
    return analysis.compute(state, Provider())


@dataclass(frozen=True)
class Scenario:
    """One table, the surrogate built from it, and the analyses that need no choice."""

    seed: int
    rows: list[dict[str, float]]
    trials: list[Trial]
    surrogate: Surrogate
    importance: ParameterImportanceResult
    loo: LooCrossValidationResult


@pytest.fixture(scope="module")
def studyCalls() -> Iterator[list[str]]:
    """Makes any use of a study an error for the whole module, and records it.

    `Study` cannot be constructed, and its ask and tell cannot be called, while the scenarios
    run. Each refusal is also written to the list that the test of the card reads, so that a
    caller that caught the error would still be seen.
    """
    calls: list[str] = []

    def refuse(name: str) -> Any:
        def refused(*args: Any, **kwargs: Any) -> None:
            calls.append(name)
            raise AssertionError(f"Study.{name} was used, and this scenario has no study")

        return refused

    with pytest.MonkeyPatch.context() as patch:
        for name in ("__init__", "ask", "tell", "attach"):
            patch.setattr(Study, name, refuse(name))
        yield calls


@pytest.fixture(scope="module")
def scenarios(studyCalls: list[str]) -> list[Scenario]:
    """One scenario for each table seed, built and analysed with the study refused."""
    problem = makeProblem()
    built = []
    for seed in TABLE_SEEDS:
        rows = makeRows(seed)
        trials = trialsFromRows(problem, rows)
        surrogate = buildSurrogate(problem, SURROGATE, trials, {"seed": seed})
        built.append(
            Scenario(
                seed=seed,
                rows=rows,
                trials=trials,
                surrogate=surrogate,
                importance=runAnalysis(surrogate, trials, {"type": "parameter_importance_v1"}),
                loo=runAnalysis(surrogate, trials, {"type": "loo_cross_validation_v1"}),
            )
        )
    return built


class TestTheTable:
    def test_the_function_has_the_importance_that_the_closed_forms_give(self) -> None:
        # The reference of the importance tests, checked here against a Monte Carlo estimate on
        # the function itself (Saltelli's estimator of the first-order index, Jansen's of the
        # total-order one), so that a slip in the closed forms is not what the tests trust.
        variance, first, total = knownImportance()
        generator = numpy.random.default_rng(7)
        n = 200_000
        a = generator.uniform(LOWER, UPPER, size=(n, 3))
        b = generator.uniform(LOWER, UPPER, size=(n, 3))

        def function(x: numpy.ndarray) -> numpy.ndarray:
            return (
                numpy.sin(x[:, 0])
                + A * numpy.sin(x[:, 1]) ** 2
                + B * x[:, 2] ** 4 * numpy.sin(x[:, 0])
            )

        fa, fb = function(a), function(b)
        assert numpy.var(numpy.concatenate([fa, fb])) == pytest.approx(variance, rel=0.02)
        for column, name in enumerate(PARAMETERS):
            mixed = a.copy()
            mixed[:, column] = b[:, column]
            fm = function(mixed)
            estimated_first = float(numpy.mean(fb * (fm - fa)) / variance)
            estimated_total = float(0.5 * numpy.mean((fa - fm) ** 2) / variance)
            assert estimated_first == pytest.approx(first[name], abs=0.02), name
            assert estimated_total == pytest.approx(total[name], abs=0.02), name

    def test_each_row_becomes_a_completed_trial_in_the_order_of_the_table(
        self, scenarios: list[Scenario]
    ) -> None:
        for scenario in scenarios:
            assert len(scenario.trials) == N_ROWS
            assert [trial.id for trial in scenario.trials] == list(range(N_ROWS))
            assert all(trial.state is TrialState.completed for trial in scenario.trials)
            assert scenario.surrogate.status.n_observations == N_ROWS

    def test_a_row_that_is_not_completed_is_left_out_of_the_fit(self) -> None:
        problem = makeProblem()
        rows = makeRows(0, 30)
        trials = trialsFromRows(problem, rows)
        trials.append(Trial(id=30, parameters={"x1": 0.0, "x2": 0.0, "x3": 0.0}))

        surrogate = buildSurrogate(problem, SURROGATE, trials, {"seed": 0})

        assert surrogate.status.n_observations == 30


class TestPredict:
    def test_the_surrogate_predicts_points_that_are_not_in_the_table(
        self, scenarios: list[Scenario]
    ) -> None:
        points = heldOutPoints()
        truth = truthAt(points)

        for scenario in scenarios:
            mean = numpy.array(scenario.surrogate.predict(points).mean[OUTCOME])
            error = float(numpy.sqrt(numpy.mean((mean - truth) ** 2)))

            assert error < ERROR_SHARE * float(numpy.std(truth)), scenario.seed

    def test_the_uncertainty_is_calibrated(self, scenarios: list[Scenario]) -> None:
        points = heldOutPoints()
        truth = truthAt(points)
        low, high = COVERAGE_BAND

        for scenario in scenarios:
            prediction = scenario.surrogate.predict(points)
            mean = numpy.array(prediction.mean[OUTCOME])
            std = numpy.array(prediction.std[OUTCOME])
            covered = float(numpy.mean(numpy.abs(truth - mean) <= 1.96 * std))

            assert low <= covered <= high, (scenario.seed, covered)

    def test_a_prediction_states_its_space_and_whether_it_includes_the_noise(
        self, scenarios: list[Scenario]
    ) -> None:
        points = heldOutPoints()[:50]

        for scenario in scenarios:
            latent = scenario.surrogate.predict(points)
            response = scenario.surrogate.predict(
                points, PredictionConfig(include_observation_noise=True)
            )

            assert (latent.space, latent.includes_observation_noise) == ("latent", False)
            assert (response.space, response.includes_observation_noise) == ("response", True)
            assert response.mean[OUTCOME] == pytest.approx(latent.mean[OUTCOME])

    def test_a_new_measurement_is_more_uncertain_by_the_noise_of_the_table(
        self, scenarios: list[Scenario]
    ) -> None:
        points = heldOutPoints()[:50]

        for scenario in scenarios:
            latent = scenario.surrogate.predict(points).std[OUTCOME]
            response = scenario.surrogate.predict(
                points, PredictionConfig(include_observation_noise=True)
            ).std[OUTCOME]
            implied = [math.sqrt(r**2 - s**2) for r, s in zip(response, latent, strict=True)]

            assert all(r > s for r, s in zip(response, latent, strict=True))
            for noise in implied:
                assert abs(noise - NOISE_STD) < NOISE_BAND, (scenario.seed, noise)
            assert max(implied) - min(implied) < 1e-3

    def test_it_predicts_at_any_legal_parameterization_and_refuses_an_illegal_one(
        self, scenarios: list[Scenario]
    ) -> None:
        surrogate = scenarios[0].surrogate

        corner = surrogate.predict([{"x1": LOWER, "x2": UPPER, "x3": 0.0}])
        assert len(corner.mean[OUTCOME]) == 1

        with pytest.raises(ParameterizationError, match="x1"):
            surrogate.predict([{"x1": 4.0, "x2": 0.0, "x3": 0.0}])

    def test_the_same_table_and_seed_give_the_same_surrogate(
        self, scenarios: list[Scenario]
    ) -> None:
        scenario = scenarios[0]
        again = buildSurrogate(
            makeProblem(), SURROGATE, trialsFromRows(makeProblem(), scenario.rows), {"seed": 0}
        )
        points = heldOutPoints()[:20]

        assert again.predict(points).mean == scenario.surrogate.predict(points).mean
        assert again.predict(points).std == scenario.surrogate.predict(points).std


class TestSample:
    def draws(
        self,
        surrogate: Surrogate,
        *,
        seed: int = SAMPLE_SEED,
        noise: bool = False,
    ) -> torch.Tensor:
        points = heldOutPoints()[:N_SAMPLE_POINTS]
        return surrogate.sample(
            points,
            SamplingConfig(n_samples=N_SAMPLES, include_observation_noise=noise),
            generator=torchGenerator(seed, RuntimeConfig()),
        )

    def test_the_draws_have_the_shape_that_was_asked_for(
        self, scenarios: list[Scenario]
    ) -> None:
        samples = self.draws(scenarios[0].surrogate)

        assert tuple(samples.shape) == (N_SAMPLES, N_SAMPLE_POINTS, 1)

    def test_the_draws_agree_with_the_prediction(self, scenarios: list[Scenario]) -> None:
        points = heldOutPoints()[:N_SAMPLE_POINTS]

        for scenario in scenarios:
            prediction = scenario.surrogate.predict(points)
            mean = numpy.array(prediction.mean[OUTCOME])
            std = numpy.array(prediction.std[OUTCOME])
            samples = self.draws(scenario.surrogate)[:, :, 0].numpy()

            z = numpy.abs(samples.mean(axis=0) - mean) / (std / math.sqrt(N_SAMPLES))
            spread = samples.std(axis=0) / std
            assert z.max() < SAMPLE_Z, (scenario.seed, z)
            assert numpy.all(numpy.abs(spread - 1.0) < SAMPLE_SPREAD), (scenario.seed, spread)

    def test_the_draws_include_the_noise_when_they_are_asked_to(
        self, scenarios: list[Scenario]
    ) -> None:
        points = heldOutPoints()[:N_SAMPLE_POINTS]
        surrogate = scenarios[0].surrogate
        response = numpy.array(
            surrogate.predict(points, PredictionConfig(include_observation_noise=True)).std[
                OUTCOME
            ]
        )

        samples = self.draws(surrogate, noise=True)[:, :, 0].numpy()

        assert numpy.all(numpy.abs(samples.std(axis=0) / response - 1.0) < SAMPLE_SPREAD)

    def test_the_draws_depend_only_on_the_generator_and_not_on_the_global_state(
        self, scenarios: list[Scenario]
    ) -> None:
        surrogate = scenarios[0].surrogate
        before = torch.get_rng_state()

        first = self.draws(surrogate)
        torch.manual_seed(5)  # whatever else ran, the draws do not read it
        second = self.draws(surrogate)
        other = self.draws(surrogate, seed=SAMPLE_SEED + 1)
        torch.set_rng_state(before)

        assert torch.equal(first, second)
        assert not torch.equal(first, other)

    def test_a_draw_does_not_move_the_global_state(self, scenarios: list[Scenario]) -> None:
        before = torch.get_rng_state()

        self.draws(scenarios[0].surrogate)

        assert torch.equal(torch.get_rng_state(), before)


class TestParameterImportance:
    def test_the_result_says_what_it_describes(self, scenarios: list[Scenario]) -> None:
        for scenario in scenarios:
            result = scenario.importance

            assert result.parameter_names == PARAMETERS
            assert result.space == "latent"
            assert result.n_observations == N_ROWS
            assert result.is_low_data is False
            assert result.n_evaluations == result.n_samples * (len(PARAMETERS) + 2)
            assert [record.outcome for record in result.outcomes] == [OUTCOME]

    def test_each_index_is_near_the_known_one(self, scenarios: list[Scenario]) -> None:
        _, first, total = knownImportance()

        for scenario in scenarios:
            record = scenario.importance.forOutcome(OUTCOME)
            for name in PARAMETERS:
                assert record.first_order[name] == pytest.approx(
                    first[name], abs=INDEX_ERROR
                ), (
                    scenario.seed,
                    name,
                )
                assert record.total_order[name] == pytest.approx(
                    total[name], abs=INDEX_ERROR
                ), (
                    scenario.seed,
                    name,
                )

    def test_on_its_own_the_second_setting_matters_more_than_the_first(
        self, scenarios: list[Scenario]
    ) -> None:
        for scenario in scenarios:
            first = scenario.importance.forOutcome(OUTCOME).first_order

            assert first["x2"] > first["x1"] > first["x3"], scenario.seed

    def test_the_third_setting_matters_only_through_its_interaction(
        self, scenarios: list[Scenario]
    ) -> None:
        for scenario in scenarios:
            record = scenario.importance.forOutcome(OUTCOME)

            assert record.first_order["x3"] < ALONE_BOUND, scenario.seed
            assert record.total_order["x3"] > INTERACTION_BOUND, scenario.seed

    def test_a_total_index_is_not_below_the_first_one(self, scenarios: list[Scenario]) -> None:
        for scenario in scenarios:
            record = scenario.importance.forOutcome(OUTCOME)
            for name in PARAMETERS:
                assert record.total_order[name] >= record.first_order[name] - ALONE_BOUND

    def test_it_is_a_function_of_the_surrogate_and_the_seed(
        self, scenarios: list[Scenario]
    ) -> None:
        scenario = scenarios[0]
        config = {"type": "parameter_importance_v1"}

        again = runAnalysis(scenario.surrogate, scenario.trials, config)
        other = runAnalysis(
            scenario.surrogate, scenario.trials, config, seed=ANALYSIS_SEED + 5
        )

        assert again == scenario.importance
        assert other != scenario.importance
        for name in PARAMETERS:
            assert other.forOutcome(OUTCOME).first_order[name] == pytest.approx(
                scenario.importance.forOutcome(OUTCOME).first_order[name], abs=0.03
            )

    def test_the_importance_is_that_of_the_model_and_not_of_the_function(
        self, scenarios: list[Scenario]
    ) -> None:
        # A table that has no variation in `x3`'s direction cannot give it importance: the
        # same function, with `x3` removed, has no interaction left for a model to find.
        problem = makeProblem()
        rows = makeRows(0)
        flat = [
            {
                **row,
                OUTCOME: row[OUTCOME]
                - ishigami(row["x1"], row["x2"], row["x3"])
                + math.sin(row["x1"])
                + A * math.sin(row["x2"]) ** 2,
            }
            for row in rows
        ]
        trials = trialsFromRows(problem, flat)
        surrogate = buildSurrogate(problem, SURROGATE, trials, {"seed": 0})

        record = runAnalysis(
            surrogate, trials, {"type": "parameter_importance_v1"}
        ).forOutcome(OUTCOME)

        assert record.total_order["x3"] < ALONE_BOUND
        assert record.first_order["x1"] + record.first_order["x2"] > 0.9


class TestLooCrossValidation:
    def test_each_level_is_covered_about_as_often_as_it_says(
        self, scenarios: list[Scenario]
    ) -> None:
        for scenario in scenarios:
            record = scenario.loo.forOutcome(OUTCOME)

            assert scenario.loo.coverage_levels == (0.5, 0.9, 0.95)
            for level, covered in zip(
                scenario.loo.coverage_levels, record.coverage, strict=True
            ):
                assert abs(covered - level) < LOO_BAND, (scenario.seed, level, covered)

    def test_the_standardized_residuals_have_a_spread_near_one(
        self, scenarios: list[Scenario]
    ) -> None:
        low, high = RESIDUAL_SPREAD

        for scenario in scenarios:
            residuals = [
                p.standardized_residual for p in scenario.loo.forOutcome(OUTCOME).points
            ]

            assert low < float(numpy.std(residuals)) < high, scenario.seed

    def test_each_point_is_a_row_of_the_table_in_its_order(
        self, scenarios: list[Scenario]
    ) -> None:
        for scenario in scenarios:
            points = scenario.loo.forOutcome(OUTCOME).points

            assert scenario.loo.n_observations == N_ROWS
            assert [p.trial_id for p in points] == list(range(N_ROWS))
            assert [p.observed for p in points] == [row[OUTCOME] for row in scenario.rows]

    def test_the_points_say_what_the_coverage_and_the_residuals_are_made_of(
        self, scenarios: list[Scenario]
    ) -> None:
        # The measurement, the mean and the std of each point are enough to recompute what the
        # result reports from them, for this surrogate, which has no link.
        for scenario in scenarios:
            record = scenario.loo.forOutcome(OUTCOME)

            for point in record.points:
                standardized = (point.observed - point.mean) / point.std
                assert point.standardized_residual == pytest.approx(standardized, rel=1e-6)
            for level, covered in zip(
                scenario.loo.coverage_levels, record.coverage, strict=True
            ):
                half_width = statistics.NormalDist().inv_cdf((1.0 + level) / 2.0)
                inside = [
                    abs(p.observed - p.mean) <= half_width * p.std for p in record.points
                ]
                assert covered == pytest.approx(sum(inside) / len(inside), abs=1e-9), level

    def test_it_describes_a_new_measurement_and_not_the_latent_function(
        self, scenarios: list[Scenario]
    ) -> None:
        assert scenarios[0].loo.space == "response"
        assert scenarios[0].loo.includes_observation_noise is True

    def test_the_levels_are_configuration(self, scenarios: list[Scenario]) -> None:
        scenario = scenarios[0]

        result = runAnalysis(
            scenario.surrogate,
            scenario.trials,
            {"type": "loo_cross_validation_v1", "coverage_levels": [0.8]},
        )

        assert result.coverage_levels == (0.8,)
        assert abs(result.forOutcome(OUTCOME).coverage[0] - 0.8) < LOO_BAND


class TestPredictionGrid:
    def test_a_slice_follows_the_function_along_its_axis(
        self, scenarios: list[Scenario]
    ) -> None:
        # At x1 = 0 the function is `7 sin(x2)^2` whatever x3 is, so the slice has an exact
        # reference.
        for scenario in scenarios:
            grid = runAnalysis(scenario.surrogate, scenario.trials, SLICE_GRID)
            values = grid.axes[0].values
            reference = numpy.array([A * math.sin(v) ** 2 for v in values])
            mean = numpy.array(grid.forOutcome(OUTCOME).mean)

            assert grid.shape == (25,)
            assert float(numpy.sqrt(numpy.mean((mean - reference) ** 2))) < SLICE_ERROR, (
                scenario.seed
            )

    def test_a_slice_holds_the_others_where_the_configuration_says(
        self, scenarios: list[Scenario]
    ) -> None:
        grid = runAnalysis(scenarios[0].surrogate, scenarios[0].trials, SLICE_GRID)

        assert [(f.parameter, f.value, f.source) for f in grid.fixed] == [
            ("x1", 0.0, "configured"),
            ("x3", 0.0, "configured"),
        ]
        assert grid.axes[0].parameter == "x2"
        assert grid.axes[0].values[0] == pytest.approx(LOWER)
        assert grid.axes[0].values[-1] == pytest.approx(UPPER)

    def test_a_slice_is_what_predict_gives_at_the_same_points(
        self, scenarios: list[Scenario]
    ) -> None:
        # The analysis chooses the points and does not add a second way to predict.
        scenario = scenarios[0]
        grid = runAnalysis(scenario.surrogate, scenario.trials, SLICE_GRID)
        points = [{"x1": 0.0, "x2": v, "x3": 0.0} for v in grid.axes[0].values]

        direct = scenario.surrogate.predict(points)

        assert grid.forOutcome(OUTCOME).mean == pytest.approx(direct.mean[OUTCOME])
        assert grid.forOutcome(OUTCOME).std == pytest.approx(direct.std[OUTCOME])

    def test_a_map_follows_the_function_over_a_plane(self, scenarios: list[Scenario]) -> None:
        # At x3 = 0 the function is `sin(x1) + 7 sin(x2)^2`.
        for scenario in scenarios:
            grid = runAnalysis(scenario.surrogate, scenario.trials, MAP_GRID)
            x1s, x2s = (axis.values for axis in grid.axes)
            reference = numpy.array(
                [math.sin(a) + A * math.sin(b) ** 2 for a in x1s for b in x2s]
            )
            mean = numpy.array(grid.forOutcome(OUTCOME).mean)

            assert grid.shape == (12, 12)
            assert grid.n_points == 144
            assert float(numpy.sqrt(numpy.mean((mean - reference) ** 2))) < MAP_ERROR, (
                scenario.seed
            )

    def test_a_grid_states_its_space_and_the_noise(self, scenarios: list[Scenario]) -> None:
        scenario = scenarios[0]
        noisy = {**SLICE_GRID, "prediction": {"include_observation_noise": True}}

        latent = runAnalysis(scenario.surrogate, scenario.trials, SLICE_GRID)
        response = runAnalysis(scenario.surrogate, scenario.trials, noisy)

        assert (latent.space, latent.includes_observation_noise) == ("latent", False)
        assert (response.space, response.includes_observation_noise) == ("response", True)
        assert latent.n_observations == response.n_observations == N_ROWS
        assert all(
            r > s
            for r, s in zip(
                response.forOutcome(OUTCOME).std, latent.forOutcome(OUTCOME).std, strict=True
            )
        )

    def test_a_parameter_that_is_not_held_anywhere_is_refused_by_name(
        self, scenarios: list[Scenario]
    ) -> None:
        scenario = scenarios[0]
        config = {**SLICE_GRID, "fixed": {"x1": 0.0}}

        with pytest.raises(ConfigError, match="x3"):
            runAnalysis(scenario.surrogate, scenario.trials, config)


class TestNoStudy:
    def test_no_study_is_created_and_no_ask_or_tell_is_called(
        self, scenarios: list[Scenario], studyCalls: list[str]
    ) -> None:
        # The scenarios ran with `Study.__init__`, `ask`, `tell` and `attach` replaced by
        # functions that raise and record. Nothing was recorded.
        assert len(scenarios) == len(TABLE_SEEDS)
        assert studyCalls == []

    def test_the_spies_are_in_place_and_would_see_a_study(
        self, scenarios: list[Scenario], studyCalls: list[str]
    ) -> None:
        # A check that cannot fail is not a check: building a study now is refused and
        # recorded.
        with pytest.raises(AssertionError, match="no study"):
            Study.fromConfig(
                {
                    "problem": PROBLEM_CONFIG,
                    "goal": {"type": "explore_v1"},
                    "seed": 0,
                }
            )
        assert studyCalls == ["__init__"]
        studyCalls.clear()

    def test_the_example_runs_in_a_fresh_interpreter_without_importing_the_study(
        self,
    ) -> None:
        script = textwrap.dedent(
            f"""
            import importlib.util
            import sys

            spec = importlib.util.spec_from_file_location("uc07", {str(EXAMPLE)!r})
            module = importlib.util.module_from_spec(spec)
            sys.modules["uc07"] = module
            spec.loader.exec_module(module)
            module.main(n_rows={EXAMPLE_ROWS})
            print("STUDY-IMPORTED", "planexs.study" in sys.modules)
            """
        )

        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True
        )

        assert result.stdout.strip().splitlines()[-1] == "STUDY-IMPORTED False"


class TestTheRefusals:
    def test_a_row_outside_the_search_space_is_refused_with_its_trial(self) -> None:
        problem = makeProblem()
        rows = makeRows(0, 30)
        rows[17]["x1"] = 4.2  # outside [-pi, pi]

        with pytest.raises(SurrogateContextError, match=r"Trial 17.*x1"):
            buildSurrogate(problem, SURROGATE, trialsFromRows(problem, rows), {"seed": 0})

    def test_a_table_that_is_too_small_is_not_ready(self) -> None:
        problem = makeProblem()
        trials = trialsFromRows(problem, makeRows(0, 1))

        with pytest.raises(ModelNotReadyError, match="at least 2"):
            buildSurrogate(problem, SURROGATE, trials, {"seed": 0})

    def test_a_row_with_no_measurement_is_refused(self) -> None:
        problem = makeProblem()
        with pytest.raises(KeyError):
            trialsFromRows(problem, [{"x1": 0.0, "x2": 0.0, "x3": 0.0}])

    def test_the_analyses_are_met_by_the_exact_gp(self) -> None:
        gp = DeclaredParticipant.fromEntry(
            "surrogate", surrogateRegistry().lookup(SURROGATE["type"])
        )

        for name in (
            "parameter_importance_v1",
            "loo_cross_validation_v1",
            "prediction_grid_v1",
        ):
            analysis = DeclaredParticipant.fromEntry(
                "analysis", analysisRegistry().lookup(name)
            )
            checkCompatibility([gp, analysis])

    def test_an_analysis_that_needs_a_gaussian_posterior_is_refused_for_a_classifier(
        self,
    ) -> None:
        classifier = DeclaredParticipant.fromEntry(
            "surrogate", surrogateRegistry().lookup("variational_gp_classifier_v1")
        )
        analysis = DeclaredParticipant.fromEntry(
            "analysis", analysisRegistry().lookup("loo_cross_validation_v1")
        )

        with pytest.raises(CompatibilityError, match=r"posterior:gaussian"):
            checkCompatibility([classifier, analysis])


def loadExample() -> Any:
    """Imports the example by path, as a script would be run."""
    spec = importlib.util.spec_from_file_location("uc07_surrogate_only", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["uc07_surrogate_only"] = module
    spec.loader.exec_module(module)
    return module


class TestTheExample:
    def test_it_reports_each_step_on_a_small_table(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        module = loadExample()

        module.main(n_rows=EXAMPLE_ROWS)

        report = capsys.readouterr().out
        headings = re.findall(r"^(\d)\. ", report, flags=re.MULTILINE)
        assert headings == ["1", "2", "3", "4", "5", "6", "7", "8"]
        assert f"{EXAMPLE_ROWS} rows" in report
        assert "no study" in report.lower()
        assert "parameter_importance_v1" in report
        assert "loo_cross_validation_v1" in report
        assert "prediction_grid_v1" in report
