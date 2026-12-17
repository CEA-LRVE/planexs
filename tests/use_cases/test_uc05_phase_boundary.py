"""UC-5: the boundary between two phases, from binary labels (roadmap task P9-05; specification
7, FR20, FR24).

The scenario is a synthetic phase diagram in two parameters, a temperature `t` on [0, 1] and a
pressure `p` on [0.01, 100] **explored on a log scale**. A material is in phase 1 inside a
circle and in phase 0 outside it, and the circle is drawn in the space that the search works
in, the unit square of the encoded parameters, where `p` is read as `(log10 p + 2) / 4`: its
centre is (0.5, 0.5) and its radius 0.3. In the natural units the boundary is therefore not a
circle (a decade of pressure is as long as a quarter of the temperature range), which is what
a log scale is for. An experiment gives only the label, 1 or 0, with no noise; that is all
that the caller knows.

The study is a configuration as a caller gives it: the problem (one binary outcome), a
level-set goal on it with no level (a binary outcome has a default, the probability 0.5) and
no policy, so the goal's second recipe is the one that runs: the variational GP classifier
with the straddle acquisition (specification 5.9, roadmap task P6-08). The test drives it
through the loop of specification 5.2 and compares it with a random design, which is
`random_policy_v1` written into the same configuration (FR27). No component class is imported:
the use case runs from configuration and registered components (specification 7.2).

What is checked:

- the log scale is in force: the study explores the decades of pressure, which a linear scale
  would not do;
- the loop spends a fixed budget one ask and one tell at a time, and the model phase puts its
  suggestions nearer the boundary than the design does;
- the estimated boundary is nearer to the true boundary than a stated threshold, and nearer
  than that of a random design with the same number of evaluations, by median over the stated
  seeds, in three ways: the mean distance of the boundary that the model predicts, how far the
  true boundary is from the estimated one, and the mean distance of the points that the
  estimate reports as its boundary (as in UC-4, test_uc04_level_set.py, which says why the
  boundary is measured by its predicted crossings and not only by the field that the estimate
  calls `boundary`);
- **predictions state their space** (specification 3.11, FR24): a prediction of the classifier
  is of the latent function unless it is asked through the link, when it is of the response, a
  probability; the observation noise of a label is refused; and the level-set estimate says
  that it works on the latent function, with the level of the goal and the level on the latent
  function side by side;
- the level is read in two spaces: the goal gives a probability, the estimate compares the
  latent function with its image under the link, and at the boundary that the estimate reports
  the response is the level, inside the circle it is above it and outside it is below it;
- `Study.analyze` returns the estimate, and the resolved configuration is written to a file
  and read back as the same study.

**Why no stopping criterion.** The card does not ask for one, and the measurements below say
why it would not be a reliable stop: with a classifier the share of uncertain candidates
levels off long before the boundary stops improving (see the numbers), so
`level_set_resolved_v1` cannot be tuned to fire at a moment that is both safe and timely. The
budget is fixed instead, and the comparison with a random design is at that budget.

What is not checked: noisy labels (the labels are exact, and a classifier for noisy labels is
another study) and a continuous outcome, which is UC-4 (test_uc04_level_set.py)."""

from __future__ import annotations

import copy
import importlib.util
import math
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from planexs.analyses.LevelSetEstimateResult import LevelSetEstimateResult
from planexs.core.ConfigError import ConfigError
from planexs.core.configFiles import readConfig, writeConfig
from planexs.domain.TrialState import TrialState
from planexs.study.Study import Study
from planexs.surrogates.PredictionConfig import PredictionConfig

# ---------------------------------------------------------------------------------------------
# The acceptance numbers, and how they were chosen.
#
# **Budget.** 40 evaluations for the study and for each random design. The error of the study
# stops falling at about 30 (a mean distance of 0.011 at 30 and 0.011 at 40 for the seed used,
# 0.013 at 50): exact labels say that a point is inside or outside, and a boundary cannot be
# placed much more finely than the spacing of the labels near it, so 40 is on the floor and not
# short of it.
#
# **The bar** is a mean distance below 0.03 in the units of the unit square: 3% of its side
# and 10% of the radius of the circle. The largest value measured was 0.0177.
#
# **Measured**, for the study seeds 0 to 9, against the 15 random designs of the seeds 1 to 15
# with 40 evaluations each (median distance 0.0579, best 0.0232, worst 0.1100; median coverage
# 0.1229; median reported-boundary distance 0.0580):
#
# - the mean distance of the predicted boundary to the true boundary was 0.0070 to 0.0177, so
#   a factor of 3.3 to 8.2 below the median, and every one of the ten studies was nearer than
#   the best of the fifteen random designs;
# - how far the true boundary is from the estimated one (the coverage) was 0.0167 to 0.0446,
#   better by a factor of 2.8 to 7.4, and the mean distance of the 16 points that the estimate
#   reports as its boundary was 0.0053 to 0.0199, better by 2.9 to 10.9;
# - the candidates that the estimate was sure of, about 1,585 of the 1,681, were on the wrong
#   side in 0 to 14 cases, at most 0.9%, which is what the bound of `MISCLASSIFIED_SHARE`
#   rests on;
# - read through the link, the response at the reported boundary was within 0.010 of the level
#   0.5; at the centre of the circle and two points next to it it was 0.861 or more, and at
#   three corners of the box 0.203 or less, which is what the two probability bounds rest on;
# - the model phase was nearer to the boundary than the design in all ten studies, in one of
#   them (seed 5) by a hair, 0.0822 against 0.0828 as a median distance; at the seed used it
#   is 0.0268 against 0.1099.
#
# The seed used, 0, is not a selected one: its factors are 5.2, 3.8 and 4.4, in the middle of
# the ranges above. The claim is about the median of the random designs, as in UC-1 and UC-4.
#
# **Why there is no stopping criterion here.** The card does not ask for one, and with a
# classifier `level_set_resolved_v1` cannot be tuned to a moment that is both safe and timely,
# because the share of uncertain candidates levels off while the error is still falling. For
# the seed used and a band of 0.25 the share is 0.077 after 20 evaluations, when the mean
# distance is 0.060 and 88 candidates are on the wrong side, and 0.078 after 30, when the
# distance is 0.011 and none is; between the two it stays within 0.074 to 0.083 while the
# error falls five times, and it is 0.049 after 50. No threshold tells the two states apart.
# ---------------------------------------------------------------------------------------------

#: The seed of the planexs study. A seed keys everything that is random in a run, so a run is a
#: function of its seed alone (the labels are exact).
STUDY_SEED = 0

#: The seeds of the random-design runs: none is the seed of the planexs study. Fifteen, an odd
#: number, so that the median is the result of an actual run.
RANDOM_SEEDS = tuple(range(1, 16))

#: The number of evaluations that the study and each random design are given.
BUDGET = 40

#: The mean distance of the estimated boundary to the true one, in the units of the encoded
#: unit square (so 0.03 is 3% of the side of the box and 10% of the radius of the circle),
#: below which the boundary counts as found. It is an absolute bar, as the card asks, and the
#: comparison with a random design is a second one.
MAX_MEAN_DISTANCE = 0.03

#: The policy of the baseline, written into the configuration of its studies by name.
RANDOM_POLICY = {"type": "random_policy_v1"}

#: The surrogate that the analyses of a random-design study read: that study has no model of
#: its own, so the classifier that the default recipe uses is named for the analysis. The study
#: and the baseline are then estimated with the same model and the same candidates, and what
#: differs is the points at which the diagram was labelled.
BASELINE_SURROGATE = {"type": "variational_gp_classifier_v1"}

EXAMPLE = Path(__file__).parents[2] / "examples" / "uc05_phase_boundary.py"

#: The circle that separates the phases, in the unit square of the encoded parameters.
CENTRE = (0.5, 0.5)
RADIUS = 0.3

#: The lower and upper bounds of the pressure, whose decimal logarithm is encoded linearly.
PRESSURE = (0.01, 100.0)

#: How many candidates the estimate has on each axis, and how many it calls its boundary.
GRID_SIZE = 41
BOUNDARY_POINTS = 16

#: The width of the estimate's band, in standard deviations of the latent function, which is
#: narrower than the default of the estimate (1.96): see the numbers above.
BAND_WIDTH = 0.25

#: The largest share of the labelled candidates (those that are not uncertain) that may be on
#: the wrong side of the true boundary. The estimate's band is only 0.25 standard deviations
#: wide and a classifier is not sharp, so a few in a thousand are wrong; the measured share was
#: at most 0.9%, and a model that was badly wrong about the boundary would be wrong about
#: several in a hundred.
MISCLASSIFIED_SHARE = 0.02

#: How far from the level (a probability) the response may be at the points that the estimate
#: reports as its boundary. The latent mean there is nearest to the latent level, so the
#: response is the level up to the spacing of the grid; the measured largest gap was 0.010.
PROBABILITY_AT_BOUNDARY = 0.05

#: How far above the level the response must be well inside the circle, and below it well
#: outside. The measured values were 0.861 or more inside and 0.203 or less outside, so 0.25
#: leaves room on both sides.
PROBABILITY_MARGIN = 0.25


def encode(parameters: Mapping[str, Any]) -> tuple[float, float]:
    """The place of a parameterization in the unit square of the encoded parameters: the
    temperature as it is, and the pressure on its log scale."""
    lower, upper = PRESSURE
    span = math.log10(upper) - math.log10(lower)
    return float(parameters["t"]), (
        math.log10(float(parameters["p"])) - math.log10(lower)
    ) / span


def decode(u: float, v: float) -> dict[str, float]:
    """The parameterization at a place of the unit square: the inverse of `encode`."""
    lower, upper = PRESSURE
    span = math.log10(upper) - math.log10(lower)
    return {"t": u, "p": 10.0 ** (math.log10(lower) + v * span)}


def phase(parameters: Mapping[str, Any]) -> int:
    """The label of the experiment: 1 inside the circle, 0 outside."""
    u, v = encode(parameters)
    return int(math.hypot(u - CENTRE[0], v - CENTRE[1]) < RADIUS)


def distanceToBoundary(u: float, v: float) -> float:
    """The distance of a place of the unit square to the circle that is the true boundary."""
    return abs(math.hypot(u - CENTRE[0], v - CENTRE[1]) - RADIUS)


#: Points of the true boundary, spread over all of it, for the coverage.
BOUNDARY = tuple(
    (
        CENTRE[0] + RADIUS * math.cos(2.0 * math.pi * k / 72),
        CENTRE[1] + RADIUS * math.sin(2.0 * math.pi * k / 72),
    )
    for k in range(72)
)


def grid() -> list[dict[str, float]]:
    """The candidates of the estimate: a regular grid of the unit square, each place written as
    a parameterization in natural units."""
    steps = GRID_SIZE - 1
    return [decode(i / steps, j / steps) for i in range(GRID_SIZE) for j in range(GRID_SIZE)]


def studyConfig(seed: int, *, policy: dict[str, Any] | None = None) -> dict[str, Any]:
    """The configuration of a study of the phase diagram: the problem, the level-set goal with
    no level, the estimate that the study reports, a seed and, for the baseline, a policy.

    Args:
        seed: The seed of the study.
        policy: The configuration of a policy by name, or `None` for the default recipe.
    """
    config: dict[str, Any] = {
        "problem": {
            "search_space": {
                "parameters": [
                    {"type": "range", "name": "t", "bounds": [0.0, 1.0]},
                    {"type": "range", "name": "p", "bounds": list(PRESSURE), "scaling": "log"},
                ]
            },
            "outcomes": [{"name": "phase", "type": "binary"}],
        },
        "goal": {"type": "level_set_v1", "outcome": "phase"},
        "analyses": [
            {
                "type": "level_set_estimate_v1",
                "grid": grid(),
                "band_width": BAND_WIDTH,
                "n_boundary_points": BOUNDARY_POINTS,
            }
        ],
        "seed": seed,
    }
    if policy is not None:
        config["policy"] = copy.deepcopy(policy)
    return config


def runStudy(seed: int, budget: int, *, policy: dict[str, Any] | None = None) -> Study:
    """Builds a study from its configuration and runs the loop of ask, label and tell for
    `budget` evaluations."""
    study = Study.fromConfig(studyConfig(seed, policy=policy))
    for _ in range(budget):
        (trial,) = study.ask(1)
        study.tell(trial.id, {"phase": phase(trial.parameters)})
    return study


def estimateOf(
    study: Study, *, surrogate: dict[str, Any] | None = None
) -> LevelSetEstimateResult:
    """The level-set estimate that the study is configured to report, from its model or, for a
    study with none, from `surrogate`."""
    (result,) = study.analyze() if surrogate is None else study.analyze(surrogate=surrogate)
    assert isinstance(result, LevelSetEstimateResult)
    return result


def predictedBoundary(result: LevelSetEstimateResult) -> list[tuple[float, float]]:
    """The boundary that the model predicts, in the unit square: where the mean of the latent
    function crosses the latent level between two neighbouring candidates of the grid, the
    crossing placed by linear interpolation.

    The candidates are a regular grid of the unit square, and each one is found by the index of
    its encoded place, so the neighbours along both axes are known.
    """
    steps = GRID_SIZE - 1
    index: dict[tuple[int, int], tuple[tuple[float, float], float]] = {}
    for candidate in result.candidates:
        u, v = encode(candidate.parameters)
        index[(round(u * steps), round(v * steps))] = (
            (u, v),
            candidate.mean - result.latent_level,
        )
    points: list[tuple[float, float]] = []
    for (i, j), ((u, v), gap) in index.items():
        for di, dj in ((1, 0), (0, 1)):
            neighbour = index.get((i + di, j + dj))
            if neighbour is None:
                continue
            (next_u, next_v), next_gap = neighbour
            if gap == 0.0 or gap * next_gap < 0.0:
                share = 0.0 if gap == next_gap else gap / (gap - next_gap)
                points.append((u + share * (next_u - u), v + share * (next_v - v)))
    return points


def meanDistance(points: Sequence[tuple[float, float]]) -> float:
    """The mean distance of the places to the true boundary, or infinity if there is none."""
    if not points:
        return math.inf
    return statistics.fmean(distanceToBoundary(u, v) for u, v in points)


def coverage(points: Sequence[tuple[float, float]]) -> float:
    """How far the true boundary is from the places: the largest distance from a point of the
    boundary to the nearest of `points`, or infinity if there is none."""
    if not points:
        return math.inf
    return max(min(math.hypot(a - u, b - v) for u, v in points) for a, b in BOUNDARY)


def reportedBoundary(result: LevelSetEstimateResult) -> list[tuple[float, float]]:
    """The points that the estimate itself calls its boundary, as places of the unit square."""
    return [encode(point.parameters) for point in result.boundary]


def misclassified(result: LevelSetEstimateResult) -> int:
    """The number of candidates that the estimate puts on one side of the level, when the
    phase diagram puts them on the other. An uncertain candidate is not a claim, so it is not
    counted."""
    wrong = 0
    for candidate in result.candidates:
        inside = phase(candidate.parameters) == 1
        if (candidate.label == "above" and not inside) or (
            candidate.label == "below" and inside
        ):
            wrong += 1
    return wrong


@dataclass(frozen=True)
class Measures:
    """What is measured of an estimate."""

    distance: float
    coverage: float
    reported: float


def measure(study: Study, *, surrogate: dict[str, Any] | None = None) -> Measures:
    """The three measures of the estimate that a study reports."""
    result = estimateOf(study, surrogate=surrogate)
    places = predictedBoundary(result)
    return Measures(
        distance=meanDistance(places),
        coverage=coverage(places),
        reported=meanDistance(reportedBoundary(result)),
    )


def responseAt(surrogate: Any, points: Sequence[Mapping[str, float]]) -> tuple[float, ...]:
    """The predictive probability of phase 1 at the points: the response, read through the
    link of the classifier."""
    prediction = surrogate.predict(list(points), PredictionConfig(through_link=True))
    return tuple(prediction.mean["phase"])


@pytest.fixture(scope="module")
def mapped() -> Study:
    """The study of the default recipe, with its whole budget spent."""
    return runStudy(STUDY_SEED, BUDGET)


@pytest.fixture(scope="module")
def baseline() -> list[Study]:
    """The random-design studies, one for each seed of the baseline, with the same budget."""
    return [runStudy(seed, BUDGET, policy=RANDOM_POLICY) for seed in RANDOM_SEEDS]


class TestTheScenario:
    def test_the_pressure_is_on_a_log_scale_and_the_outcome_is_binary(self) -> None:
        problem = studyConfig(STUDY_SEED)["problem"]
        parameters = {item["name"]: item for item in problem["search_space"]["parameters"]}

        assert parameters["p"]["scaling"] == "log"
        assert "scaling" not in parameters["t"]
        assert problem["outcomes"] == [{"name": "phase", "type": "binary"}]

    def test_the_circle_is_a_circle_in_the_encoded_space_and_not_in_natural_units(
        self,
    ) -> None:
        # One decade of pressure is a quarter of the encoded axis, so the same step on the two
        # axes in natural units is far from the same distance.
        assert encode({"t": 0.5, "p": 1.0}) == pytest.approx((0.5, 0.5))
        assert encode({"t": 0.5, "p": 0.01}) == pytest.approx((0.5, 0.0))
        assert encode({"t": 0.5, "p": 100.0}) == pytest.approx((0.5, 1.0))
        assert phase({"t": 0.5, "p": 1.0}) == 1
        assert phase({"t": 0.5, "p": 30.0}) == 0  # in natural units this is close to p = 1

    def test_the_labels_are_exact_and_the_boundary_is_where_the_circle_is(self) -> None:
        for u, v in BOUNDARY[::9]:
            assert distanceToBoundary(u, v) == pytest.approx(0.0, abs=1e-12)
        assert phase(decode(0.5, 0.5)) == 1
        assert phase(decode(0.05, 0.05)) == 0
        assert decode(*encode({"t": 0.3, "p": 4.0})) == pytest.approx({"t": 0.3, "p": 4.0})


class TestTheDefaultPolicy:
    def test_a_study_that_is_given_no_policy_takes_the_recipe_of_its_goal(
        self, mapped: Study
    ) -> None:
        assert "policy" not in studyConfig(STUDY_SEED)
        assert mapped.describe()["policy"]["origin"] == "recipe"

    def test_the_recipe_is_the_classifier_with_the_straddle(self, mapped: Study) -> None:
        parts = {c["kind"]: c["type"] for c in mapped.describe()["components"]}

        assert parts["surrogate"] == "variational_gp_classifier_v1"
        assert parts["acquisition"] == "straddle_v1"
        assert parts["design"] == "sobol_v1"

    def test_the_goal_has_the_default_level_of_a_binary_outcome(self, mapped: Study) -> None:
        assert "level" not in studyConfig(STUDY_SEED)["goal"]
        assert estimateOf(mapped).level == 0.5


class TestTheLoop:
    def test_the_budget_is_spent_one_ask_and_one_tell_at_a_time(self, mapped: Study) -> None:
        trials = mapped.trials()

        assert mapped.ask_count == len(trials) == BUDGET
        assert all(trial.state is TrialState.completed for trial in trials)

    def test_every_suggestion_is_inside_the_bounds(self, mapped: Study) -> None:
        for trial in mapped.trials():
            assert 0.0 <= trial.parameters["t"] <= 1.0
            assert PRESSURE[0] <= trial.parameters["p"] <= PRESSURE[1]

    def test_the_study_explores_the_decades_of_pressure_that_the_log_scale_makes_equal(
        self, mapped: Study
    ) -> None:
        pressures = [trial.parameters["p"] for trial in mapped.trials()]

        # On a linear scale 99% of the range of p is above 1.0, and a search would live there.
        # On the log scale the middle of the range is 1.0 and each decade is a quarter of it.
        below = sum(1 for p in pressures if p < 1.0) / len(pressures)
        decades = {math.floor(math.log10(p)) for p in pressures}
        assert 0.25 < below < 0.75
        assert decades >= {-2, -1, 0, 1}

    def test_the_model_phase_suggests_points_nearer_the_boundary_than_the_design(
        self, mapped: Study
    ) -> None:
        start = mapped.resolvedPolicyConfig()["model_phase_start"]
        near = [distanceToBoundary(*encode(trial.parameters)) for trial in mapped.trials()]

        assert 0 < start < BUDGET
        assert statistics.median(near[start:]) < statistics.median(near[:start]), (
            f"the model phase had a median distance to the boundary of "
            f"{statistics.median(near[start:]):.4f} and the design of "
            f"{statistics.median(near[:start]):.4f}"
        )

    def test_both_phases_were_observed(self, mapped: Study) -> None:
        labels = [
            trial.observation.values["phase"] for trial in mapped.trials() if trial.observation
        ]

        # A boundary between two phases cannot be learned from one of them.
        assert 0.25 < sum(labels) / len(labels) < 0.75


class TestAcceptance:
    def test_the_baseline_is_random_search_with_the_same_budget(
        self, baseline: list[Study]
    ) -> None:
        assert len(baseline) == len(RANDOM_SEEDS)
        for study, seed in zip(baseline, RANDOM_SEEDS, strict=True):
            assert study.toConfig()["policy"]["type"] == "random_policy_v1"
            assert study.seed == seed
            assert len(study.trials()) == BUDGET

    def test_the_predicted_boundary_is_nearer_than_the_stated_threshold(
        self, mapped: Study
    ) -> None:
        reached = measure(mapped).distance

        assert reached < MAX_MEAN_DISTANCE, (
            f"the mean distance of the predicted boundary to the true boundary is "
            f"{reached:.5f}, the bar is {MAX_MEAN_DISTANCE}"
        )

    def test_the_predicted_boundary_is_nearer_than_a_random_designs(
        self, mapped: Study, baseline: list[Study]
    ) -> None:
        reached = measure(mapped).distance
        random_distance = [measure(s, surrogate=BASELINE_SURROGATE).distance for s in baseline]
        median = statistics.median(random_distance)

        assert reached < median, (
            f"the study reached a mean distance of {reached:.5f} to the true boundary after "
            f"{BUDGET} evaluations, random design had a median of {median:.5f} over seeds "
            f"{RANDOM_SEEDS[0]} to {RANDOM_SEEDS[-1]} "
            f"(best of them {min(random_distance):.5f})"
        )

    def test_every_part_of_the_boundary_is_found_better_than_by_a_random_design(
        self, mapped: Study, baseline: list[Study]
    ) -> None:
        reached = measure(mapped).coverage
        random_coverage = [measure(s, surrogate=BASELINE_SURROGATE).coverage for s in baseline]
        median = statistics.median(random_coverage)

        assert reached < median, (
            f"the largest distance from the true boundary to the estimated one is "
            f"{reached:.5f}, random design had a median of {median:.5f} (best of them "
            f"{min(random_coverage):.5f})"
        )

    def test_the_boundary_that_the_estimate_reports_is_nearer_than_a_random_designs(
        self, mapped: Study, baseline: list[Study]
    ) -> None:
        reached = measure(mapped).reported
        median = statistics.median(
            measure(s, surrogate=BASELINE_SURROGATE).reported for s in baseline
        )

        assert reached < median, (
            f"the {BOUNDARY_POINTS} points that the estimate calls its boundary are at a mean "
            f"distance of {reached:.5f} from the true boundary, random design had a median of "
            f"{median:.5f}"
        )

    def test_the_candidates_that_the_estimate_is_sure_of_are_on_the_right_side(
        self, mapped: Study
    ) -> None:
        result = estimateOf(mapped)
        labelled = result.n_above + result.n_below
        wrong = misclassified(result)

        assert labelled > 0.5 * len(result.candidates)
        assert wrong <= MISCLASSIFIED_SHARE * labelled, (
            f"{wrong} of {labelled} labelled candidates are on the wrong side of the boundary"
        )


class TestPredictionsStateTheirSpace:
    POINTS = (decode(0.5, 0.5), decode(0.5, 0.8), decode(0.05, 0.05))

    def test_a_prediction_is_of_the_latent_function_unless_it_is_asked_through_the_link(
        self, mapped: Study
    ) -> None:
        prediction = mapped.surrogate().predict(list(self.POINTS))

        assert prediction.space == "latent"
        assert prediction.includes_observation_noise is False
        assert prediction.outcomes == ("phase",)

    def test_read_through_the_link_it_is_of_the_response_and_is_a_probability(
        self, mapped: Study
    ) -> None:
        prediction = mapped.surrogate().predict(
            list(self.POINTS), PredictionConfig(through_link=True)
        )

        assert prediction.space == "response"
        assert prediction.includes_observation_noise is False
        assert all(0.0 < p < 1.0 for p in prediction.mean["phase"])
        assert all(s >= 0.0 for s in prediction.std["phase"])

    def test_the_same_points_have_different_numbers_in_the_two_spaces(
        self, mapped: Study
    ) -> None:
        surrogate = mapped.surrogate()
        latent = surrogate.predict(list(self.POINTS))
        response = surrogate.predict(list(self.POINTS), PredictionConfig(through_link=True))

        # The latent mean is not bounded by 0 and 1, and the response is.
        assert latent.mean["phase"] != response.mean["phase"]
        assert any(not 0.0 < m < 1.0 for m in latent.mean["phase"])

    def test_the_noise_of_a_label_is_refused_because_a_label_has_none(
        self, mapped: Study
    ) -> None:
        with pytest.raises(ConfigError, match="observation noise"):
            mapped.surrogate().predict(
                list(self.POINTS), PredictionConfig(include_observation_noise=True)
            )

    def test_the_estimate_says_that_it_works_on_the_latent_function(
        self, mapped: Study
    ) -> None:
        result = estimateOf(mapped)

        assert result.space == "latent"
        assert result.level == 0.5

    def test_the_estimate_gives_the_level_of_the_goal_and_the_level_on_the_latent_function(
        self, mapped: Study
    ) -> None:
        result = estimateOf(mapped)

        # Under the probit link a probability of 0.5 is the latent value 0.
        assert result.latent_level == pytest.approx(0.0, abs=1e-12)
        assert result.latent_level == mapped.surrogate().latentLevel(result.level)


class TestTheLevelIsReadInTwoSpaces:
    def test_a_level_that_is_a_probability_becomes_a_threshold_on_the_latent_function(
        self, mapped: Study
    ) -> None:
        surrogate = mapped.surrogate()
        levels = [0.1, 0.25, 0.5, 0.75, 0.9]

        thresholds = [surrogate.latentLevel(level) for level in levels]

        assert thresholds[2] == pytest.approx(0.0, abs=1e-12)
        assert thresholds == sorted(thresholds)  # the link is increasing
        assert thresholds[0] == pytest.approx(-thresholds[-1])  # and the probit is symmetric
        assert thresholds[-1] == pytest.approx(1.2815515655446004, rel=1e-6)

    def test_a_level_outside_the_open_interval_is_refused_for_a_classifier(
        self, mapped: Study
    ) -> None:
        for level in (0.0, 1.0, 1.5, -0.2):
            with pytest.raises(ConfigError):
                mapped.surrogate().latentLevel(level)

    def test_at_the_boundary_that_the_estimate_reports_the_response_is_the_level(
        self, mapped: Study
    ) -> None:
        result = estimateOf(mapped)
        points = [dict(point.parameters) for point in result.boundary]

        response = responseAt(mapped.surrogate(), points)

        # The latent mean at these points is nearest to the latent level, which is the image of
        # the level, so read through the link they are the level.
        assert all(abs(p - result.level) < PROBABILITY_AT_BOUNDARY for p in response)

    def test_inside_the_circle_the_response_is_above_the_level_and_outside_it_is_below(
        self, mapped: Study
    ) -> None:
        surrogate = mapped.surrogate()
        inside = [decode(0.5, 0.5), decode(0.45, 0.55), decode(0.55, 0.45)]
        outside = [decode(0.05, 0.05), decode(0.95, 0.95), decode(0.05, 0.95)]

        assert all(p > 0.5 + PROBABILITY_MARGIN for p in responseAt(surrogate, inside))
        assert all(p < 0.5 - PROBABILITY_MARGIN for p in responseAt(surrogate, outside))

    def test_the_latent_mean_has_the_sign_that_the_response_has_around_the_level(
        self, mapped: Study
    ) -> None:
        surrogate = mapped.surrogate()
        points = [decode(0.5, 0.5), decode(0.05, 0.05)]

        latent = surrogate.predict(points).mean["phase"]

        assert latent[0] > surrogate.latentLevel(0.5) > latent[1]


class TestAnalyze:
    def test_it_returns_the_level_set_estimate_of_the_goal_with_no_argument(
        self, mapped: Study
    ) -> None:
        results = mapped.analyze()

        assert len(results) == 1
        result = results[0]
        assert isinstance(result, LevelSetEstimateResult)
        assert result.analysis == "level_set_estimate_v1"
        assert result.history_version == mapped.history_version
        assert result.outcome == "phase"
        assert result.candidate_source == "grid"
        assert len(result.candidates) == GRID_SIZE**2

    def test_it_gives_the_estimate_with_its_defaults_by_name(self, mapped: Study) -> None:
        result = mapped.analyze("level_set_estimate_v1")

        assert isinstance(result, LevelSetEstimateResult)
        assert result.candidate_source == "sample"
        assert result.space == "latent"

    def test_the_same_state_gives_the_same_estimate(self, mapped: Study) -> None:
        assert mapped.analyze() == mapped.analyze()


class TestSaveAndReload:
    @pytest.mark.parametrize("file_name", ["uc05.json", "uc05.yaml"])
    def test_the_resolved_configuration_is_written_and_read_back_as_the_same_study(
        self, mapped: Study, tmp_path: Path, file_name: str
    ) -> None:
        path = tmp_path / file_name

        writeConfig(path, mapped.toConfig())
        reloaded = Study.fromConfig(readConfig(path))

        assert reloaded.toConfig() == mapped.toConfig()
        assert reloaded.seed == STUDY_SEED
        parameters = {
            item["name"]: item
            for item in reloaded.toConfig()["problem"]["search_space"]["parameters"]
        }
        assert parameters["p"]["scaling"] == "log"


class TestTheExample:
    def test_the_example_runs_from_configuration_and_prints_its_report(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spec = importlib.util.spec_from_file_location("uc05_phase_boundary", EXAMPLE)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        # A module with a dataclass must be in `sys.modules` while it is executed, and the
        # entry is removed again when the test is over.
        monkeypatch.setitem(sys.modules, "uc05_phase_boundary", module)
        spec.loader.exec_module(module)

        module.main(budget=12, baseline_seeds=(1, 2))

        report = capsys.readouterr().out
        for expected in ("UC-5", "latent", "response", "random design", "log scale"):
            assert expected in report
