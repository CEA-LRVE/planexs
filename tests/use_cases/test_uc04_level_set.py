"""UC-4: level-set estimation of a continuous outcome, in one and in two dimensions (roadmap
task P9-04; specification 7, FR20).

The scenarios are studies as a caller gives them: a configuration (a search space, one
continuous outcome, a level-set goal) and nothing else. No policy is named, so each study takes
the first compatible recipe of its goal, which for a continuous level set is the exact GP with
the straddle acquisition (specification 5.9, roadmap task P6-08). The test drives the study
through the loop of specification 5.2 (ask, evaluate, tell) on a function whose level set is
known in closed form, asks `Study.shouldStop` after every tell, and compares what it finds
with a random design, which is the registered `random_policy_v1` policy written into the same
configuration (FR27). No component class is imported: everything is selected by name, so the
test also stands for the rule that a use case runs from configuration plus registered
components (specification 7.2).

The two scenarios, each a function with a level set that is known exactly:

- **one dimension**: `f(x) = sin(4 pi x)` on [0, 1] at the level 0.5, whose level set is the
  four points 1/24, 5/24, 13/24 and 17/24;
- **two dimensions**: `f(x1, x2) = (x1 - 0.2)^2 + (x2 + 0.1)^2` on [-1, 1]^2 at the level 0.4,
  whose level set is the circle of radius sqrt(0.4) centred on (0.2, -0.1).

What is checked, in the order of the card:

- the default recipe is what runs, and its acquisition is the straddle;
- the loop spends its budget one ask and one tell at a time, inside the bounds;
- `level_set_resolved_v1` stops the run, before the largest budget that the scenario allows,
  and the level set that it declared resolved is resolved: no candidate that the estimate
  labels as above or below is on the wrong side of the true level set;
- the estimated boundary is closer to the true level set than that of a random design with the
  same number of evaluations, by median over the stated seeds, in three ways that the card
  calls "the distance between the estimated boundary points and the true level set": the mean
  distance of the boundary that the model predicts (below), the mean distance of the points
  that the estimate itself calls its boundary, and how far the true level set is from the
  estimated one (every part of it is found, not only one);
- the model phase puts its suggestions nearer the level set than the design does;
- `Study.analyze` returns the level-set estimate by default and by name, and the resolved
  configuration of the study, with its criterion, is written to a file and read back as the
  same study.

**The estimated boundary.** The estimate (`level_set_estimate_v1`) has a field `boundary`: the
candidates whose mean is nearest to the level. It is a good output for a reader, but a poor
measure of how well a level set is found. On a fine grid the nearest candidates are neighbours
of the one crossing that the mean hits most closely, so they say nothing about the others, and
on a sample they stop improving at the spacing of the sample. So the test measures the
boundary that the model predicts, from the same estimate: wherever the predicted mean crosses
the level between two neighbouring candidates of a regular grid, the crossing is placed by
linear interpolation. Those points cover the whole predicted level set and are not limited by
the spacing of the grid. The boundary of the estimate is checked too, as the card says, and
every number is stated below.

What is not checked: the noisy case (the evaluations are exact, so the model's noise is
inferred and small) and a level set of a binary outcome, which is UC-5 (roadmap task P9-05).
"""

from __future__ import annotations

import copy
import importlib.util
import math
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from planexs.analyses.LevelSetEstimateResult import LevelSetEstimateResult
from planexs.core.configFiles import readConfig, writeConfig
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.stopping.StopDecision import StopDecision
from planexs.study.Study import Study
from planexs.study.StudyStopDecision import StudyStopDecision

# ---------------------------------------------------------------------------------------------
# The acceptance numbers, and how they were chosen.
#
# **Budget.** There is none to choose: the run stops when `level_set_resolved_v1` says that the
# level set is resolved, and each random design gets as many evaluations as the run used. The
# criterion fires when the share of uncertain candidates (the estimate's own band, 1.96
# standard deviations wide, on a regular grid) is below a threshold, and the threshold is the
# one number that the caller has to write down: 0.03 in one dimension (1001 candidates) and
# 0.05 in two (61 x 61 = 3721). They were read off how that share falls as evaluations are
# added, and were not tuned afterwards. The largest budget, 40, is more than twice what any run
# used and is there to end a run that never resolves.
#
# **Measured**, for the study seeds 0 to 9 of each scenario, against the median of the 15
# random designs of the seeds 1 to 15 with the same number of evaluations:
#
# - one dimension: the criterion stopped every run, after 13 or 14 evaluations (the design is
#   the first 5), with a share of uncertain candidates between 0.024 and 0.030 and no candidate
#   on the wrong side. The mean distance of the predicted boundary to the level set was
#   0.00011 to 0.00066, against a median of 0.00204 for 14 random evaluations (0.00368 for 13):
#   a factor of 3.3 to 19.1. How far the level set is from the estimate (its coverage) was
#   better by a factor of 3.9 to 24.5, and the mean distance of the points that the estimate
#   reports as its boundary by 1.9 to 3.5.
# - two dimensions: it stopped every run after 18 or 19 evaluations, with a share between
#   0.040 and 0.049. In nine runs no candidate was on the wrong side, and in the tenth one of
#   3,550 labelled candidates was, so the test bounds the share of such candidates and does
#   not ask for none. The distance was 0.0054 to 0.0110 against a median of 0.0139 to 0.0171
#   (a factor of 1.3 to 3.2), the coverage better by 1.5 to 2.7, the reported boundary by 1.4
#   to 4.9.
#
# All 20 runs of the study beat the median of the random designs in all three measures, so the
# seed that the test uses, 0, is not a lucky one: its factors are 19.1, 24.5 and 2.5 in one
# dimension, and 2.7, 2.7 and 3.9 in two. The claim is about the median, as in UC-1: the best
# of 15 random designs is sometimes better than the study, and that is not a failure.
#
# The model phase is nearer the level set than the design in all 20 runs, but in one of them
# (one dimension, seed 2) by a hair, 0.0417 against 0.0425 as a median distance; at seed 0 it
# is 0.0145 against 0.0519 and 0.0267 against 0.3106.
# ---------------------------------------------------------------------------------------------

#: The largest share of the labelled candidates (those that are not uncertain) that may be on
#: the wrong side of the true level set when the criterion has declared it resolved. The
#: estimate's band is 1.96 standard deviations wide, so a calibrated model could be wrong about
#: up to 2.5% of them; the measured share was never above 0.03%. A run that stopped too early
#: would be wrong about several in a hundred.
MISCLASSIFIED_SHARE = 0.005

#: The seed of the planexs study of each scenario. A seed keys everything that is random in a
#: run, so a run is a function of its seed alone (the evaluations are exact).
STUDY_SEED = 0

#: The seeds of the random-design runs: none is the seed of the planexs study. Fifteen, an odd
#: number, so that the median is the result of an actual run.
RANDOM_SEEDS = tuple(range(1, 16))

#: The policy of the baseline, written into the configuration of its studies by name.
RANDOM_POLICY = {"type": "random_policy_v1"}

#: The surrogate that the analyses of a random-design study read: that study has no model of
#: its own, so the same exact GP that the default recipe uses is named for the analysis. The
#: baseline and the study are then estimated with the same model and the same candidates, and
#: what differs is the points at which the function was evaluated.
BASELINE_SURROGATE = {"type": "single_task_gp_v1"}

EXAMPLE = Path(__file__).parents[2] / "examples" / "uc04_level_set.py"


@dataclass(frozen=True)
class Scenario:
    """A function with a known level set, and everything that follows from knowing it."""

    #: The name of the scenario, as pytest shows it.
    name: str
    #: The parameters, each as `(name, lower bound, upper bound)`.
    parameters: tuple[tuple[str, float, float], ...]
    #: The level of the goal.
    level: float
    #: The function, called with the parameters by keyword.
    function: Callable[..., float]
    #: The distance of a point to the true level set.
    distance: Callable[[Mapping[str, float]], float]
    #: Points of the true level set, spread over all of it, for the coverage.
    level_set: tuple[Mapping[str, float], ...]
    #: The number of grid points on each axis of the candidates of the estimate.
    grid_size: int
    #: The share of uncertain candidates below which `level_set_resolved_v1` stops the run.
    threshold: float
    #: The largest number of evaluations that the scenario allows before it gives up.
    max_budget: int

    def grid(self) -> list[dict[str, float]]:
        """The candidates of the estimate: a regular grid over the search space."""
        axes = [
            [lower + (upper - lower) * i / (self.grid_size - 1) for i in range(self.grid_size)]
            for _, lower, upper in self.parameters
        ]
        points: list[dict[str, float]] = [{}]
        for (name, _, _), values in zip(self.parameters, axes, strict=True):
            points = [{**point, name: value} for point in points for value in values]
        return points

    def estimate(self) -> dict[str, Any]:
        """The configuration of the estimate that the study reports and that the criterion
        reads: the level-set estimate, on the grid."""
        return {
            "type": "level_set_estimate_v1",
            "grid": self.grid(),
            "n_boundary_points": BOUNDARY_POINTS,
        }


#: How many candidates the estimate calls its boundary.
BOUNDARY_POINTS = 16

#: Where `sin(4 pi x)` is 0.5 on [0, 1]: `4 pi x` is pi/6 or 5 pi/6, plus a whole turn or two.
_CROSSINGS = (1 / 24, 5 / 24, 13 / 24, 17 / 24)


def _sine(x: float) -> float:
    return math.sin(4.0 * math.pi * x)


def _sineDistance(point: Mapping[str, float]) -> float:
    return min(abs(point["x"] - crossing) for crossing in _CROSSINGS)


_CENTRE = (0.2, -0.1)
_LEVEL_2D = 0.4
_RADIUS = math.sqrt(_LEVEL_2D)


def _bowl(x1: float, x2: float) -> float:
    return (x1 - _CENTRE[0]) ** 2 + (x2 - _CENTRE[1]) ** 2


def _bowlDistance(point: Mapping[str, float]) -> float:
    return abs(math.hypot(point["x1"] - _CENTRE[0], point["x2"] - _CENTRE[1]) - _RADIUS)


SCENARIOS: dict[str, Scenario] = {
    "1d": Scenario(
        name="1d",
        parameters=(("x", 0.0, 1.0),),
        level=0.5,
        function=_sine,
        distance=_sineDistance,
        level_set=tuple({"x": crossing} for crossing in _CROSSINGS),
        grid_size=1001,
        threshold=0.03,
        max_budget=40,
    ),
    "2d": Scenario(
        name="2d",
        parameters=(("x1", -1.0, 1.0), ("x2", -1.0, 1.0)),
        level=_LEVEL_2D,
        function=_bowl,
        distance=_bowlDistance,
        level_set=tuple(
            {
                "x1": _CENTRE[0] + _RADIUS * math.cos(2.0 * math.pi * k / 72),
                "x2": _CENTRE[1] + _RADIUS * math.sin(2.0 * math.pi * k / 72),
            }
            for k in range(72)
        ),
        grid_size=61,
        threshold=0.05,
        max_budget=40,
    ),
}


def studyConfig(
    scenario: Scenario, seed: int, *, policy: dict[str, Any] | None = None, stop: bool = True
) -> dict[str, Any]:
    """The configuration of a study of the scenario: the problem, the level-set goal, the
    estimate that the study reports, a seed and, for the baseline, a policy and no criterion,
    and for the study, the criterion that stops the run.

    Args:
        scenario: The scenario.
        seed: The seed of the study.
        policy: The configuration of a policy by name, or `None` for the default recipe.
        stop: Whether to give the study the `level_set_resolved_v1` criterion.
    """
    estimate = scenario.estimate()
    config: dict[str, Any] = {
        "problem": {
            "search_space": {
                "parameters": [
                    {"type": "range", "name": name, "bounds": [lower, upper]}
                    for name, lower, upper in scenario.parameters
                ]
            },
            "outcomes": [{"name": "y", "type": "continuous"}],
        },
        "goal": {"type": "level_set_v1", "outcome": "y", "level": scenario.level},
        "analyses": [estimate],
        "seed": seed,
    }
    if policy is not None:
        config["policy"] = copy.deepcopy(policy)
    if stop:
        config["stopping"] = [
            {
                "type": "level_set_resolved_v1",
                "uncertain_fraction_threshold": scenario.threshold,
                "estimate": estimate,
            }
        ]
    return config


def evaluate(scenario: Scenario, study: Study) -> None:
    """Asks the study for one point, evaluates the function there and tells the study."""
    (trial,) = study.ask(1)
    study.tell(trial.id, {"y": scenario.function(**trial.parameters)})


@dataclass(frozen=True)
class Run:
    """A study that the criterion stopped, or that spent the largest budget, with what
    `shouldStop` said after each evaluation."""

    study: Study
    decisions: tuple[StudyStopDecision, ...]


def runUntilResolved(scenario: Scenario, seed: int) -> Run:
    """Builds a study from its configuration and runs the loop of ask, tell and shouldStop on
    it, until the criterion says to stop or the scenario's largest budget is spent."""
    study = Study.fromConfig(studyConfig(scenario, seed))
    decisions: list[StudyStopDecision] = []
    for _ in range(scenario.max_budget):
        evaluate(scenario, study)
        decisions.append(study.shouldStop())
        if decisions[-1].stop:
            break
    return Run(study, tuple(decisions))


def runRandom(scenario: Scenario, seed: int, budget: int) -> Study:
    """A study that is given random search as its policy, with `budget` evaluations."""
    study = Study.fromConfig(studyConfig(scenario, seed, policy=RANDOM_POLICY, stop=False))
    for _ in range(budget):
        evaluate(scenario, study)
    return study


def estimateOf(
    study: Study, *, surrogate: dict[str, Any] | None = None
) -> LevelSetEstimateResult:
    """The level-set estimate that the study is configured to report, from its model or, for
    a study with none, from `surrogate`."""
    (result,) = study.analyze() if surrogate is None else study.analyze(surrogate=surrogate)
    assert isinstance(result, LevelSetEstimateResult)
    return result


def predictedBoundary(
    scenario: Scenario, result: LevelSetEstimateResult
) -> list[dict[str, float]]:
    """The boundary that the model predicts: where the mean crosses the level between two
    neighbouring candidates of the grid, the crossing placed by linear interpolation.

    The candidates are a regular grid, and each one is found by the index of its position, so
    the neighbours along every axis are known. The mean is that of the latent function, which
    for a continuous outcome is the function itself.
    """
    steps = scenario.grid_size - 1
    names = [name for name, _, _ in scenario.parameters]
    index: dict[tuple[int, ...], tuple[Mapping[str, Any], float]] = {}
    for candidate in result.candidates:
        key = tuple(
            round((candidate.parameters[name] - lower) / (upper - lower) * steps)
            for name, lower, upper in scenario.parameters
        )
        index[key] = (candidate.parameters, candidate.mean - result.latent_level)
    points: list[dict[str, float]] = []
    for key, (here, gap) in index.items():
        for axis in range(len(names)):
            neighbour = index.get((*key[:axis], key[axis] + 1, *key[axis + 1 :]))
            if neighbour is None:
                continue
            there, next_gap = neighbour
            if gap == 0.0 or gap * next_gap < 0.0:
                share = 0.0 if gap == next_gap else gap / (gap - next_gap)
                points.append(
                    {
                        name: float(here[name])
                        + share * (float(there[name]) - float(here[name]))
                        for name in names
                    }
                )
    return points


def meanDistance(scenario: Scenario, points: Sequence[Mapping[str, float]]) -> float:
    """The mean distance of the points to the true level set, or infinity if there is none."""
    if not points:
        return math.inf
    return statistics.fmean(scenario.distance(point) for point in points)


def coverage(scenario: Scenario, points: Sequence[Mapping[str, float]]) -> float:
    """How far the true level set is from the points: the largest distance from a point of the
    level set to the nearest of `points`, or infinity if there is none."""
    if not points:
        return math.inf
    names = [name for name, _, _ in scenario.parameters]

    def apart(a: Mapping[str, float], b: Mapping[str, float]) -> float:
        return math.sqrt(sum((a[name] - b[name]) ** 2 for name in names))

    return max(min(apart(target, point) for point in points) for target in scenario.level_set)


def misclassified(scenario: Scenario, result: LevelSetEstimateResult) -> int:
    """The number of candidates that the estimate puts on one side of the level, when the
    function puts them on the other. An uncertain candidate is not a claim, so it is not
    counted."""
    wrong = 0
    for candidate in result.candidates:
        value = scenario.function(**candidate.parameters)
        if (candidate.label == "above" and value < scenario.level) or (
            candidate.label == "below" and value > scenario.level
        ):
            wrong += 1
    return wrong


def completed(study: Study) -> list[Trial]:
    """The completed trials of a study, in order."""
    return [trial for trial in study.trials() if trial.state is TrialState.completed]


@pytest.fixture(scope="module", params=sorted(SCENARIOS))
def scenario(request: pytest.FixtureRequest) -> Scenario:
    """Each scenario in turn: every test below runs for the one-dimensional and for the
    two-dimensional function."""
    return SCENARIOS[request.param]


@pytest.fixture(scope="module")
def resolved(scenario: Scenario) -> Run:
    """The study of the default recipe, run until the criterion stops it."""
    return runUntilResolved(scenario, STUDY_SEED)


@pytest.fixture(scope="module")
def baseline(scenario: Scenario, resolved: Run) -> list[Study]:
    """The random-design studies, one for each seed of the baseline, with as many evaluations
    as the study that the criterion stopped."""
    budget = len(resolved.study.trials())
    return [runRandom(scenario, seed, budget) for seed in RANDOM_SEEDS]


class TestTheDefaultPolicy:
    def test_a_study_that_is_given_no_policy_takes_a_recipe_of_its_goal(
        self, scenario: Scenario, resolved: Run
    ) -> None:
        assert "policy" not in studyConfig(scenario, STUDY_SEED)
        assert resolved.study.describe()["policy"]["origin"] == "recipe"

    def test_the_recipe_looks_for_the_level_with_the_straddle_on_an_exact_gp(
        self, resolved: Run
    ) -> None:
        parts = {c["kind"]: c["type"] for c in resolved.study.describe()["components"]}

        assert parts["acquisition"] == "straddle_v1"
        assert parts["surrogate"] == "single_task_gp_v1"
        assert parts["design"] == "sobol_v1"

    def test_it_designs_first_and_then_fits_a_model(self, resolved: Run) -> None:
        study = resolved.study
        start = study.resolvedPolicyConfig()["model_phase_start"]
        budget = len(study.trials())

        phases = [trial.metadata["phase"] for trial in study.trials()]

        assert 0 < start < budget
        assert phases == ["design"] * start + ["model"] * (budget - start)


class TestTheLoop:
    def test_the_budget_is_spent_one_ask_and_one_tell_at_a_time(self, resolved: Run) -> None:
        study = resolved.study
        trials = study.trials()

        assert study.ask_count == len(trials) == len(resolved.decisions)
        assert [trial.id for trial in trials] == list(range(len(trials)))
        assert all(trial.state is TrialState.completed for trial in trials)

    def test_every_suggestion_is_inside_the_bounds(
        self, scenario: Scenario, resolved: Run
    ) -> None:
        for trial in resolved.study.trials():
            for name, lower, upper in scenario.parameters:
                assert lower <= trial.parameters[name] <= upper

    def test_the_model_phase_suggests_points_nearer_the_level_set_than_the_design(
        self, scenario: Scenario, resolved: Run
    ) -> None:
        study = resolved.study
        start = study.resolvedPolicyConfig()["model_phase_start"]
        near = [scenario.distance(trial.parameters) for trial in study.trials()]

        # A space-filling design knows nothing of the function, and the straddle goes where the
        # model is uncertain about the level. The median compares the phases as wholes.
        assert statistics.median(near[start:]) < statistics.median(near[:start]), (
            f"the model phase had a median distance to the level set of "
            f"{statistics.median(near[start:]):.4f} and the design of "
            f"{statistics.median(near[:start]):.4f}"
        )


class TestTheCriterionStopsTheRun:
    def test_it_is_the_criterion_that_stops_the_run_before_the_largest_budget(
        self, scenario: Scenario, resolved: Run
    ) -> None:
        last = resolved.decisions[-1]

        assert last.stop is True
        assert len(resolved.decisions) < scenario.max_budget
        assert [d.criterion for d in last.decisions] == ["level_set_resolved_v1"]
        assert "so the level set is resolved" in last.reason

    def test_every_earlier_answer_was_to_continue_and_gave_a_reason(
        self, resolved: Run
    ) -> None:
        earlier = resolved.decisions[:-1]

        assert earlier  # the criterion does not fire on the first evaluation
        assert all(decision.stop is False for decision in earlier)
        assert all(decision.reason.strip() for decision in earlier)

    def test_it_does_not_stop_while_the_model_is_flagged_low_data(self, resolved: Run) -> None:
        # The surrogate flags a fit on fewer than 5 observations (its own setting); the
        # criterion cannot end a study on such a fit, so the study has at least that many.
        assert len(resolved.study.trials()) >= 5
        assert "low-data" not in resolved.decisions[-1].reason

    def test_a_threshold_that_is_too_loose_still_waits_for_a_model_that_can_be_trusted(
        self, scenario: Scenario
    ) -> None:
        # With the threshold 1.0 the criterion fires as soon as any candidate is decided, which
        # a model fitted to two points does at once. The surrogate flags a fit on fewer than 5
        # observations as low-data, and the criterion does not end a study on such a fit.
        config = studyConfig(scenario, STUDY_SEED)
        config["stopping"][0]["uncertain_fraction_threshold"] = 1.0
        study = Study.fromConfig(config)
        answers: list[StudyStopDecision] = []
        while not (answers and answers[-1].stop):
            evaluate(scenario, study)
            answers.append(study.shouldStop())

        assert len(study.trials()) == 5
        assert all("cannot be made yet" in a.reason for a in answers[:1])
        assert all("flags as low-data" in a.reason for a in answers[1:-1])
        assert "low-data" not in answers[-1].reason

    def test_the_level_set_that_it_declared_resolved_is_resolved(
        self, scenario: Scenario, resolved: Run
    ) -> None:
        result = estimateOf(resolved.study)
        labelled = result.n_above + result.n_below
        wrong = misclassified(scenario, result)

        # The criterion judged the estimate by its share of uncertain candidates. What that is
        # worth is whether the candidates that the estimate is sure of are on the right side.
        assert result.fraction_uncertain < scenario.threshold
        assert labelled > 0.9 * len(result.candidates)
        assert wrong <= MISCLASSIFIED_SHARE * labelled, (
            f"{wrong} of {labelled} labelled candidates are on the wrong side of the level set"
        )

    def test_the_decision_names_the_history_it_was_made_on(self, resolved: Run) -> None:
        last: StopDecision = resolved.decisions[-1].decisions[0]

        assert last.history_version == resolved.study.history_version


class TestAcceptance:
    def test_the_baseline_is_random_search_with_the_same_budget(
        self, resolved: Run, baseline: list[Study]
    ) -> None:
        budget = len(resolved.study.trials())

        assert len(baseline) == len(RANDOM_SEEDS)
        for study, seed in zip(baseline, RANDOM_SEEDS, strict=True):
            assert study.toConfig()["policy"]["type"] == "random_policy_v1"
            assert study.seed == seed
            assert len(completed(study)) == budget

    def test_the_predicted_boundary_is_nearer_the_level_set_than_a_random_designs(
        self, scenario: Scenario, resolved: Run, baseline: list[Study]
    ) -> None:
        reached = meanDistance(
            scenario, predictedBoundary(scenario, estimateOf(resolved.study))
        )
        random_distance = [
            meanDistance(
                scenario,
                predictedBoundary(scenario, estimateOf(study, surrogate=BASELINE_SURROGATE)),
            )
            for study in baseline
        ]
        median = statistics.median(random_distance)

        assert reached < median, (
            f"the study reached a mean distance of {reached:.5f} to the level set after "
            f"{len(resolved.study.trials())} evaluations, random design had a median of "
            f"{median:.5f} over seeds {RANDOM_SEEDS[0]} to {RANDOM_SEEDS[-1]} (best of them "
            f"{min(random_distance):.5f})"
        )

    def test_every_part_of_the_level_set_is_found_better_than_by_a_random_design(
        self, scenario: Scenario, resolved: Run, baseline: list[Study]
    ) -> None:
        reached = coverage(scenario, predictedBoundary(scenario, estimateOf(resolved.study)))
        random_coverage = [
            coverage(
                scenario,
                predictedBoundary(scenario, estimateOf(study, surrogate=BASELINE_SURROGATE)),
            )
            for study in baseline
        ]
        median = statistics.median(random_coverage)

        assert reached < median, (
            f"the largest distance from the level set to the estimated boundary is "
            f"{reached:.5f}, random design had a median of {median:.5f} (best of them "
            f"{min(random_coverage):.5f})"
        )

    def test_the_boundary_that_the_estimate_reports_is_nearer_than_a_random_designs(
        self, scenario: Scenario, resolved: Run, baseline: list[Study]
    ) -> None:
        def reported(study: Study, surrogate: dict[str, Any] | None = None) -> float:
            boundary = [p.parameters for p in estimateOf(study, surrogate=surrogate).boundary]
            assert len(boundary) == BOUNDARY_POINTS
            return meanDistance(scenario, boundary)

        reached = reported(resolved.study)
        median = statistics.median(reported(study, BASELINE_SURROGATE) for study in baseline)

        assert reached < median, (
            f"the {BOUNDARY_POINTS} points that the estimate calls its boundary are at a mean "
            f"distance of {reached:.5f} from the level set, random design had a median of "
            f"{median:.5f}"
        )


class TestAnalyze:
    def test_it_returns_the_level_set_estimate_of_the_goal_with_no_argument(
        self, scenario: Scenario, resolved: Run
    ) -> None:
        results = resolved.study.analyze()

        assert len(results) == 1
        result = results[0]
        assert isinstance(result, LevelSetEstimateResult)
        assert result.analysis == "level_set_estimate_v1"
        assert result.history_version == resolved.study.history_version
        assert result.outcome == "y" and result.level == scenario.level
        assert result.candidate_source == "grid"
        assert len(result.candidates) == scenario.grid_size ** len(scenario.parameters)

    def test_it_gives_the_estimate_with_its_defaults_by_name(
        self, scenario: Scenario, resolved: Run
    ) -> None:
        result = resolved.study.analyze("level_set_estimate_v1")

        assert isinstance(result, LevelSetEstimateResult)
        assert result.candidate_source == "sample"
        assert result.n_above + result.n_below + result.n_uncertain == len(result.candidates)

    def test_the_same_state_gives_the_same_estimate(self, resolved: Run) -> None:
        assert resolved.study.analyze() == resolved.study.analyze()


class TestSaveAndReload:
    @pytest.mark.parametrize("file_name", ["uc04.json", "uc04.yaml"])
    def test_the_resolved_configuration_is_written_and_read_back_as_the_same_study(
        self, resolved: Run, tmp_path: Path, file_name: str
    ) -> None:
        path = tmp_path / file_name

        writeConfig(path, resolved.study.toConfig())
        reloaded = Study.fromConfig(readConfig(path))

        assert reloaded.toConfig() == resolved.study.toConfig()
        assert reloaded.seed == STUDY_SEED
        # The file holds the criterion that stopped the run, with the estimate nested in it in
        # full, so a later release that changes a default does not change this study.
        stopping = reloaded.toConfig()["stopping"]
        assert [item["type"] for item in stopping] == ["level_set_resolved_v1"]
        assert stopping[0]["estimate"]["type"] == "level_set_estimate_v1"


class TestTheExample:
    def test_the_example_runs_from_configuration_and_prints_its_report(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spec = importlib.util.spec_from_file_location("uc04_level_set", EXAMPLE)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        # A module with a dataclass must be in `sys.modules` while it is executed, and the
        # entry is removed again when the test is over.
        monkeypatch.setitem(sys.modules, "uc04_level_set", module)
        spec.loader.exec_module(module)

        module.main(baseline_seeds=(1, 2))

        report = capsys.readouterr().out
        for expected in (
            "UC-4",
            "one dimension",
            "two dimensions",
            "random design",
            "resolved",
        ):
            assert expected in report
