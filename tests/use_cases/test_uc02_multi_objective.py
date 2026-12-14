"""UC-2: multi-objective optimization of two outcomes with a known Pareto front, without and
with weights (roadmap task P9-02; specification 7, FR2).

The scenario is a study as a caller gives it: a configuration (a search space of two
parameters, two continuous outcomes, an optimize goal that minimizes one outcome and maximizes
the other) and nothing else. It names no policy, so the study takes the first compatible recipe
of its goal, which is the default policy (FR4). Two goals are run on the same problem:

- **without weights** the outcomes are a Pareto problem. The goal's second recipe is taken (the
  one with the noisy expected hypervolume improvement), and the answer is a front of
  trade-offs, which the `pareto_front_v1` analysis returns;
- **with weights** the outcomes are one scalar preference. The goal's first recipe is taken
  (the one with the noisy expected improvement, of the weighted sum), and the answer is one
  best point, which the default analysis returns. A goal with weights has a best point and no
  front, so the Pareto analysis does not apply to it (roadmap task P7-03, decision 2), and its
  answer is judged by the weighted value and not by the hypervolume.

The test drives each study through the loop of specification 5.2 (ask, evaluate, tell) and
compares what it finds with random search, which is the registered `random_policy_v1` policy
written into the same configuration (FR27). No component class is imported: everything is
selected by name, and the studies are built from configuration alone, so the test also stands
for the rule that a use case runs from configuration plus registered components (specification
7.2).

What is checked, in the order of the card:

- the problem has the front that is claimed, and the hypervolume that the test computes is the
  closed form for that front (the test's own measuring stick is checked first);
- the recipe that runs is the one that fits the goal, with its design phase and its model
  phase, and the budget is spent as the loop says;
- `Study.analyze("pareto_front_v1")` returns exactly the non-dominated completed trials, each
  objective in its direction (checked against the history, not against the analysis);
- for the weighted goal, `Study.analyze` returns the trial with the best weighted value, and
  the weights steer the search: a heavy weight on cost finds a cheap point and a light one a
  costly point, where the optimum of each is known;
- the acceptance: after the budget, the hypervolume reached beats the one of random search at
  the same budget over the stated seeds, and so does the weighted value (the numbers are
  below).

What is not part of this use case: saving and reloading the study (that is UC-1), and noisy
outcomes (the card asks for two outcomes with a known front, and a noise-free evaluation is
what lets the test compare the points with that front exactly).
"""

from __future__ import annotations

import copy
import importlib.util
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from planexs.analyses.BestPointResult import BestPointResult
from planexs.analyses.ParetoFrontResult import ParetoFrontResult
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.study.Study import Study

# ---------------------------------------------------------------------------------------------
# The acceptance numbers, and how they were chosen.
#
# The criterion is the card's, with no tolerance: after BUDGET evaluations, what the studies
# that take the default policy reach is strictly above what random search reaches at the same
# budget, both as a median over seeds. For the goal without weights it is the hypervolume of
# the points that were evaluated; for the goal with weights it is the weighted value of the
# best point. The scenario and every number below were fixed for what they exercise, before the
# studies were run; the measurements below were made afterwards, with the functions of this
# module, and none was changed to make a result pass.
#
# - The problem is the first problem of Zitzler, Deb and Thiele (2000, "ZDT1") with two
#   parameters, in the units of a cost and a score: cost = x1, to be minimized, and score = 1 -
#   g (1 - sqrt(x1 / g)) with g = 1 + 9 x2, to be maximized. The best score that a cost allows
#   is reached at x2 = 0 and is sqrt(cost), so the Pareto front is the curve score = sqrt(cost)
#   for a cost between 0 and 1, from (0, 0) to (1, 1), and it is known in closed form. One
#   outcome is minimized and the other maximized, so that a sign that is wrong in one of the
#   components cannot hide behind two outcomes that agree. The 9 is the one of ZDT1: the score
#   falls fast when x2 moves away from 0, so most of the box is far from the front, and random
#   search finds few points near it.
# - REFERENCE = (cost 1.1, score -0.1) is the worst result that still counts, 10 % past the two
#   ends of the front (1, 0) in each outcome, as is usual for the hypervolume. The points that
#   are not better than it in both outcomes add nothing. The hypervolume of the whole front is
#   then 2/3 + 0.1 + 0.1 * 1.1 = 0.8767, and it is the most that a study can reach.
# - BUDGET = 20. The default recipe designs 5 points for two parameters (2 per parameter, at
#   least 5) and then fits a model at every ask, so 20 evaluations are 5 of design and 15 of
#   model, and one study takes 7 to 9 s without weights and 3 to 5 s with weights, on the 2
#   CPUs where it was measured.
# - STUDY_SEEDS = 0 to 4, five studies for each goal, and RANDOM_SEEDS = 10 to 24, fifteen runs
#   of random search (an odd number, so that the median is the result of an actual run), none
#   of them the seed of a study. A run of random search takes well under a second.
# - WEIGHTS = (cost 2, score 1). The weighted value to maximize is score - 2 cost, whose best
#   point on the front is at cost 1/16, where it is 0.125 (the derivative of sqrt(c) - 2 c is
#   zero there). A second pair, (cost 0.5, score 1), has its best point at the end of the front
#   (cost 1, value 0.5): the weights are there to move the answer, and the test checks that
#   they do.
#
# Measured on 2026-12-13 (Python 3.13.18, torch 2.14.0, botorch 0.18.1, gpytorch 1.15.2, numpy
# 2.5.3, CPU, float64):
#
#   hypervolume, random search, seeds 10 to 24:    median 0.330, best 0.514, worst 0.000
#   hypervolume, default policy, seeds 0 to 4:     0.161, 0.577, 0.601, 0.669, 0.708 (median
#                                                  0.601; the whole front has 0.877)
#   weighted value, random search, seeds 10 to 24: median -0.368, best 0.067, worst -1.562
#   weighted value, default policy, seeds 0 to 4:  0.108 to 0.125 (the optimum is 0.125)
#   cost of the best point, weights (2, 1):        0.059 to 0.117 (the optimum is 0.0625)
#   cost of the best point, weights (0.5, 1):      1.000 in the five studies (the optimum is 1)
#   median cost of the model phase, weights (2, 1):   0.000 in the five studies
#   median cost of the model phase, weights (0.5, 1): 0.907 to 1.000 in the five studies
#
# Why the median over five studies for the hypervolume, and not one study (as in UC-1). The
# first seed, 0, reaches 0.161 here, below the median of random search, and 0.160 and 0.414 in
# two milder variants of the problem (the 9 of g replaced by 3 and by 1; their random-search
# medians are 0.511 and 0.641), so it is not the steepness of the problem that causes it. That
# study found the corner of the front, (0, 0), in its fourth model-phase ask and then went on
# evaluating that point. From then on the front that the model predicts at the observed points
# has one point, and the reference point that the default acquisition infers from it lies 10 %
# of the value of that point away from it (the inference rule of `qlog_nehvi_v1` is
# `nadir_margin`, whose margin for a front of one point is taken of its absolute value: for a
# point at cost 0.005 the reference cost is 0.0052). A point that costs more than that adds
# nothing to the hypervolume, so nothing pulls the search along the front. With an
# explicit reference point (the worst result that still counts, as above) the same eight seeds,
# 0 to 7, reach 0.809 to 0.839 and none stalls; with the inferred one they reach 0.161 to 0.833
# (median 0.589). This is a weakness of the default recipe, which this use case reports and
# does not hide: the acceptance is the median over five seeds, a bar that one stalled study in
# five cannot lower, where a single seed chosen after the fact would hide the weakness. The
# weighted goal has no such stall (all five of its studies are far above the bar), so each one
# of them must beat it.
#
# The margin is wide, as in UC-1, for a reason that is the same: a study is reproducible on one
# machine (roadmap task P6-13), but another processor, BLAS or torch release changes the last
# digits of a fit, and a fit can lead the search to another point.
# ---------------------------------------------------------------------------------------------

#: The number of evaluations of each study, the planexs ones and each random-search one.
BUDGET = 20

#: The seeds of the planexs studies, for each goal.
STUDY_SEEDS = tuple(range(5))

#: The seeds of the random-search runs: none is the seed of a study.
RANDOM_SEEDS = tuple(range(10, 25))

#: The worst result that still counts, in the units of the outcomes. The hypervolume is the
#: area of what the evaluated points are better than it in both outcomes.
REFERENCE_COST = 1.1
REFERENCE_SCORE = -0.1

#: The scalarizing weights of the weighted goal: a heavy weight on cost.
WEIGHTS = {"cost": 2.0, "score": 1.0}

#: A second pair, with a light weight on cost, to show that the weights move the answer.
LIGHT_COST_WEIGHTS = {"cost": 0.5, "score": 1.0}

#: Where the best point of each pair of weights is on the front, and the value it has there:
#: the maximum of `score - w * cost` with `score = sqrt(cost)` is at `cost = 1 / (4 w ** 2)`,
#: capped at the end of the front.
OPTIMAL_COST = {"heavy": 1.0 / 16.0, "light": 1.0}

#: The policy of the baseline, written into the configuration of its studies by name.
RANDOM_POLICY = {"type": "random_policy_v1"}

EXAMPLE = Path(__file__).parents[2] / "examples" / "uc02_multi_objective.py"

CONFIG: dict[str, Any] = {
    "problem": {
        "search_space": {
            "parameters": [
                {"type": "range", "name": "x1", "bounds": [0.0, 1.0]},
                {"type": "range", "name": "x2", "bounds": [0.0, 1.0]},
            ]
        },
        "outcomes": [
            {"name": "cost", "type": "continuous"},
            {"name": "score", "type": "continuous"},
        ],
    },
    "goal": {"type": "optimize_v1", "outcomes": {"cost": "minimize", "score": "maximize"}},
}

#: A point of the outcome space: its cost (lower is better) and its score (higher is better).
Point = tuple[float, float]


def evaluate(x1: float, x2: float) -> dict[str, float]:
    """The two outcomes of a parameterization: ZDT1 with two parameters, as a cost to minimize
    and a score to maximize. The best score for a cost is `sqrt(cost)`, at `x2 = 0`."""
    g = 1.0 + 9.0 * x2
    return {"cost": x1, "score": 1.0 - g * (1.0 - math.sqrt(x1 / g))}


def hypervolume(points: Sequence[Point]) -> float:
    """The area of the outcome space that `points` are better than the reference in, in both
    outcomes (cost lower, score higher)."""
    inside = sorted(
        (cost, score)
        for cost, score in points
        if cost < REFERENCE_COST and score > REFERENCE_SCORE
    )
    # Sweeping by cost, a point adds a strip only if its score is above every cheaper point's.
    steps: list[Point] = []
    best = REFERENCE_SCORE
    for cost, score in inside:
        if score > best:
            steps.append((cost, score))
            best = score
    area = 0.0
    for index, (cost, score) in enumerate(steps):
        right = steps[index + 1][0] if index + 1 < len(steps) else REFERENCE_COST
        area += (right - cost) * (score - REFERENCE_SCORE)
    return area


def dominates(a: Point, b: Point) -> bool:
    """Whether `a` is at least as good as `b` in both outcomes and better in one."""
    return a[0] <= b[0] and a[1] >= b[1] and a != b


def weightedValue(point: Point, weights: Mapping[str, float]) -> float:
    """What a goal with `weights` maximizes: each outcome in its own direction, weighted."""
    return weights["score"] * point[1] - weights["cost"] * point[0]


def studyConfig(
    seed: int,
    policy: dict[str, Any] | None = None,
    weights: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """The configuration of a study of the scenario: the same problem and goal, a seed and, for
    the baseline, a policy, and, for the weighted goal, its weights."""
    config = copy.deepcopy(CONFIG)
    config["seed"] = seed
    if policy is not None:
        config["policy"] = copy.deepcopy(policy)
    if weights is not None:
        config["goal"]["weights"] = dict(weights)
    return config


def runStudy(
    seed: int,
    policy: dict[str, Any] | None = None,
    weights: Mapping[str, float] | None = None,
) -> Study:
    """Builds a study of the scenario from its configuration and spends the budget on it, one
    ask and one tell at a time."""
    study = Study.fromConfig(studyConfig(seed, policy, weights))
    for _ in range(BUDGET):
        (trial,) = study.ask(1)
        study.tell(trial.id, evaluate(trial.parameters["x1"], trial.parameters["x2"]))
    return study


def completed(study: Study) -> list[Trial]:
    """The completed trials of a study, in order."""
    return [trial for trial in study.trials() if trial.state is TrialState.completed]


def pointOf(trial: Trial) -> Point:
    """The cost and the score that a completed trial measured."""
    assert trial.observation is not None
    return (trial.observation.values["cost"], trial.observation.values["score"])


def pointsOf(study: Study) -> list[Point]:
    """The points that a study evaluated, in order."""
    return [pointOf(trial) for trial in completed(study)]


@pytest.fixture(scope="module")
def unweighted() -> list[Study]:
    """The studies of the goal without weights, one for each study seed, run through the
    budget."""
    return [runStudy(seed) for seed in STUDY_SEEDS]


@pytest.fixture(scope="module")
def weighted() -> list[Study]:
    """The studies of the goal with `WEIGHTS`, one for each study seed, run through the
    budget."""
    return [runStudy(seed, weights=WEIGHTS) for seed in STUDY_SEEDS]


@pytest.fixture(scope="module")
def lightlyWeighted() -> Study:
    """The study of the goal with a light weight on cost, run through the budget."""
    return runStudy(STUDY_SEEDS[0], weights=LIGHT_COST_WEIGHTS)


@pytest.fixture(scope="module")
def baseline() -> list[Study]:
    """The random-search studies, one for each seed of the baseline, run through the budget.
    They have no weights, which `analyze` does not need: the points are all that is read."""
    return [runStudy(seed, RANDOM_POLICY) for seed in RANDOM_SEEDS]


class TestTheProblem:
    def test_the_best_score_for_a_cost_is_the_square_root_of_the_cost(self) -> None:
        steps = [index / 10.0 for index in range(11)]

        for x1 in steps:
            for x2 in steps:
                outcomes = evaluate(x1, x2)
                assert outcomes["cost"] == x1
                if x2 == 0.0:
                    assert outcomes["score"] == pytest.approx(math.sqrt(x1))
                else:
                    assert outcomes["score"] < math.sqrt(x1)

    def test_the_hypervolume_of_one_point_is_a_rectangle(self) -> None:
        # Better than the reference by 0.6 in cost and 0.6 in score.
        assert hypervolume([(0.5, 0.5)]) == pytest.approx(0.6 * 0.6)
        # A point that the reference beats in one outcome adds nothing.
        assert hypervolume([(1.2, 0.9), (0.5, -0.2)]) == 0.0

    def test_the_hypervolume_of_a_staircase_adds_the_strips_and_skips_dominated_points(
        self,
    ) -> None:
        points = [(0.2, 0.4), (0.6, 0.8), (0.7, 0.5)]  # the last one is dominated

        expected = (0.6 - 0.2) * (0.4 + 0.1) + (1.1 - 0.6) * (0.8 + 0.1)
        assert hypervolume(points) == pytest.approx(expected)

    def test_the_hypervolume_of_the_known_front_is_its_closed_form(self) -> None:
        samples = 20001
        front = [(i / (samples - 1), math.sqrt(i / (samples - 1))) for i in range(samples)]

        # The area under sqrt(c) from 0 to 1 is 2/3, over the floor of the reference; the strip
        # from cost 1 to the reference has the height of the end of the front.
        closed_form = (2.0 / 3.0 - REFERENCE_SCORE) + (REFERENCE_COST - 1.0) * (
            1.0 - REFERENCE_SCORE
        )
        assert closed_form == pytest.approx(0.876667, abs=1e-6)
        assert hypervolume(front) == pytest.approx(closed_form, abs=1e-3)


class TestTheDefaultPolicy:
    def test_the_goal_without_weights_takes_its_hypervolume_recipe(
        self, unweighted: list[Study]
    ) -> None:
        assert "policy" not in CONFIG
        for study in unweighted:
            assert study.describe()["policy"]["origin"] == "recipe"
            assert study.recipe_position == 1
            assert study.resolvedPolicyConfig()["acquisition"]["type"] == "qlog_nehvi_v1"

    def test_the_goal_with_weights_takes_its_scalar_recipe(
        self, weighted: list[Study]
    ) -> None:
        for study in weighted:
            assert study.describe()["policy"]["origin"] == "recipe"
            assert study.recipe_position == 0
            assert study.resolvedPolicyConfig()["acquisition"]["type"] == "qlog_nei_v1"

    def test_both_design_first_and_then_fit_a_model(
        self, unweighted: list[Study], weighted: list[Study]
    ) -> None:
        for study in [*unweighted, *weighted]:
            start = study.resolvedPolicyConfig()["model_phase_start"]

            phases = [trial.metadata["phase"] for trial in study.trials()]

            assert 0 < start < BUDGET
            assert phases == ["design"] * start + ["model"] * (BUDGET - start)


class TestTheLoop:
    def test_the_budget_is_spent_one_ask_and_one_tell_at_a_time(
        self, unweighted: list[Study], weighted: list[Study]
    ) -> None:
        for study in [*unweighted, *weighted]:
            trials = study.trials()

            assert study.ask_count == BUDGET
            assert [trial.id for trial in trials] == list(range(BUDGET))
            assert [trial.state for trial in trials] == [TrialState.completed] * BUDGET

    def test_every_suggestion_is_inside_the_bounds(
        self, unweighted: list[Study], weighted: list[Study]
    ) -> None:
        for study in [*unweighted, *weighted]:
            for trial in study.trials():
                assert 0.0 <= trial.parameters["x1"] <= 1.0
                assert 0.0 <= trial.parameters["x2"] <= 1.0


class TestTheParetoAnalysis:
    def test_it_trades_off_each_outcome_of_the_goal_in_its_direction(
        self, unweighted: list[Study]
    ) -> None:
        for study in unweighted:
            front = study.analyze("pareto_front_v1")

            assert isinstance(front, ParetoFrontResult)
            assert front.source == "observed"
            assert [(o.outcome, o.direction) for o in front.objectives] == [
                ("cost", "minimize"),
                ("score", "maximize"),
            ]
            assert front.n_completed == front.n_feasible == BUDGET

    def test_it_returns_the_non_dominated_trials_and_only_them(
        self, unweighted: list[Study]
    ) -> None:
        for study in unweighted:
            history = {trial.id: pointOf(trial) for trial in completed(study)}
            # The oracle is the history: a trial is on the front if no trial beats it.
            expected = {
                trial_id
                for trial_id, point in history.items()
                if not any(dominates(other, point) for other in history.values())
            }

            front = study.analyze("pareto_front_v1")

            assert isinstance(front, ParetoFrontResult)
            assert front.points
            found = {trial_id for point in front.points for trial_id in point.trial_ids}
            assert found == expected
            for point in front.points:
                values = (point.values["cost"], point.values["score"])
                assert all(values == history[trial_id] for trial_id in point.trial_ids)
            # No point of the front beats another, and every trial left out is beaten by one.
            on_front = [history[trial_id] for trial_id in sorted(found)]
            assert not any(dominates(a, b) for a in on_front for b in on_front)
            for trial_id in set(history) - found:
                assert any(dominates(a, history[trial_id]) for a in on_front)

    def test_a_front_that_the_study_found_lies_on_or_under_the_known_front(
        self, unweighted: list[Study]
    ) -> None:
        for study in unweighted:
            front = study.analyze("pareto_front_v1")

            assert isinstance(front, ParetoFrontResult)
            for point in front.points:
                assert point.values["score"] <= math.sqrt(point.values["cost"]) + 1e-12


class TestTheWeightedGoal:
    def test_analyze_returns_the_trial_with_the_best_weighted_value(
        self, weighted: list[Study]
    ) -> None:
        for study in weighted:
            results = study.analyze()

            assert len(results) == 1
            best = results[0]
            assert isinstance(best, BestPointResult)
            assert best.analysis == "best_observed_v1"
            # The oracle is the history: the trial with the highest weighted value.
            leader = max(completed(study), key=lambda t: weightedValue(pointOf(t), WEIGHTS))
            assert best.trial_id == leader.id
            assert (best.values or {})["cost"] == pointOf(leader)[0]
            assert (best.values or {})["score"] == pointOf(leader)[1]

    def test_the_weights_steer_the_search_to_the_point_that_they_prefer(
        self, weighted: list[Study], lightlyWeighted: Study
    ) -> None:
        heavy = weighted[0].analyze()[0]
        light = lightlyWeighted.analyze()[0]

        assert isinstance(heavy, BestPointResult) and isinstance(light, BestPointResult)
        assert heavy.values is not None and light.values is not None
        # The best costs are 1/16 and 1, and a cost that is within a quarter of the optimum is
        # the bar. The best point is judged by the weights over the whole history, so this
        # alone does not tell whether the weights reached the search that made the history.
        assert abs(heavy.values["cost"] - OPTIMAL_COST["heavy"]) < 0.25, heavy.values
        assert abs(light.values["cost"] - OPTIMAL_COST["light"]) < 0.25, light.values

    def test_the_weights_reach_the_search_and_not_only_the_analysis(
        self, weighted: list[Study], lightlyWeighted: Study
    ) -> None:
        def modelPhaseCosts(study: Study) -> list[float]:
            return [
                pointOf(trial)[0]
                for trial in completed(study)
                if trial.metadata["phase"] == "model"
            ]

        heavy = statistics.median(modelPhaseCosts(weighted[0]))
        light = statistics.median(modelPhaseCosts(lightlyWeighted))

        # Both studies have the same seed, so they are the same run if the acquisition ignores
        # the weights, and the median costs that they suggest are then equal. The weights pull
        # them 0.9 or more apart on every seed that was measured (see the comment above).
        assert light - heavy > 0.5, (heavy, light)


class TestAcceptance:
    def test_the_baseline_is_random_search_with_the_same_budget(
        self, baseline: list[Study]
    ) -> None:
        assert len(baseline) == len(RANDOM_SEEDS)
        for study, seed in zip(baseline, RANDOM_SEEDS, strict=True):
            assert study.toConfig()["policy"]["type"] == "random_policy_v1"
            assert study.seed == seed
            assert len(completed(study)) == BUDGET

    def test_the_hypervolume_beats_the_median_of_random_search(
        self, unweighted: list[Study], baseline: list[Study]
    ) -> None:
        reached = [hypervolume(pointsOf(study)) for study in unweighted]
        random_reached = [hypervolume(pointsOf(study)) for study in baseline]
        median = statistics.median(random_reached)

        rounded = sorted(round(value, 3) for value in reached)
        assert statistics.median(reached) > median, (
            f"the default policy reached hypervolumes of {rounded} after {BUDGET} evaluations "
            f"(seeds {STUDY_SEEDS[0]} to {STUDY_SEEDS[-1]}), random search had a median of "
            f"{median:.3f} over seeds {RANDOM_SEEDS[0]} to {RANDOM_SEEDS[-1]} (best of them "
            f"{max(random_reached):.3f})"
        )

    def test_the_weighted_value_beats_the_median_of_random_search(
        self, weighted: list[Study], baseline: list[Study]
    ) -> None:
        def bestValue(study: Study) -> float:
            return max(weightedValue(point, WEIGHTS) for point in pointsOf(study))

        reached = [bestValue(study) for study in weighted]
        random_reached = [bestValue(study) for study in baseline]
        median = statistics.median(random_reached)

        # No study of this goal stalls, so each one must beat the bar by itself, which is more
        # than the median of them doing so.
        rounded = sorted(round(value, 3) for value in reached)
        assert min(reached) > median, (
            f"the default policy reached weighted values of {rounded} after {BUDGET} "
            f"evaluations, random search had a median of {median:.3f} over seeds "
            f"{RANDOM_SEEDS[0]} to {RANDOM_SEEDS[-1]} (best of them {max(random_reached):.3f})"
        )


class TestTheExample:
    def test_the_example_runs_from_configuration_and_prints_its_report(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        spec = importlib.util.spec_from_file_location("uc02_multi_objective", EXAMPLE)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        module.main(budget=7, study_seeds=(0,), baseline_seeds=(1, 2))

        report = capsys.readouterr().out
        for expected in (
            "UC-2",
            "Without weights",
            "With weights",
            "Hypervolume",
            "Pareto front",
            "random search",
        ):
            assert expected in report
