"""UC-1: single-objective optimization of a noisy function under a linear input constraint
(roadmap task P9-01; specification 7, FR1, FR4, FR9).

The scenario is a study as a caller gives it: a configuration (a search space with one linear
constraint, one continuous outcome, an optimize goal that minimizes it) and nothing else. It
names no policy, so the study takes the first compatible recipe of its goal, which is the
default policy (FR4). The test drives the study through the loop of specification 5.2 (ask,
evaluate, tell) on a noisy test function, and compares what it finds with random search, which
is the registered `random_policy_v1` policy written into the same configuration (FR27). No
component class is imported: everything is selected by name, and the study is built from
configuration alone, so the test also stands for the rule that a use case runs from
configuration plus registered components (specification 7.2).

What is checked, in the order of the card:

- the default recipe is what runs, with its design phase and then its model phase;
- the budget is spent as the loop says, and every suggestion respects the bounds and the
  linear constraint;
- `Study.analyze` returns the best trial, by default and by name, and the trial it names is the
  one with the best observed value (checked against the history, not against the analysis);
- after the budget, the best observed value beats the median of random search at the same
  budget over the stated seeds (the acceptance, with the numbers below);
- the resolved configuration of the study is written to a file and read back as the same study.

What is not checked yet: the snapshot of specification 5.11 (`Study.save` and `Study.load`),
which does not exist before roadmap task P8-07. Saving the history and reloading it is the
remainder of P9-01 (MVP_ROADMAP section 4), a step to add at the end of this module when P8-07
is done. The configuration half of "the study saves and reloads" is checked here.
"""

from __future__ import annotations

import copy
import importlib.util
import logging
import math
import statistics
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from planexs.analyses.BestPointResult import BestPointResult
from planexs.core.configFiles import readConfig, writeConfig
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.study.Study import Study

# ---------------------------------------------------------------------------------------------
# The acceptance numbers, and how they were chosen.
#
# The criterion is the card's, with no tolerance: after BUDGET evaluations, the best observed
# value of the study that takes the default policy is strictly lower than the median, over
# RANDOM_SEEDS, of the best observed value of random search at the same budget. The scenario
# and every number below were fixed for what they exercise, and measured afterwards; none was
# adjusted after seeing a result of the final scenario.
#
# - BUDGET = 20. The default recipe designs 5 points for two parameters (2 per parameter, at
#   least 5) and then fits a model at every ask, so 20 evaluations are 5 of design and 15 of
#   model: enough for the model phase to decide the outcome, and 10 to 30 s for one study on
#   one CPU, because a model is fitted at every ask.
# - CONSTRAINT_BOUND = 4. The three global minima of Branin (0.398) all have x1 + x2 above 5.4,
#   so with this bound the constraint is active at the optimum of the problem: a study that
#   ignored it would go to a point that it must not suggest. About 18 % of the box is
#   feasible, and the best feasible value is 2.386, at (3.08, 0.92), on the boundary (found by
#   a grid of 3001 x 3001 points).
# - NOISE_STD = 1.0, about 40 % of the best feasible value: large enough that one evaluation
#   cannot be trusted at the level of the optimum, small against the spread of the function
#   over the feasible region (the best observed values of random search span 0.7 to 26 here).
# - RANDOM_SEEDS: 15 seeds, an odd number, so that the median is the result of an actual run.
#   A run of random search takes under a second, so the baseline costs less than one study.
# - STUDY_SEED = 0, the first seed, taken before measuring. It is not a lucky one: see below.
#
# Measured on 2026-12-13 (Python 3.13.18, torch 2.14.0, botorch 0.18.1, gpytorch 1.15.2, numpy
# 2.5.3, CPU, float64), with the functions of this module:
#
#   random search, seeds 1 to 15:  median 6.232, best 0.655, worst 26.123. The median over
#                                  seeds 1 to 60 is 8.139 (10th percentile 3.367, 90th 21.444),
#                                  so the 15 seeds give a bar that is lower, that is harder,
#                                  than the longer baseline does.
#   default policy, seeds 0 to 9:  best observed 0.721 to 2.235 (median 1.791); seed 0, the one
#                                  used here, 2.076. All ten are under the median of the 15
#                                  seeds, and under the 10th percentile of random search. The
#                                  noise-free value of the best observed point is 2.387 to
#                                  3.072, against the optimum 2.386 of the constrained problem.
#
# The margin of the test, 2.076 against 6.232, is wide on purpose. A study is reproducible on
# one machine (roadmap task P6-13), but another processor, another BLAS or another release of
# torch changes the last digits of a fit, and a fit can lead the search to another point. A
# margin of about 4 units, when the spread between seeds is under 1.5, keeps the test from
# failing for that reason.
#
# The comparison with random search alone is not enough, though. With an acquisition that looks
# for the worst point (a mutation tried while writing this test), the same study still reached
# 5.351 and 6.079 on seeds 0 and 1, just under the bar, because a few early points of the model
# were lucky. So two more checks stand beside it, each with a margin that is wide too:
#
# - the model phase beats the design phase, by median. Over seeds 0 to 7 the medians of the
#   model phase are 3.6 to 6.6 and those of the design 28.6 to 115.4 (the design covers the
#   whole feasible region, where the function is large away from its valley), so a working
#   model wins by a factor of five or more; with the inverted acquisition the median of the
#   model phase was 307.
# - the optimizers log no warning during the run. When the search of the optimizer ends on a
#   point that breaks the constraint it falls back to random feasible points and says so. The
#   suggestions stay feasible, so only this shows that the linear constraint reached the
#   search. No warning was logged in the runs of seeds 0 to 3.
# ---------------------------------------------------------------------------------------------

#: The number of evaluations of each study, the planexs one and each random-search one.
BUDGET = 20

#: The seed of the planexs study. A seed also keys the noise of the evaluations of a run, so a
#: run is a function of its seed alone.
STUDY_SEED = 0

#: The seeds of the random-search runs: none is the seed of the planexs study, so no run shares
#: a noise stream with it.
RANDOM_SEEDS = tuple(range(1, 16))

#: The standard deviation of the noise added to every evaluation, in the units of the outcome.
NOISE_STD = 1.0

#: The bound of the linear constraint `x1 + x2 <= CONSTRAINT_BOUND`.
CONSTRAINT_BOUND = 4.0

#: The policy of the baseline, written into the configuration of its studies by name.
RANDOM_POLICY = {"type": "random_policy_v1"}

EXAMPLE = Path(__file__).parents[2] / "examples" / "uc01_single_objective.py"

CONFIG: dict[str, Any] = {
    "problem": {
        "search_space": {
            "parameters": [
                {"type": "range", "name": "x1", "bounds": [-5.0, 10.0]},
                {"type": "range", "name": "x2", "bounds": [0.0, 15.0]},
            ],
            "constraints": [
                {
                    "type": "linear",
                    "coefficients": {"x1": 1.0, "x2": 1.0},
                    "bound": CONSTRAINT_BOUND,
                    "comparator": "<=",
                }
            ],
        },
        "outcomes": [{"name": "y", "type": "continuous"}],
    },
    "goal": {"type": "optimize_v1", "outcomes": {"y": "minimize"}},
}


def branin(x1: float, x2: float) -> float:
    """The Branin-Hoo function (Dixon and Szego, 1978), to be minimized on `x1` in [-5, 10] and
    `x2` in [0, 15]. It has three global minima of 0.398, at (-pi, 12.275), (pi, 2.275) and
    (9.425, 2.475): all three break `x1 + x2 <= 4`, so the constraint is active at the optimum
    of the problem and the best feasible value is 2.386, at (3.08, 0.92), on the boundary."""
    b = 5.1 / (4.0 * math.pi**2)
    c = 5.0 / math.pi
    t = 1.0 / (8.0 * math.pi)
    return float((x2 - b * x1**2 + c * x1 - 6.0) ** 2 + 10.0 * (1.0 - t) * math.cos(x1) + 10.0)


def studyConfig(seed: int, policy: dict[str, Any] | None = None) -> dict[str, Any]:
    """The configuration of a study of the scenario: the same problem and goal, a seed and,
    for the baseline, a policy."""
    config = copy.deepcopy(CONFIG)
    config["seed"] = seed
    if policy is not None:
        config["policy"] = copy.deepcopy(policy)
    return config


def runStudy(seed: int, policy: dict[str, Any] | None = None) -> Study:
    """Builds a study of the scenario from its configuration and spends the budget on it, one
    ask and one tell at a time, with the noise stream of `seed`."""
    study = Study.fromConfig(studyConfig(seed, policy))
    noise = np.random.default_rng(seed)
    for _ in range(BUDGET):
        (trial,) = study.ask(1)
        y = branin(trial.parameters["x1"], trial.parameters["x2"]) + NOISE_STD * noise.normal()
        study.tell(trial.id, {"y": y})
    return study


def completed(study: Study) -> list[Trial]:
    """The completed trials of a study, in order."""
    return [trial for trial in study.trials() if trial.state is TrialState.completed]


def observed(trial: Trial) -> float:
    """The value of `y` that a completed trial measured."""
    assert trial.observation is not None
    return trial.observation.values["y"]


def bestObserved(study: Study) -> BestPointResult:
    """The best observed point of a study, from the `best_observed_v1` analysis, which needs no
    surrogate and so answers for the baseline as it does for the default policy."""
    best = study.analyze("best_observed_v1")
    assert isinstance(best, BestPointResult)
    return best


class _Warnings(logging.Handler):
    """Keeps the warnings that a logger and its children emit."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(f"{record.name}: {record.getMessage()}")


@contextmanager
def warningsOf(logger_name: str) -> Iterator[list[str]]:
    """The warnings that the logger `logger_name` and its children emit inside the block, as
    `"<logger>: <message>"` lines, in order."""
    handler = _Warnings()
    logger = logging.getLogger(logger_name)
    logger.addHandler(handler)
    try:
        yield handler.messages
    finally:
        logger.removeHandler(handler)


@pytest.fixture(scope="module")
def optimizedRun() -> tuple[Study, list[str]]:
    """The study that is given no policy, run through its budget, and the warnings that the
    optimizers of the library emitted while it ran."""
    with warningsOf("planexs.optimizers") as messages:
        study = runStudy(STUDY_SEED)
    return study, messages


@pytest.fixture(scope="module")
def optimized(optimizedRun: tuple[Study, list[str]]) -> Study:
    """The study that is given no policy, run through its budget."""
    return optimizedRun[0]


@pytest.fixture(scope="module")
def baseline() -> list[Study]:
    """The random-search studies, one for each seed of the baseline, run through the budget."""
    return [runStudy(seed, RANDOM_POLICY) for seed in RANDOM_SEEDS]


class TestTheDefaultPolicy:
    def test_a_study_that_is_given_no_policy_takes_a_recipe_of_its_goal(
        self, optimized: Study
    ) -> None:
        assert optimized.recipe_position is not None
        assert optimized.describe()["policy"]["origin"] == "recipe"
        assert "policy" not in CONFIG

    def test_it_designs_first_and_then_fits_a_model(self, optimized: Study) -> None:
        start = optimized.resolvedPolicyConfig()["model_phase_start"]

        phases = [trial.metadata["phase"] for trial in optimized.trials()]

        assert 0 < start < BUDGET
        assert phases == ["design"] * start + ["model"] * (BUDGET - start)

    def test_the_model_phase_suggests_better_points_than_the_design(
        self, optimized: Study
    ) -> None:
        start = optimized.resolvedPolicyConfig()["model_phase_start"]
        values = [observed(trial) for trial in completed(optimized)]

        # A space-filling design knows nothing of the function, and a working model does. The
        # median compares the phases as wholes, which one lucky or unlucky point cannot move.
        assert statistics.median(values[start:]) < statistics.median(values[:start]), (
            f"the model phase had a median of {statistics.median(values[start:]):.3f} and the "
            f"design of {statistics.median(values[:start]):.3f}"
        )


class TestTheLoop:
    def test_the_budget_is_spent_one_ask_and_one_tell_at_a_time(
        self, optimized: Study
    ) -> None:
        trials = optimized.trials()

        assert optimized.ask_count == BUDGET
        assert [trial.id for trial in trials] == list(range(BUDGET))
        assert [trial.state for trial in trials] == [TrialState.completed] * BUDGET

    def test_every_suggestion_is_inside_the_bounds_and_the_linear_constraint(
        self, optimized: Study
    ) -> None:
        tolerance = optimized.parameterization_check.constraint_tolerance

        for trial in optimized.trials():
            x1, x2 = trial.parameters["x1"], trial.parameters["x2"]
            scale = max(1.0, abs(CONSTRAINT_BOUND), abs(x1) + abs(x2))
            assert -5.0 <= x1 <= 10.0
            assert 0.0 <= x2 <= 15.0
            assert (x1 + x2 - CONSTRAINT_BOUND) / scale <= tolerance, (
                f"trial {trial.id} breaks x1 + x2 <= {CONSTRAINT_BOUND}: {x1} + {x2}"
            )

    def test_the_search_honours_the_constraint_without_falling_back_to_random_points(
        self, optimizedRun: tuple[Study, list[str]]
    ) -> None:
        _, messages = optimizedRun

        # When the search of an optimizer ends on a point that breaks a constraint, it falls
        # back to the best of some random feasible points and logs a warning. The suggestions
        # stay feasible, so the test above cannot tell: a constraint that never reached the
        # search would show only here, and as a worse search.
        assert messages == []


class TestAnalyze:
    def test_it_returns_the_best_trial_of_the_goal_with_no_argument(
        self, optimized: Study
    ) -> None:
        results = optimized.analyze()

        assert len(results) == 1
        best = results[0]
        assert isinstance(best, BestPointResult)
        assert best.analysis == "best_observed_v1"
        assert best.source == "observed"
        assert (best.n_completed, best.n_feasible) == (BUDGET, BUDGET)

        # The oracle is the history: the trial that measured the lowest value of `y`.
        lowest = min(completed(optimized), key=observed)
        assert best.trial_id == lowest.id
        assert best.tied_trial_ids == (lowest.id,)
        assert dict(best.parameters or {}) == dict(lowest.parameters)
        assert (best.values or {})["y"] == observed(lowest)

    def test_it_gives_the_same_answer_by_name_and_by_configuration(
        self, optimized: Study
    ) -> None:
        by_default = optimized.analyze()[0]

        assert optimized.analyze("best_observed_v1") == by_default
        assert optimized.analyze({"type": "best_observed_v1"}) == by_default


class TestAcceptance:
    def test_the_baseline_is_random_search_with_the_same_budget(
        self, baseline: list[Study]
    ) -> None:
        assert len(baseline) == len(RANDOM_SEEDS)
        for study, seed in zip(baseline, RANDOM_SEEDS, strict=True):
            assert study.toConfig()["policy"]["type"] == "random_policy_v1"
            assert study.seed == seed
            assert len(completed(study)) == BUDGET

    def test_the_best_observed_value_beats_the_median_of_random_search(
        self, optimized: Study, baseline: list[Study]
    ) -> None:
        reached = bestObserved(optimized).values
        random_best = [(bestObserved(study).values or {})["y"] for study in baseline]
        median = statistics.median(random_best)

        assert reached is not None
        assert reached["y"] < median, (
            f"the default policy reached {reached['y']:.3f} after {BUDGET} evaluations, "
            f"random search had a median of {median:.3f} over seeds {RANDOM_SEEDS[0]} to "
            f"{RANDOM_SEEDS[-1]} (best of them {min(random_best):.3f})"
        )


class TestSaveAndReload:
    @pytest.mark.parametrize("file_name", ["uc01.json", "uc01.yaml"])
    def test_the_resolved_configuration_is_written_and_read_back_as_the_same_study(
        self, optimized: Study, tmp_path: Path, file_name: str
    ) -> None:
        path = tmp_path / file_name

        writeConfig(path, optimized.toConfig())
        reloaded = Study.fromConfig(readConfig(path))

        assert reloaded.toConfig() == optimized.toConfig()
        assert reloaded.seed == STUDY_SEED
        # What was resolved is now what is given: the file holds the policy that ran, so a
        # later release that changes the recipes does not change this study.
        assert reloaded.describe()["policy"]["origin"] == "given"
        assert reloaded.resolvedPolicyConfig() == optimized.resolvedPolicyConfig()


class TestTheExample:
    def test_the_example_runs_from_configuration_and_prints_its_report(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        spec = importlib.util.spec_from_file_location("uc01_single_objective", EXAMPLE)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        module.main(budget=7, baseline_seeds=(1, 2))

        report = capsys.readouterr().out
        for expected in ("UC-1", "default recipe", "Best observed", "random search"):
            assert expected in report
