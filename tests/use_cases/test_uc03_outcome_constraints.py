"""UC-3: optimization with an outcome constraint (roadmap task P9-03; specification 7, FR15).

The scenario is a study as a caller gives it: a configuration (a search space of two
parameters, two continuous outcomes, an optimize goal that maximizes one outcome and limits the
other with `outcome <= bound`) and nothing else. It names no policy, so the study takes the
recipe of its goal, which is the default policy (FR4). The unconstrained optimum of the yield
is infeasible, so the constraint decides the answer, and the study can only find it if the
constraint that the goal holds reaches the acquisition (FR15).

The test drives each study through the loop of specification 5.2 (ask, evaluate, tell) and
compares what it finds with random search, which is the registered `random_policy_v1` policy
written into the same configuration (FR27). No component class is imported: everything is
selected by name, and the studies are built from configuration alone, so the test also stands
for the rule that a use case runs from configuration plus registered components (specification
7.2).

What is checked, in the order of the card:

- the problem is what is claimed: its constrained optimum is on the boundary of the constraint
  and its free optimum is infeasible (the test's own measuring stick is checked first);
- the recipe that runs is the one that fits a goal with a constraint, with its design phase and
  its model phase, and the budget is spent as the loop says;
- the constraint travels from the goal into the acquisition: the same study with the same seed
  and the same problem, but a goal that holds no constraint, suggests infeasible points almost
  every time, and the one that holds it does not. A study that holds the constraint and takes
  an acquisition that cannot enforce it is refused when it is built, with the message of the
  compatibility check (specification 3.6, 5.12): the unmet need, who has it, and the registered
  entries that meet it. The same policy is accepted when the goal holds no constraint, so it is
  the constraint that it is refused for;
- the best feasible point is reported: `Study.analyze` returns the trial with the best yield
  among those that meet the constraint (checked against the history, not against the analysis);
- the acceptance: after the design phase, the suggestions of the default policy violate the
  constraint less often than the points of random search at the same budget, over the stated
  seeds (the numbers are below).

What is not part of this use case: saving and reloading the study (that is UC-1), and noisy
outcomes (the card asks for one constraint, and a noise-free evaluation is what lets the test
compare the best point with the known optimum exactly).
"""

from __future__ import annotations

import copy
import importlib.util
import math
import re
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import torch

from planexs.analyses.BestPointResult import BestPointResult
from planexs.core.CompatibilityError import CompatibilityError
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.study.Study import Study

# ---------------------------------------------------------------------------------------------
# The acceptance numbers, and how they were chosen.
#
# The scenario. The yield x1 + x2 is maximized, and the violation (squared distance to
# (0.3, 0.3)) must stay at or under 0.1. The feasible set is a disc that holds 31 % of the box
# (measured on a grid below), so a point drawn uniformly breaks the constraint 69 % of the
# time, and the free optimum, the corner (1, 1), is far outside it. A goal that ignores the
# constraint therefore breaks it almost every time, which is what makes the constraint visible
# in the suggestions. The best feasible yield is known in closed form (OPTIMUM, on the edge of
# the disc).
#
# What is compared. The rate of suggestions that break the constraint, counted on the points
# that follow the design phase (the first DESIGN_SIZE points are a Sobol design that the
# constraint cannot have shaped), for the default recipe and for random search with the same
# budget, so both rates are taken over the same ten positions.
#
# The budget, 15 evaluations: the default recipe takes 5 for the design and 10 for the model.
# A study that holds a constraint takes about 18 s here (ten times the time of the same study
# without a constraint), so the budget and the number of studies are the smallest that leave a
# margin: 3 studies of the default recipe (seeds 0, 1, 2) and 15 runs of random search (seeds
# 10 to 24, which are not the seeds of a study).
#
# The numbers, measured with this seeding (twice, in two processes, with the same result):
#   - default recipe, rate of broken constraints: 0.40, 0.20, 0.30 for seeds 0, 1, 2;
#   - the same problem and seed 0 with a goal that holds no constraint: 1.00;
#   - random search, 15 runs: median 0.8, lowest 0.6, highest 1.0. Over 300 other seeds the
#     mean is 0.70, which is the 69 % of a uniform draw, so the 15 seeds of this test are on
#     the unfavorable side for random search by chance, and the margin below does not need it:
#     the bar would be 0.7 and the highest rate of the default recipe is 0.4;
#   - best feasible yield of the default recipe: 1.0420, 1.0440, 1.0462 against the optimum
#     1.0472; 15 evaluations that include 5 design points get within 1 % of it.
#
# The acceptance of the card is the median of the default recipe under the median of random
# search, and, because no study of this problem stalls, the highest of the three rates under it
# as well: a study that did not use the constraint would sit at 1.0 and fail. The other numbers
# are loose on purpose and carry the reason next to them: the free rate must be 0.4 above the
# constrained one (measured 0.6), and the best feasible yield must be within 5 % of the optimum
# (measured within 1 %).
#
# Why torch is seeded in `runStudy`. The seed of a study does not decide a study that holds an
# outcome constraint: on the first model suggestion, when no sample of the baseline is
# feasible, BoTorch estimates a lower bound of the objective from points drawn in torch's
# global random state (`botorch/acquisition/utils.py`, `_estimate_objective_lower_bound`),
# which the study does not seed. Unseeded, the same seeds gave rates 0.2 to 0.5 over 15 runs
# (seed 2 varied, seeds 0 and 1 hardly), always under the median of random search, so the test
# would have passed anyway, but a test that is deterministic through seeds cannot depend on
# that. The expected failure of `TestTheLimitThatThisTestWorksAround` says what to fix.
# ---------------------------------------------------------------------------------------------

#: The number of evaluations of each study, the planexs ones and each random-search one.
BUDGET = 15

#: The points that the default recipe designs before it fits a model: 2 for each of the two
#: parameters, with a minimum of 5 (checked against the resolved policy below).
DESIGN_SIZE = 5

#: The seeds of the planexs studies.
STUDY_SEEDS = (0, 1, 2)

#: The seeds of the random-search runs: none is the seed of a study.
RANDOM_SEEDS = tuple(range(10, 25))

#: The constraint is `violation <= BOUND`, where `violation` is the squared distance of the
#: parameters to (CENTER, CENTER): the feasible set is a disc around that point.
CENTER = 0.3
BOUND = 0.1

#: The best yield of a feasible point: the point of the disc that is farthest along (1, 1) is
#: at the distance sqrt(BOUND) from the center, in that direction.
OPTIMUM = 2.0 * CENTER + math.sqrt(2.0 * BOUND)

#: The yield that the best feasible point of a study must reach (5 % under the optimum).
OPTIMUM_BAR = 0.95 * OPTIMUM

#: The policy of the baseline, written into the configuration of its studies by name.
RANDOM_POLICY = {"type": "random_policy_v1"}

#: A composed policy whose acquisition does not support outcome constraints: the analytic log
#: expected improvement. It is written out with the names of the components that the default
#: recipe takes, so that the acquisition is the only thing that differs.
LOG_EI_POLICY = {
    "type": "composed_v1",
    "design": {"type": "sobol_v1", "n_points": DESIGN_SIZE},
    "surrogate": {"type": "single_task_gp_v1"},
    "acquisition": {"type": "log_ei_v1"},
    "acquisition_optimizer": {"type": "botorch_mixed_v1"},
}

EXAMPLE = Path(__file__).parents[2] / "examples" / "uc03_outcome_constraints.py"

CONFIG: dict[str, Any] = {
    "problem": {
        "search_space": {
            "parameters": [
                {"type": "range", "name": "x1", "bounds": [0.0, 1.0]},
                {"type": "range", "name": "x2", "bounds": [0.0, 1.0]},
            ]
        },
        "outcomes": [
            {"name": "yield", "type": "continuous"},
            {"name": "violation", "type": "continuous"},
        ],
    },
    "goal": {
        "type": "optimize_v1",
        "outcomes": {"yield": "maximize"},
        "outcome_constraints": [{"outcome": "violation", "comparator": "<=", "bound": BOUND}],
    },
}


def evaluate(x1: float, x2: float) -> dict[str, float]:
    """The two outcomes of a parameterization: a yield to maximize, and a violation that must
    stay under `BOUND`. The yield grows along (1, 1), and the violation grows with the distance
    to (CENTER, CENTER), so the best yield is at the edge of the feasible disc."""
    return {
        "yield": x1 + x2,
        "violation": (x1 - CENTER) ** 2 + (x2 - CENTER) ** 2,
    }


def studyConfig(
    seed: int, *, policy: dict[str, Any] | None = None, constrained: bool = True
) -> dict[str, Any]:
    """The configuration of a study of the scenario: the same problem, a seed, a goal that
    holds the constraint or not, and, for a variant, a policy."""
    config = copy.deepcopy(CONFIG)
    config["seed"] = seed
    if not constrained:
        config["goal"]["outcome_constraints"] = []
    if policy is not None:
        config["policy"] = copy.deepcopy(policy)
    return config


def runStudy(
    seed: int, *, policy: dict[str, Any] | None = None, constrained: bool = True
) -> Study:
    """Builds a study of the scenario from its configuration and spends the budget on it, one
    ask and one tell at a time.

    The global random state of torch is set from the seed first. A study that holds an outcome
    constraint draws from it inside BoTorch (see "The limit that this test works around" in the
    comment above), so without this line two runs of one seed give two different studies."""
    torch.manual_seed(seed)
    study = Study.fromConfig(studyConfig(seed, policy=policy, constrained=constrained))
    for _ in range(BUDGET):
        (trial,) = study.ask(1)
        study.tell(trial.id, evaluate(trial.parameters["x1"], trial.parameters["x2"]))
    return study


def completed(study: Study) -> list[Trial]:
    """The completed trials of a study, in order."""
    return [trial for trial in study.trials() if trial.state is TrialState.completed]


def outcomesOf(trial: Trial) -> dict[str, float]:
    """The outcomes that a completed trial measured."""
    assert trial.observation is not None
    return dict(trial.observation.values)


def violates(trial: Trial) -> bool:
    """Whether a completed trial broke the constraint."""
    return outcomesOf(trial)["violation"] > BOUND


def violationRate(study: Study) -> float:
    """The share of the points after the design phase that broke the constraint. The design
    phase is the same size for every study of the scenario (`DESIGN_SIZE`), planexs or
    random."""
    after = completed(study)[DESIGN_SIZE:]
    return sum(violates(trial) for trial in after) / len(after)


def firstModelSuggestion(seed: int, global_seed: int) -> tuple[float, float]:
    """The first point that the default policy suggests after its design, for a study of the
    scenario with the given seed, when torch's global random state is set to `global_seed`
    just before that ask. Everything that the study draws from its own generators is the same
    for one `seed`, so two calls with the same `seed` differ only if something draws from the
    global state."""
    study = Study.fromConfig(studyConfig(seed))
    for _ in range(DESIGN_SIZE):
        (trial,) = study.ask(1)
        study.tell(trial.id, evaluate(trial.parameters["x1"], trial.parameters["x2"]))
    torch.manual_seed(global_seed)
    (trial,) = study.ask(1)
    return (float(trial.parameters["x1"]), float(trial.parameters["x2"]))


def bestFeasible(trials: Sequence[Trial]) -> Trial:
    """The trial with the best yield among those that meet the constraint."""
    return max((t for t in trials if not violates(t)), key=lambda t: outcomesOf(t)["yield"])


@pytest.fixture(scope="module")
def constrainedStudies() -> list[Study]:
    """The studies of the goal that holds the constraint, one for each study seed, run through
    the budget."""
    return [runStudy(seed) for seed in STUDY_SEEDS]


@pytest.fixture(scope="module")
def freeStudy() -> Study:
    """The study of the same problem, with the first study seed, whose goal holds no
    constraint, run through the budget."""
    return runStudy(STUDY_SEEDS[0], constrained=False)


@pytest.fixture(scope="module")
def baseline() -> list[Study]:
    """The random-search studies, one for each seed of the baseline, run through the budget.
    Random search does not enforce a constraint, so its goal holds none: the test judges its
    points against the bound itself."""
    return [runStudy(seed, policy=RANDOM_POLICY, constrained=False) for seed in RANDOM_SEEDS]


class TestTheProblem:
    def test_the_best_feasible_point_is_on_the_boundary_and_the_free_optimum_is_not_feasible(
        self,
    ) -> None:
        edge = CENTER + math.sqrt(BOUND / 2.0)

        at_edge = evaluate(edge, edge)

        assert at_edge["yield"] == pytest.approx(OPTIMUM)
        assert at_edge["violation"] == pytest.approx(BOUND)
        # The yield is largest at (1, 1), which breaks the constraint by far.
        assert evaluate(1.0, 1.0)["violation"] > 5 * BOUND

    def test_no_feasible_point_of_a_fine_grid_beats_the_optimum(self) -> None:
        step = 1.0 / 200.0
        steps = [index * step for index in range(201)]
        points = [evaluate(x1, x2) for x1 in steps for x2 in steps]

        feasible = [p["yield"] for p in points if p["violation"] <= BOUND]

        assert max(feasible) <= OPTIMUM + 1e-9
        # The grid cannot land on the optimum, so its best point is under it by less than
        # one step.
        assert max(feasible) == pytest.approx(OPTIMUM, abs=step)
        # A point drawn at random is feasible about once in four: the constraint matters.
        assert 0.2 < len(feasible) / len(points) < 0.35


class TestTheDefaultPolicy:
    def test_the_goal_with_a_constraint_takes_a_recipe_that_enforces_it(
        self, constrainedStudies: list[Study]
    ) -> None:
        assert "policy" not in CONFIG
        for study in constrainedStudies:
            assert study.describe()["policy"]["origin"] == "recipe"
            assert study.resolvedPolicyConfig()["acquisition"]["type"] == "qlog_nei_v1"

    def test_it_designs_first_and_then_fits_a_model(
        self, constrainedStudies: list[Study]
    ) -> None:
        for study in constrainedStudies:
            start = study.resolvedPolicyConfig()["model_phase_start"]

            phases = [trial.metadata["phase"] for trial in study.trials()]

            assert start == DESIGN_SIZE
            assert phases == ["design"] * start + ["model"] * (BUDGET - start)


class TestTheLoop:
    def test_the_budget_is_spent_one_ask_and_one_tell_at_a_time(
        self, constrainedStudies: list[Study]
    ) -> None:
        for study in constrainedStudies:
            trials = study.trials()

            assert study.ask_count == BUDGET
            assert [trial.id for trial in trials] == list(range(BUDGET))
            assert [trial.state for trial in trials] == [TrialState.completed] * BUDGET

    def test_every_suggestion_is_inside_the_bounds(
        self, constrainedStudies: list[Study]
    ) -> None:
        for study in constrainedStudies:
            for trial in study.trials():
                assert 0.0 <= trial.parameters["x1"] <= 1.0
                assert 0.0 <= trial.parameters["x2"] <= 1.0


class TestTheConstraintTravelsFromTheGoalIntoTheAcquisition:
    def test_the_study_that_holds_the_constraint_breaks_it_less_than_the_one_that_does_not(
        self, constrainedStudies: list[Study], freeStudy: Study
    ) -> None:
        held = violationRate(constrainedStudies[0])
        free = violationRate(freeStudy)

        # Both are the same problem and the same seed, and differ in the goal alone.
        assert free - held >= 0.4, (held, free)

    @pytest.mark.parametrize(
        "policy", [LOG_EI_POLICY, RANDOM_POLICY], ids=["log_ei_v1", "random"]
    )
    def test_a_policy_that_cannot_enforce_the_constraint_is_refused_when_the_study_is_built(
        self, policy: dict[str, Any]
    ) -> None:
        with pytest.raises(CompatibilityError) as caught:
            Study.fromConfig(studyConfig(0, policy=policy))

        # The message says what is unmet, who needs it and which entries would meet it.
        lines = caught.value.message.splitlines()
        assert "1 need is not met" in lines[0]
        assert lines[1].startswith("Need 'outcome_constraints:supported'")
        assert lines[2].strip() == "needed by: goal 'optimize_v1'"
        assert lines[3].strip().startswith("supported by: ")
        assert "acquisition 'qlog_nei_v1'" in lines[3]
        assert "acquisition 'log_ei_v1'" not in lines[3]
        assert caught.value.suggestion

    def test_the_same_policy_is_accepted_when_the_goal_holds_no_constraint(self) -> None:
        study = Study.fromConfig(studyConfig(0, policy=LOG_EI_POLICY, constrained=False))

        assert study.resolvedPolicyConfig()["acquisition"]["type"] == "log_ei_v1"

    def test_the_entry_that_the_message_names_is_accepted_with_the_constraint(self) -> None:
        policy = copy.deepcopy(LOG_EI_POLICY)
        policy["acquisition"] = {"type": "qlog_nei_v1"}

        study = Study.fromConfig(studyConfig(0, policy=policy))

        assert study.resolvedPolicyConfig()["acquisition"]["type"] == "qlog_nei_v1"


class TestTheBestFeasiblePoint:
    def test_analyze_returns_the_trial_with_the_best_yield_among_the_feasible_ones(
        self, constrainedStudies: list[Study]
    ) -> None:
        for study in constrainedStudies:
            results = study.analyze()

            assert len(results) == 1
            best = results[0]
            assert isinstance(best, BestPointResult)
            assert best.analysis == "best_observed_v1"
            trials = completed(study)
            # The oracle is the history: the best yield among the trials that met the bound.
            leader = bestFeasible(trials)
            assert best.trial_id == leader.id
            assert best.n_completed == BUDGET
            assert best.n_feasible == sum(not violates(trial) for trial in trials)
            assert best.values is not None
            assert best.values["violation"] <= BOUND
            assert best.values["yield"] == outcomesOf(leader)["yield"]

    def test_the_best_feasible_point_is_close_to_the_known_optimum(
        self, constrainedStudies: list[Study]
    ) -> None:
        for study in constrainedStudies:
            best = study.analyze()[0]

            assert isinstance(best, BestPointResult) and best.values is not None
            assert best.values["yield"] >= OPTIMUM_BAR, (best.values["yield"], OPTIMUM)
            assert best.values["yield"] <= OPTIMUM + 1e-9


class TestAcceptance:
    def test_the_baseline_is_random_search_with_the_same_budget(
        self, baseline: list[Study]
    ) -> None:
        assert len(baseline) == len(RANDOM_SEEDS)
        for study, seed in zip(baseline, RANDOM_SEEDS, strict=True):
            assert study.toConfig()["policy"]["type"] == "random_policy_v1"
            assert study.seed == seed
            assert len(completed(study)) == BUDGET

    def test_after_the_design_the_suggestions_break_the_constraint_less_than_random_search(
        self, constrainedStudies: list[Study], baseline: list[Study]
    ) -> None:
        reached = [violationRate(study) for study in constrainedStudies]
        random_rates = [violationRate(study) for study in baseline]
        median = statistics.median(random_rates)

        assert statistics.median(reached) < median
        # No study stalls on this problem, so each one must beat the bar by itself.
        assert max(reached) < median, (
            f"the default policy broke the constraint in {sorted(reached)} of its suggestions "
            f"after the design of {DESIGN_SIZE} points (seeds {STUDY_SEEDS}); random search "
            f"broke it in a median of {median:.2f} of its points over seeds {RANDOM_SEEDS[0]} "
            f"to {RANDOM_SEEDS[-1]} (lowest of them {min(random_rates):.2f})"
        )


class TestTheLimitThatThisTestWorksAround:
    @pytest.mark.xfail(
        strict=False,
        reason=(
            "finding (a) of P9-03: when no sample of the baseline is feasible, BoTorch draws "
            "from torch's global random state, which planexs does not seed (specification "
            "3.7). It passes by itself once that is fixed, and then `runStudy` no longer "
            "needs to seed torch."
        ),
    )
    def test_a_study_with_a_constraint_is_reproducible_from_its_seed_alone(self) -> None:
        first = firstModelSuggestion(2, global_seed=1)
        second = firstModelSuggestion(2, global_seed=2)

        assert first == second


class TestTheExample:
    def test_the_example_runs_from_configuration_and_prints_its_report(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        spec = importlib.util.spec_from_file_location("uc03_outcome_constraints", EXAMPLE)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        module.main(budget=7, study_seed=0, baseline_seeds=(1, 2))

        report = capsys.readouterr().out
        for expected in (
            "UC-3",
            "1. What the caller writes",
            "outcome_constraints",
            "2. The 7 experiments",
            "3. What the constraint changed",
            "random search",
            "4. The result",
            "5. An acquisition that cannot enforce the constraint",
            "not compatible",
        ):
            assert expected in report

        lines = report.splitlines()
        phases = [
            line.split()[1] for line in lines if re.match(r"^\s+\d+\s+(design|model)\s", line)
        ]
        assert phases == ["design"] * DESIGN_SIZE + ["model"] * 2
        # The best point of the table and of the map is the one that analyze() reports.
        assert sum("<- reported by analyze()" in line for line in lines) == 1
        assert sum(line.count("*") for line in lines if "|" in line) == 1
