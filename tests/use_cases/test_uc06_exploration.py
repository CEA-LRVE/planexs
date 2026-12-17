"""UC-6: pure exploration, learning a function everywhere with no direction (roadmap task
P9-06; specification 7, FR21).

The scenario is a study as a caller gives it: a configuration with a search space, one
continuous outcome and an explore goal, which says what to learn and not what to look for.
Nothing is maximized or minimized, so the aim is a surrogate that is accurate over the whole
search space (active learning). The test drives the study through the loop of specification
5.2 (ask, evaluate, tell) on a function that is known everywhere, and compares what the model
learned with what it learns from a random design of the same size, which is the registered
`random_policy_v1` policy written into the same configuration (FR27). No component class is
imported: everything is selected by name, so the test also stands for the rule that a use case
runs from configuration plus registered components (specification 7.2).

The function is `f(x1, x2) = sin(6 x1) + 0.5 cos(4 x2)` on [0, 1]^2: smooth, and with a
different wavelength along each parameter, so that a model has to learn how fast it changes in
each direction. Its error is measured on a regular 20 x 20 grid of cell centres, which is held
out: the study never evaluates it.

What is checked, in the order of the card:

- a goal with no policy takes the exploration recipe (an exact GP and the negative integrated
  variance), and the policy of the test is that recipe with one number lowered (see below);
- the loop spends its budget one ask and one tell at a time, inside the bounds, with the
  design first and the model after it;
- the acquisition has no direction: an acquisition of an exploration is refused with a goal
  that has one, with the message of the compatibility check, and a study that maximizes the
  same function learns it worse than the exploration does;
- the root mean squared error of the surrogate's mean on the held-out grid is lower than that
  of random designs with the same number of evaluations, by median over the stated seeds, and
  low in itself;
- `Study.analyze` answers by default with the leave-one-out diagnostics of the model, the
  analysis that the explore goal proposes;
- a study is reproducible from its seed.

What is not checked: noise (the evaluations are exact, so the model's noise is inferred and
small), a function of more than two parameters, and the default recipe running as it is (see
the next paragraph).

**Why the policy is written out.** The exploration recipe averages the variance of the model
over `n_points` points of the search space, 512 by default, and scores every candidate at every
one of them. On this problem that is too much for an ordinary machine: in a measurement made
for this card (finding (a) of P9-06 in docs/ROADMAP.md), the first model-phase ask took 10 s
and 2.1 GB, and the next one went past 6 GB and was stopped. The test therefore writes the
policy of the recipe out, with `n_points` of 64, which is configuration, and a check says that
it is the recipe in everything else.
"""

from __future__ import annotations

import copy
import importlib.util
import math
import re
import statistics
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from planexs.analyses.LooCrossValidationResult import LooCrossValidationResult
from planexs.core.CompatibilityError import CompatibilityError
from planexs.domain.TrialState import TrialState
from planexs.study.Study import Study

# ---------------------------------------------------------------------------------------------
# The acceptance numbers, and how they were chosen.
#
# The scenario. A smooth function of two parameters with a different wavelength along each, so
# that a model has to learn how fast the function changes in each direction, and a range of 3
# on the held-out grid. Its error is the root mean squared error of the mean of the surrogate
# at the 400 cell centres of a regular grid that no study evaluates.
#
# What is compared. The model that each design gives: the exploration (the recipe with a
# written-out `n_points`), random designs (`random_policy_v1` in the same configuration), and,
# to show that "no direction" matters, studies that maximize the same function (the default
# recipe of an optimize goal). Every design has the same number of evaluations, and the same
# surrogate, an exact GP, is fitted to each, so what differs is where the function was
# evaluated.
#
# The budget and the average. 20 evaluations, 5 of design and 15 of the model, and 64 points
# for the average, were fixed before the first measurement and not changed. 20 is a small
# budget for this function, which is where the choice of points matters: with a large one every
# design learns it well and the comparison says little. 64 is a power of two, an eighth of the
# recipe's 512, and enough for two parameters (32 gave the same result). An exploration study
# takes 17 to 20 s, a study that maximizes 9 to 10 s and a random design less than a second,
# so there are 3 studies of each of the first two and 15 random designs.
#
# The numbers, measured for the seeds 0 to 2 of the studies and 10 to 24 of the random designs
# (run twice, in two processes, with the same result):
#   - error of the exploration: 0.0231, 0.0194, 0.0186. Median 0.0194, which is 0.65 % of the
#     range;
#   - error of the random designs: median 0.0715, lowest 0.0378, highest 0.2458. Each study
#     is below the median by a factor of 3.1 to 3.8, and the median is lower by a factor of
#     3.7. The worst study is below the best of the 15 random designs, but the claim is about
#     the median, as in UC-1 and UC-4: the best of fifteen random designs can be better than a
#     study, and that is not a failure;
#   - error of the studies that maximize: 0.1573, 0.1659, 0.1427, a median 8.1 times that of
#     the exploration. They find the maximum, and learn the function near it;
#   - leave-one-out error of the exploration, as a share of the spread of the measured values:
#     0.14 to 0.16.
#
# The bars follow from them and are loose on purpose: each exploration study under the median
# random design; the median error at least `RANDOM_FACTOR` (2) times lower than that of the
# random designs (measured 3.7) and `MAXIMIZE_FACTOR` (2) times lower than that of the studies
# that maximize (measured 8.1); at most `ERROR_BOUND` (2 %) of the range, 0.06 (measured
# 0.0231, 0.8 %); a leave-one-out error under a quarter of the spread (measured 0.16 at most).
# ---------------------------------------------------------------------------------------------

#: The number of evaluations of every study: 5 of the design and 15 of the model.
BUDGET = 20

#: The number of evaluations that the design takes: `max(5, 2 d)` for two parameters.
DESIGN_SIZE = 5

#: The number of points that the acquisition averages the variance over. The recipe takes 512;
#: see the end of the module docstring.
N_POINTS = 64

#: The seeds of the studies of the exploration, and of the studies that maximize.
STUDY_SEEDS = (0, 1, 2)

#: The seeds of the random designs: none is the seed of a study. Fifteen, an odd number, so
#: that the median is the result of an actual run.
RANDOM_SEEDS = tuple(range(10, 25))

#: The number of cells of the held-out grid along each parameter.
GRID_SIZE = 20

#: The largest error, as a share of the range of the function, that a study may have on the
#: held-out grid.
ERROR_BOUND = 0.02

#: How many times lower than the median of the random designs the median error of the
#: exploration has to be.
RANDOM_FACTOR = 2.0

#: How many times lower than the median of the studies that maximize the median error of the
#: exploration has to be.
MAXIMIZE_FACTOR = 2.0

EXAMPLE = Path(__file__).parents[2] / "examples" / "uc06_exploration.py"

SEARCH_SPACE: dict[str, Any] = {
    "parameters": [
        {"type": "range", "name": "x1", "bounds": [0.0, 1.0]},
        {"type": "range", "name": "x2", "bounds": [0.0, 1.0]},
    ]
}

EXPLORE_GOAL: dict[str, Any] = {"type": "explore_v1"}

MAXIMIZE_GOAL: dict[str, Any] = {"type": "optimize_v1", "outcomes": {"y": "maximize"}}


def explorePolicy(n_points: int = N_POINTS) -> dict[str, Any]:
    """The policy that the exploration recipe resolves to, with the number of points of the
    acquisition set to `n_points`. It is written out in full because the recipe takes no
    setting for that number."""
    return {
        "type": "composed_v1",
        "design": {"type": "sobol_v1", "n_points": DESIGN_SIZE},
        "surrogate": {"type": "single_task_gp_v1"},
        "acquisition": {"type": "neg_integrated_variance_v1", "n_points": n_points},
        "acquisition_optimizer": {"type": "botorch_mixed_v1"},
    }


RANDOM_POLICY: dict[str, Any] = {"type": "random_policy_v1"}

#: The surrogate that every error is measured with: the one that the exploration uses, named
#: for the studies that have none (random search), and for the ones that maximize so that the
#: same model is fitted to each design. What differs is the points at which the function was
#: evaluated.
SURROGATE: dict[str, Any] = {"type": "single_task_gp_v1"}


def truth(x1: float, x2: float) -> float:
    """The function that is learned. It is exact: the evaluations carry no noise."""
    return math.sin(6.0 * x1) + 0.5 * math.cos(4.0 * x2)


def evaluate(parameters: Mapping[str, Any]) -> dict[str, float]:
    """The evaluation that a caller does between an ask and a tell."""
    return {"y": truth(parameters["x1"], parameters["x2"])}


def studyConfig(
    seed: int, *, goal: dict[str, Any] = EXPLORE_GOAL, policy: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The configuration of a study of the scenario. With `policy=None` it holds none, so the
    study takes the recipe of its goal."""
    config: dict[str, Any] = {
        "problem": {
            "search_space": copy.deepcopy(SEARCH_SPACE),
            "outcomes": [{"name": "y", "type": "continuous"}],
        },
        "goal": copy.deepcopy(goal),
        "seed": seed,
    }
    if policy is not None:
        config["policy"] = copy.deepcopy(policy)
    return config


def runStudy(
    seed: int,
    *,
    goal: dict[str, Any] = EXPLORE_GOAL,
    policy: dict[str, Any] | None = None,
    budget: int = BUDGET,
) -> Study:
    """Builds a study from its configuration and spends the budget on it, one ask and one tell
    at a time."""
    study = Study.fromConfig(studyConfig(seed, goal=goal, policy=policy))
    for _ in range(budget):
        (trial,) = study.ask(1)
        study.tell(trial.id, evaluate(trial.parameters))
    return study


def heldOutGrid() -> list[dict[str, float]]:
    """The cell centres of a regular grid of the search space, which no study evaluates."""
    centres = [(i + 0.5) / GRID_SIZE for i in range(GRID_SIZE)]
    return [{"x1": x1, "x2": x2} for x1 in centres for x2 in centres]


def heldOutError(study: Study, surrogate: Mapping[str, Any] | None = SURROGATE) -> float:
    """The root mean squared error of the mean of a surrogate fitted to the completed trials,
    on the held-out grid. With `surrogate=None` it is the surrogate of the policy."""
    grid = heldOutGrid()
    fitted = study.surrogate(surrogate) if surrogate is not None else study.surrogate()
    mean = fitted.predict(grid).mean["y"]
    return math.sqrt(
        statistics.fmean(
            (m - truth(p["x1"], p["x2"])) ** 2 for m, p in zip(mean, grid, strict=True)
        )
    )


def responseRange() -> float:
    """The range of the function on the held-out grid, the unit of the error bound."""
    values = [truth(p["x1"], p["x2"]) for p in heldOutGrid()]
    return max(values) - min(values)


@pytest.fixture(scope="module")
def exploreStudies() -> list[Study]:
    return [runStudy(seed, policy=explorePolicy()) for seed in STUDY_SEEDS]


@pytest.fixture(scope="module")
def maximizeStudies() -> list[Study]:
    return [runStudy(seed, goal=MAXIMIZE_GOAL) for seed in STUDY_SEEDS]


@pytest.fixture(scope="module")
def randomStudies() -> list[Study]:
    return [runStudy(seed, policy=RANDOM_POLICY) for seed in RANDOM_SEEDS]


@pytest.fixture(scope="module")
def exploreErrors(exploreStudies: list[Study]) -> list[float]:
    return [heldOutError(study) for study in exploreStudies]


@pytest.fixture(scope="module")
def maximizeErrors(maximizeStudies: list[Study]) -> list[float]:
    return [heldOutError(study) for study in maximizeStudies]


@pytest.fixture(scope="module")
def randomErrors(randomStudies: list[Study]) -> list[float]:
    return [heldOutError(study) for study in randomStudies]


def recipeOf(study: Study) -> dict[str, Any]:
    """The resolved configuration of the policy of a study, as a dictionary."""
    return study.resolvedPolicyConfig()


class TestTheProblem:
    def test_the_response_has_a_range_that_the_error_bound_is_a_share_of(self) -> None:
        # sin(6 x1) takes -1 to 1 and 0.5 cos(4 x2) takes -0.5 to 0.5 on the unit square, so
        # the range is 3 on the exact function and a little under on the grid.
        assert 2.9 < responseRange() <= 3.0

    def test_the_held_out_grid_is_not_a_point_that_a_study_evaluated(
        self, exploreStudies: list[Study], randomStudies: list[Study]
    ) -> None:
        grid = {(round(p["x1"], 9), round(p["x2"], 9)) for p in heldOutGrid()}

        for study in [*exploreStudies, *randomStudies]:
            for trial in study.trials():
                point = (round(trial.parameters["x1"], 9), round(trial.parameters["x2"], 9))
                assert point not in grid


class TestTheDefaultRecipe:
    def test_a_goal_with_no_policy_takes_the_exploration_recipe(self) -> None:
        study = Study.fromConfig(studyConfig(0))

        policy = recipeOf(study)

        assert "policy" not in studyConfig(0)
        assert study.describe()["policy"]["origin"] == "recipe"
        assert policy["design"]["type"] == "sobol_v1"
        assert policy["surrogate"]["type"] == "single_task_gp_v1"
        assert policy["acquisition"]["type"] == "neg_integrated_variance_v1"
        assert policy["acquisition_optimizer"]["type"] == "botorch_mixed_v1"
        assert policy["model_phase_start"] == DESIGN_SIZE

    def test_the_policy_of_the_test_is_that_recipe_with_a_smaller_average(self) -> None:
        recipe = recipeOf(Study.fromConfig(studyConfig(0)))
        written = recipeOf(Study.fromConfig(studyConfig(0, policy=explorePolicy())))

        assert recipe["acquisition"]["n_points"] > N_POINTS
        assert written["acquisition"]["n_points"] == N_POINTS
        recipe["acquisition"]["n_points"] = N_POINTS
        assert written == recipe


class TestTheLoop:
    def test_the_budget_is_spent_one_ask_and_one_tell_at_a_time(
        self, exploreStudies: list[Study]
    ) -> None:
        for study in exploreStudies:
            trials = study.trials()

            assert study.ask_count == BUDGET
            assert [trial.id for trial in trials] == list(range(BUDGET))
            assert [trial.state for trial in trials] == [TrialState.completed] * BUDGET

    def test_it_designs_first_and_then_fits_a_model(self, exploreStudies: list[Study]) -> None:
        for study in exploreStudies:
            phases = [trial.metadata["phase"] for trial in study.trials()]

            assert phases == ["design"] * DESIGN_SIZE + ["model"] * (BUDGET - DESIGN_SIZE)

    def test_every_suggestion_is_inside_the_bounds(self, exploreStudies: list[Study]) -> None:
        for study in exploreStudies:
            for trial in study.trials():
                assert 0.0 <= trial.parameters["x1"] <= 1.0
                assert 0.0 <= trial.parameters["x2"] <= 1.0


class TestTheExplorationHasNoDirection:
    def test_its_acquisition_is_refused_with_a_goal_that_has_one(self) -> None:
        config = studyConfig(0, goal=MAXIMIZE_GOAL, policy=explorePolicy())

        with pytest.raises(CompatibilityError) as raised:
            Study.fromConfig(config)

        lines = raised.value.message.splitlines()
        assert "1 need is not met" in lines[0]
        assert any("Need 'goal:explore'" in line for line in lines)
        assert any(
            "needed by: acquisition 'neg_integrated_variance_v1'" in line for line in lines
        )
        assert any("supported by: goal 'explore_v1'" in line for line in lines)
        assert raised.value.suggestion

    def test_a_study_that_maximizes_the_same_function_learns_it_worse(
        self, exploreErrors: list[float], maximizeErrors: list[float]
    ) -> None:
        explore = statistics.median(exploreErrors)
        maximize = statistics.median(maximizeErrors)

        assert maximize >= MAXIMIZE_FACTOR * explore, (explore, maximize)

    def test_the_study_that_maximizes_is_the_default_recipe_of_its_goal(
        self, maximizeStudies: list[Study]
    ) -> None:
        for study in maximizeStudies:
            assert study.describe()["policy"]["origin"] == "recipe"
            assert recipeOf(study)["acquisition"]["type"] != "neg_integrated_variance_v1"


class TestAcceptance:
    def test_the_baseline_is_random_search_with_the_same_budget(
        self, randomStudies: list[Study]
    ) -> None:
        for study in randomStudies:
            assert study.describe()["policy"]["type"] == "random_policy_v1"
            assert study.ask_count == BUDGET
            assert len(study.trials()) == BUDGET

    def test_each_study_learns_the_function_better_than_the_median_random_design(
        self, exploreErrors: list[float], randomErrors: list[float]
    ) -> None:
        median = statistics.median(randomErrors)

        assert max(exploreErrors) < median, (exploreErrors, median)

    def test_the_median_error_is_a_factor_lower_than_that_of_random_designs(
        self, exploreErrors: list[float], randomErrors: list[float]
    ) -> None:
        explore = statistics.median(exploreErrors)
        random = statistics.median(randomErrors)

        assert random >= RANDOM_FACTOR * explore, (explore, random)

    def test_the_error_is_small_in_itself(self, exploreErrors: list[float]) -> None:
        bound = ERROR_BOUND * responseRange()

        assert max(exploreErrors) <= bound, (exploreErrors, bound)

    def test_the_surrogate_of_the_policy_is_the_one_that_was_measured(
        self, exploreStudies: list[Study], exploreErrors: list[float]
    ) -> None:
        for study, error in zip(exploreStudies, exploreErrors, strict=True):
            assert heldOutError(study, None) == pytest.approx(error, abs=1e-6)


class TestTheDefaultAnalysis:
    def test_analyze_answers_with_the_leave_one_out_diagnostics_of_the_model(
        self, exploreStudies: list[Study]
    ) -> None:
        for study in exploreStudies:
            (result,) = study.analyze()

            assert isinstance(result, LooCrossValidationResult)
            assert result.analysis == "loo_cross_validation_v1"
            assert result.n_observations == BUDGET
            assert [len(outcome.points) for outcome in result.outcomes] == [BUDGET]

    def test_the_model_predicts_each_point_from_the_others_far_better_than_the_mean_does(
        self, exploreStudies: list[Study]
    ) -> None:
        for study in exploreStudies:
            (result,) = study.analyze()
            points = result.outcomes[0].points
            error = math.sqrt(statistics.fmean((p.observed - p.mean) ** 2 for p in points))
            spread = statistics.pstdev(p.observed for p in points)

            assert error < 0.25 * spread, (error, spread)


class TestReproducibility:
    def test_a_study_is_reproducible_from_its_seed(self) -> None:
        # A small average and three model asks are enough: what is tested is the seed.
        policy = explorePolicy(8)

        first = runStudy(3, policy=policy, budget=DESIGN_SIZE + 3)
        second = runStudy(3, policy=policy, budget=DESIGN_SIZE + 3)
        other = runStudy(4, policy=policy, budget=DESIGN_SIZE + 3)

        def points(study: Study) -> list[tuple[float, float]]:
            return [(t.parameters["x1"], t.parameters["x2"]) for t in study.trials()]

        assert points(first) == points(second)
        assert points(first) != points(other)


class TestTheExample:
    def test_the_example_runs_from_configuration_and_prints_its_report(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        spec = importlib.util.spec_from_file_location("uc06_exploration", EXAMPLE)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        module.main(budget=7, study_seed=0, baseline_seeds=(1, 2))

        report = capsys.readouterr().out
        for expected in (
            "UC-6",
            "1. What the caller writes",
            "explore_v1",
            "2. The 7 measurements",
            "3. How well the model learned",
            "random design",
            "4. What the study reports",
            "5. An exploration has no direction",
            "not compatible",
        ):
            assert expected in report

        lines = report.splitlines()
        phases = [
            line.split()[1] for line in lines if re.match(r"^\s+\d+\s+(design|model)\s", line)
        ]
        assert phases == ["design"] * DESIGN_SIZE + ["model"] * 2
