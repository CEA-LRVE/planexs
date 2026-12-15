"""UC-4: level-set estimation of a continuous outcome, in one and in two dimensions.

This is the use case of the specification (section 7) for a goal that is not optimization: find
the region where an outcome is above a level, and where its boundary is (FR20). A caller states
the problem and the goal in a configuration, names no policy, and lets the study decide when it
has found the boundary well enough, with the stopping criterion `level_set_resolved_v1` (FR28).

Two functions whose level sets are known exactly are used, so that the answer can be checked:

- **one dimension**: `f(x) = sin(4 pi x)` on [0, 1] at the level 0.5, whose level set is the
  four points 1/24, 5/24, 13/24 and 17/24;
- **two dimensions**: `f(x1, x2) = (x1 - 0.2)^2 + (x2 + 0.1)^2` on [-1, 1]^2 at the level 0.4,
  whose level set is the circle of radius sqrt(0.4) centred on (0.2, -0.1).

What the example shows:

- the study is built from a configuration alone, a YAML text that holds a problem and a
  level-set goal and names no policy, so the study takes the default recipe of its goal, which
  for a continuous level set is an exact GP with the straddle acquisition;
- the loop of section 5.2 (ask, evaluate, tell) with a question after every tell: can the study
  stop (`shouldStop`)? The criterion says so when the share of candidates that the model cannot
  place on one side of the level falls below a threshold that the caller wrote down;
- `analyze()` with no argument runs the estimate that the study was configured to report, and
  the example reads the boundary that the model predicts from it, so as to say how far it is
  from the true level set;
- the same configuration with `policy: {type: random_policy_v1}` is a random design, selected
  by name like any other policy. It has no model, so its estimate is made with the same GP,
  named for the analysis (`analyze(surrogate=...)`), on the same candidates: the only
  difference is where the function was evaluated.

While the history is still short, the surrogate logs a warning for each fit on fewer than 5
observations ("the uncertainty estimates of the model are low-confidence"). It is not an error:
it is the model saying that it is not to be trusted yet, and `level_set_resolved_v1` does not
end a study on such a fit unless it is told to (`stop_on_low_data_fit`).

The acceptance test of the same use case is `tests/use_cases/test_uc04_level_set.py`, which
states the budget and the seeds, and says why the boundary is measured as it is.

Run with:
    uv run python examples/uc04_level_set.py
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from planexs.analyses.LevelSetEstimateResult import LevelSetEstimateResult
from planexs.core.configFiles import parseConfig
from planexs.study.Study import Study

#: The seed of the study of the default recipe.
STUDY_SEED = 0

#: The seeds of the random-design runs that it is compared with: the same as the acceptance
#: test, and none is the seed of the study.
BASELINE_SEEDS = tuple(range(1, 16))

#: The surrogate that the analyses of a random-design study read, since that study has none.
BASELINE_SURROGATE = {"type": "single_task_gp_v1"}

#: What the caller writes for the one-dimensional scenario: the problem and the goal. There is
#: no policy: the goal proposes one.
CONFIG_1D = """
problem:
  search_space:
    parameters:
      - {type: range, name: x, bounds: [0.0, 1.0]}
  outcomes:
    - {name: y, type: continuous}
goal:
  type: level_set_v1
  outcome: y
  level: 0.5
"""

#: The same for the two-dimensional scenario.
CONFIG_2D = """
problem:
  search_space:
    parameters:
      - {type: range, name: x1, bounds: [-1.0, 1.0]}
      - {type: range, name: x2, bounds: [-1.0, 1.0]}
  outcomes:
    - {name: y, type: continuous}
goal:
  type: level_set_v1
  outcome: y
  level: 0.4
"""

_CROSSINGS = (1 / 24, 5 / 24, 13 / 24, 17 / 24)
_CENTRE = (0.2, -0.1)
_RADIUS = math.sqrt(0.4)


@dataclass(frozen=True)
class Scenario:
    """A function with a known level set, and what follows from knowing it."""

    title: str
    yaml: str
    parameters: tuple[tuple[str, float, float], ...]
    function: Callable[..., float]
    distance: Callable[[Mapping[str, float]], float]
    level_set: tuple[Mapping[str, float], ...]
    grid_size: int
    threshold: float
    max_budget: int


SCENARIOS = (
    Scenario(
        title="one dimension: sin(4 pi x) = 0.5 on [0, 1]",
        yaml=CONFIG_1D,
        parameters=(("x", 0.0, 1.0),),
        function=lambda x: math.sin(4.0 * math.pi * x),
        distance=lambda p: min(abs(p["x"] - crossing) for crossing in _CROSSINGS),
        level_set=tuple({"x": crossing} for crossing in _CROSSINGS),
        grid_size=1001,
        threshold=0.03,
        max_budget=40,
    ),
    Scenario(
        title="two dimensions: a circle of radius 0.632 in [-1, 1]^2",
        yaml=CONFIG_2D,
        parameters=(("x1", -1.0, 1.0), ("x2", -1.0, 1.0)),
        function=lambda x1, x2: (x1 - _CENTRE[0]) ** 2 + (x2 - _CENTRE[1]) ** 2,
        distance=lambda p: abs(
            math.hypot(p["x1"] - _CENTRE[0], p["x2"] - _CENTRE[1]) - _RADIUS
        ),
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
)


def grid(scenario: Scenario) -> list[dict[str, float]]:
    """The candidates of the estimate: a regular grid over the search space."""
    points: list[dict[str, float]] = [{}]
    for name, lower, upper in scenario.parameters:
        values = [
            lower + (upper - lower) * i / (scenario.grid_size - 1)
            for i in range(scenario.grid_size)
        ]
        points = [{**point, name: value} for point in points for value in values]
    return points


def studyConfig(
    scenario: Scenario,
    seed: int,
    policy: dict[str, Any] | None = None,
    *,
    stop: bool = True,
) -> dict[str, Any]:
    """The configuration of a study: what the caller wrote, a seed, the estimate that the study
    reports, and, for the study that decides when to stop, the criterion.

    Args:
        scenario: The scenario.
        seed: The seed of the study.
        policy: The configuration of a policy by name, or `None` for the default recipe.
        stop: Whether to give the study the `level_set_resolved_v1` criterion.
    """
    config: dict[str, Any] = parseConfig(scenario.yaml, "yaml")
    estimate = {
        "type": "level_set_estimate_v1",
        "grid": grid(scenario),
        "n_boundary_points": 16,
    }
    config["seed"] = seed
    config["analyses"] = [estimate]
    if policy is not None:
        config["policy"] = policy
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


def runUntilResolved(scenario: Scenario, seed: int = STUDY_SEED) -> tuple[Study, str]:
    """Runs the loop until the criterion says to stop, or the budget of the scenario is spent.

    Returns:
        The study, and what the last `shouldStop` said, with its reason.
    """
    study = Study.fromConfig(studyConfig(scenario, seed))
    for _ in range(scenario.max_budget):
        evaluate(scenario, study)
        answer = study.shouldStop()
        if answer.stop:
            break
    return study, answer.reason


def runRandom(scenario: Scenario, seed: int, budget: int) -> Study:
    """A study that is given random search as its policy, with `budget` evaluations."""
    study = Study.fromConfig(
        studyConfig(scenario, seed, {"type": "random_policy_v1"}, stop=False)
    )
    for _ in range(budget):
        evaluate(scenario, study)
    return study


def predictedBoundary(
    scenario: Scenario, study: Study, *, surrogate: dict[str, Any] | None = None
) -> list[dict[str, float]]:
    """The boundary that the model predicts: where the mean of the estimate crosses the level
    between two neighbouring candidates of the grid, the crossing placed by linear
    interpolation.

    Args:
        scenario: The scenario.
        study: A study with data.
        surrogate: The surrogate to read, for a study that has none of its own.
    """
    (result,) = study.analyze() if surrogate is None else study.analyze(surrogate=surrogate)
    assert isinstance(result, LevelSetEstimateResult)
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
    """The mean distance of the points to the true level set."""
    return statistics.fmean(scenario.distance(point) for point in points)


def main(baseline_seeds: Sequence[int] = BASELINE_SEEDS) -> None:
    """Runs both scenarios and the random-design baseline, and prints a short report.

    Args:
        baseline_seeds: The seeds of the random-design runs, one run for each.
    """
    print("UC-4: level-set estimation, stopped by level_set_resolved_v1")
    for scenario in SCENARIOS:
        study, reason = runUntilResolved(scenario)
        parts = {c["kind"]: c["type"] for c in study.describe()["components"]}
        budget = len(study.trials())
        reached = meanDistance(scenario, predictedBoundary(scenario, study))
        baseline = [
            meanDistance(
                scenario,
                predictedBoundary(
                    scenario, runRandom(scenario, seed, budget), surrogate=BASELINE_SURROGATE
                ),
            )
            for seed in baseline_seeds
        ]
        median = statistics.median(baseline)
        print()
        print(f"Scenario, {scenario.title}")
        print(
            f"Policy: default recipe, design {parts['design']}, "
            f"surrogate {parts['surrogate']}, acquisition {parts['acquisition']}"
        )
        print(
            f"Stopped after {budget} evaluations (the scenario allows {scenario.max_budget}):"
        )
        print(f"  {reason}")
        print(f"Predicted boundary: mean distance to the true level set {reached:.5f}")
        print(
            f"Random design: {len(baseline)} runs with the same {budget} evaluations, median "
            f"mean distance {median:.5f} (best {min(baseline):.5f}, worst {max(baseline):.5f})"
        )
        if reached < median:
            print(
                "The study is nearer to the level set than the median of random design, "
                f"by a factor of {median / reached:.1f}."
            )
        else:
            print("The study is not nearer to the level set than the median of random design.")


if __name__ == "__main__":
    main()
