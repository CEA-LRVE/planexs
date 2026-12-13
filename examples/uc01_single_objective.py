"""UC-1: single-objective optimization of a noisy function under a linear input constraint.

This is the first reference use case of the specification (section 7): the default policy and
the basic loop (FR1, FR4, FR9). A caller describes the problem and the goal in a configuration
and takes the default policy, then runs the loop of section 5.2: ask for a point, evaluate it
wherever and however the caller likes, tell the study what was measured.

The function is Branin-Hoo (Dixon and Szego, 1978) with Gaussian noise added to each
evaluation, to be minimized on `x1` in [-5, 10] and `x2` in [0, 15]. The constraint
`x1 + x2 <= 4` removes its three global minima (0.398), so the best feasible value, 2.386, is
on the boundary of the constraint, and a study that ignored the constraint would look for
points that it must not suggest.

What the example shows:

- the study is built from a configuration alone, here a YAML text that holds a problem and a
  goal and names no policy, so the study takes the default recipe of its goal;
- `describe()` says which recipe was taken and which components it is made of;
- `analyze()` with no argument runs the default analysis of the goal and returns the best
  trial;
- the same configuration with `policy: {type: random_policy_v1}` is random search, selected by
  name like any other policy, which gives the study something to be compared with.

The acceptance test of the same use case is `tests/use_cases/test_uc01_single_objective.py`,
which states the budget and the seeds, and says how they were chosen.

Run with:
    uv run python examples/uc01_single_objective.py
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from planexs.core.configFiles import parseConfig
from planexs.study.Study import Study

#: The number of evaluations of each study: the same budget as the acceptance test.
BUDGET = 20

#: The seed of the study of the default recipe.
STUDY_SEED = 0

#: The seeds of the random-search runs that it is compared with: the same as the acceptance
#: test, and none is the seed of the study.
BASELINE_SEEDS = tuple(range(1, 16))

#: The standard deviation of the noise of each evaluation, in the units of the outcome.
NOISE_STD = 1.0

#: What the caller writes: the problem (two real parameters, one linear constraint, one
#: continuous outcome) and the goal. There is no policy: the goal proposes one.
CONFIG_YAML = """
problem:
  search_space:
    parameters:
      - {type: range, name: x1, bounds: [-5.0, 10.0]}
      - {type: range, name: x2, bounds: [0.0, 15.0]}
    constraints:
      - {type: linear, coefficients: {x1: 1.0, x2: 1.0}, bound: 4.0, comparator: "<="}
  outcomes:
    - {name: y, type: continuous}
goal:
  type: optimize_v1
  outcomes: {y: minimize}
"""


def branin(x1: float, x2: float) -> float:
    """The Branin-Hoo function, the noise-free outcome of a parameterization.

    Args:
        x1: The first parameter, in [-5, 10].
        x2: The second parameter, in [0, 15].

    Returns:
        The value to be minimized.
    """
    b = 5.1 / (4.0 * math.pi**2)
    c = 5.0 / math.pi
    t = 1.0 / (8.0 * math.pi)
    return float((x2 - b * x1**2 + c * x1 - 6.0) ** 2 + 10.0 * (1.0 - t) * math.cos(x1) + 10.0)


def runStudy(seed: int, budget: int, policy: dict[str, Any] | None = None) -> Study:
    """Builds a study from the configuration and runs the loop of ask and tell on it.

    Args:
        seed: The seed of the study. It keys the noise of the evaluations too, so a run is a
            function of its seed.
        budget: The number of evaluations.
        policy: The configuration of a policy by name, or `None` for the default recipe of the
            goal.

    Returns:
        The study, with `budget` completed trials.
    """
    config = parseConfig(CONFIG_YAML, "yaml")
    config["seed"] = seed
    if policy is not None:
        config["policy"] = policy
    study = Study.fromConfig(config)
    noise = np.random.default_rng(seed)
    for _ in range(budget):
        (trial,) = study.ask(1)
        y = branin(trial.parameters["x1"], trial.parameters["x2"]) + NOISE_STD * noise.normal()
        study.tell(trial.id, {"y": y})
    return study


def bestPoint(study: Study) -> dict[str, Any]:
    """The answer to the goal of a study: its default analysis, as plain data.

    For an optimize goal of one outcome the default analysis is `best_observed_v1`, which needs
    no surrogate, so it answers for random search as it does for the default recipe.

    Args:
        study: A study with at least one completed trial.

    Returns:
        The result as a dictionary, with among others `trial_id`, `parameters` and `values`.
    """
    (best,) = study.analyze()
    return dict(best.toDict())


def main(budget: int = BUDGET, baseline_seeds: Sequence[int] = BASELINE_SEEDS) -> None:
    """Runs the study of the default recipe and the random-search baseline, and prints a short
    report.

    Args:
        budget: The number of evaluations of each study.
        baseline_seeds: The seeds of the random-search runs, one run for each.
    """
    study = runStudy(STUDY_SEED, budget)

    description = study.describe()
    parts = {c["kind"]: c["type"] for c in description["components"]}
    phases = Counter(trial.metadata["phase"] for trial in study.trials())
    answer = bestPoint(study)
    parameters = answer["parameters"]
    reached = answer["values"]["y"]

    baseline = [
        bestPoint(runStudy(seed, budget, {"type": "random_policy_v1"}))["values"]["y"]
        for seed in baseline_seeds
    ]
    median = statistics.median(baseline)

    print(f"UC-1: minimize a noisy Branin function under x1 + x2 <= 4, {budget} evaluations")
    print(
        f"Policy: default recipe (position {description['policy']['recipe_position']} of the "
        f"goal's recipes), {description['policy']['type']} with design {parts['design']}, "
        f"surrogate {parts['surrogate']}, acquisition {parts['acquisition']} and optimizer "
        f"{parts['acquisition_optimizer']}"
    )
    print(
        f"Spent: {phases['design']} evaluations from the design and "
        f"{phases['model']} from the model"
    )
    print(
        f"Best observed value: {reached:.3f} (trial {answer['trial_id']}: "
        f"x1={parameters['x1']:.3f}, x2={parameters['x2']:.3f}, "
        f"x1 + x2={parameters['x1'] + parameters['x2']:.3f})"
    )
    print(
        f"Baseline: {len(baseline)} runs of random search with the same budget, median best "
        f"observed value {median:.3f} (best {min(baseline):.3f}, worst {max(baseline):.3f})"
    )
    verdict = "beats" if reached < median else "does not beat"
    print(
        f"The default recipe {verdict} the median of random search by {median - reached:.3f}."
    )


if __name__ == "__main__":
    main()
