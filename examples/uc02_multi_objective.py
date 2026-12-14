"""UC-2: multi-objective optimization of two outcomes with a known Pareto front, without and
with weights.

This is the second reference use case of the specification (section 7): several outcomes and
the Pareto analysis (FR2). A caller describes the problem and the goal in a configuration and
takes the default policy, then runs the loop of section 5.2: ask for a point, evaluate it
wherever and however the caller likes, tell the study what was measured.

The problem is the first problem of Zitzler, Deb and Thiele (2000, "ZDT1") with two parameters,
read as a cost to minimize and a score to maximize. The best score that a cost allows is its
square root, reached when `x2` is 0, so the Pareto front is the curve `score = sqrt(cost)` for
a cost between 0 and 1. The hypervolume is measured from the worst result that still counts, a
cost of 1.1 and a score of -0.1, and the whole front has a hypervolume of 0.877.

What the example shows:

- the same problem and the same outcomes with two goals, and no policy in either: the goal
  proposes one. Without weights the outcomes are a Pareto problem and the study takes the
  recipe with a hypervolume acquisition; with weights they are one scalar preference, and the
  study takes the recipe with the acquisition of one objective;
- `analyze("pareto_front_v1")` returns the trials that no other trial beats in both outcomes,
  the Pareto front of what was evaluated. A goal with weights has a best point and no front, so
  `analyze()` with no argument returns that best point for it. The goal proposes no default
  analysis for a Pareto problem yet, which is why the front is asked for by name;
- random search is the same configuration with `policy: {type: random_policy_v1}`, selected by
  name like any other policy, and it gives the studies something to be compared with.

A study can stall on a corner of the front with the default policy, so the example, like the
acceptance test, runs five studies for each goal and compares their median with that of random
search. The test states the budget and the seeds, and says how they were chosen, in
`tests/use_cases/test_uc02_multi_objective.py`.

Run with (it takes about a minute):
    uv run python examples/uc02_multi_objective.py
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from planexs.core.configFiles import parseConfig
from planexs.study.Study import Study

#: The number of evaluations of each study: the same budget as the acceptance test.
BUDGET = 20

#: The seeds of the studies of the default recipe, for each goal: the same as the acceptance
#: test.
STUDY_SEEDS = tuple(range(5))

#: The seeds of the random-search runs that they are compared with: the same as the acceptance
#: test, and none is the seed of a study.
BASELINE_SEEDS = tuple(range(10, 25))

#: The worst result that still counts, in the units of the outcomes.
REFERENCE_COST = 1.1
REFERENCE_SCORE = -0.1

#: The scalarizing weights of the second goal, and the first part of its configuration text.
WEIGHTS = {"cost": 2.0, "score": 1.0}

#: What the caller writes: the problem (two real parameters, two continuous outcomes) and the
#: goal, which minimizes the cost and maximizes the score. There is no policy: the goal
#: proposes one.
CONFIG_YAML = """
problem:
  search_space:
    parameters:
      - {type: range, name: x1, bounds: [0.0, 1.0]}
      - {type: range, name: x2, bounds: [0.0, 1.0]}
  outcomes:
    - {name: cost, type: continuous}
    - {name: score, type: continuous}
goal:
  type: optimize_v1
  outcomes: {cost: minimize, score: maximize}
"""

#: One more line for the goal of `CONFIG_YAML`: with it the two outcomes are one scalar
#: preference, `score - 2 * cost`, and not a Pareto problem.
WEIGHTS_YAML = "  weights: {cost: 2.0, score: 1.0}\n"

Point = tuple[float, float]


def evaluate(x1: float, x2: float) -> dict[str, float]:
    """The two outcomes of a parameterization.

    Args:
        x1: The first parameter, in [0, 1]. It is the cost.
        x2: The second parameter, in [0, 1]. The score falls fast when it moves away from 0.

    Returns:
        The cost, to be minimized, and the score, to be maximized.
    """
    g = 1.0 + 9.0 * x2
    return {"cost": x1, "score": 1.0 - g * (1.0 - math.sqrt(x1 / g))}


def hypervolume(points: Sequence[Point]) -> float:
    """The area of the outcome space that `points` are better than the reference in, in both
    outcomes.

    Args:
        points: Pairs of a cost (lower is better) and a score (higher is better).

    Returns:
        The area, 0 if no point is better than the reference in both outcomes.
    """
    inside = sorted(
        (cost, score)
        for cost, score in points
        if cost < REFERENCE_COST and score > REFERENCE_SCORE
    )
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


def runStudy(
    seed: int, budget: int, *, weighted: bool = False, policy: dict[str, Any] | None = None
) -> Study:
    """Builds a study from the configuration and runs the loop of ask and tell on it.

    Args:
        seed: The seed of the study.
        budget: The number of evaluations.
        weighted: Whether the goal has `WEIGHTS`, so that its outcomes are one scalar
            preference and not a Pareto problem.
        policy: The configuration of a policy by name, or `None` for the default recipe of the
            goal.

    Returns:
        The study, with `budget` completed trials.
    """
    config = parseConfig(CONFIG_YAML + (WEIGHTS_YAML if weighted else ""), "yaml")
    config["seed"] = seed
    if policy is not None:
        config["policy"] = policy
    study = Study.fromConfig(config)
    for _ in range(budget):
        (trial,) = study.ask(1)
        study.tell(trial.id, evaluate(trial.parameters["x1"], trial.parameters["x2"]))
    return study


def pointsOf(study: Study) -> list[Point]:
    """The points that a study evaluated, as pairs of a cost and a score.

    Args:
        study: A study with completed trials.

    Returns:
        One pair for each completed trial, in order.
    """
    return [
        (trial.observation.values["cost"], trial.observation.values["score"])
        for trial in study.trials()
        if trial.observation is not None
    ]


def weightedValue(point: Point, weights: Mapping[str, float] = WEIGHTS) -> float:
    """What the goal with weights maximizes: each outcome in its own direction, weighted.

    Args:
        point: A cost and a score.
        weights: The weight of each outcome.

    Returns:
        `weights["score"] * score - weights["cost"] * cost`.
    """
    return weights["score"] * point[1] - weights["cost"] * point[0]


def recipeOf(study: Study) -> str:
    """The recipe of a study in one phrase: its position among the goal's recipes and the
    acquisition it takes.

    Args:
        study: A study that was given no policy.

    Returns:
        For example `"default recipe (position 1 of the goal's recipes), acquisition ..."`.
    """
    description = study.describe()
    parts = {c["kind"]: c["type"] for c in description["components"]}
    return (
        f"default recipe (position {description['policy']['recipe_position']} of the goal's "
        f"recipes), design {parts['design']}, acquisition {parts['acquisition']}"
    )


def main(
    budget: int = BUDGET,
    study_seeds: Sequence[int] = STUDY_SEEDS,
    baseline_seeds: Sequence[int] = BASELINE_SEEDS,
) -> None:
    """Runs the studies of both goals and the random-search baseline, and prints a short
    report.

    Args:
        budget: The number of evaluations of each study.
        study_seeds: The seeds of the studies of the default recipe, one study for each seed
            and for each goal.
        baseline_seeds: The seeds of the random-search runs, one run for each.
    """
    plain = [runStudy(seed, budget) for seed in study_seeds]
    scalar = [runStudy(seed, budget, weighted=True) for seed in study_seeds]
    random = [
        runStudy(seed, budget, policy={"type": "random_policy_v1"}) for seed in baseline_seeds
    ]

    seeds = f"seeds {study_seeds[0]} to {study_seeds[-1]}"
    print(
        f"UC-2: minimize cost and maximize score (ZDT1, two parameters), {budget} evaluations"
    )

    reached = [hypervolume(pointsOf(study)) for study in plain]
    random_reached = [hypervolume(pointsOf(study)) for study in random]
    print(f"Without weights (a Pareto problem), {len(plain)} studies, {seeds}:")
    print(f"  Policy: {recipeOf(plain[0])}")
    print(
        "  Hypervolume reached: "
        + ", ".join(f"{value:.3f}" for value in sorted(reached))
        + f" (median {statistics.median(reached):.3f}; the whole front has 0.877)"
    )
    # The study that stands for the others is the one with the median hypervolume.
    median_study = sorted(zip(reached, plain, strict=True), key=lambda pair: pair[0])[
        len(plain) // 2
    ][1]
    front = median_study.analyze("pareto_front_v1").toDict()
    costs = [point["values"]["cost"] for point in front["points"]]
    scores = [point["values"]["score"] for point in front["points"]]
    print(
        f"  Pareto front of the study of seed {median_study.seed}: {len(costs)} points of "
        f"{front['n_completed']} evaluated, cost {min(costs):.3f} to {max(costs):.3f}, "
        f"score {min(scores):.3f} to {max(scores):.3f}"
    )
    print(
        f"  Baseline: {len(random)} runs of random search with the same budget, median "
        f"hypervolume {statistics.median(random_reached):.3f} "
        f"(best {max(random_reached):.3f}, worst {min(random_reached):.3f})"
    )
    verdict = (
        "beats"
        if statistics.median(reached) > statistics.median(random_reached)
        else ("does not beat")
    )
    print(
        f"  The default recipe {verdict} the median of random search by "
        f"{abs(statistics.median(reached) - statistics.median(random_reached)):.3f}."
    )

    best_values = [max(weightedValue(point) for point in pointsOf(study)) for study in scalar]
    random_values = [
        max(weightedValue(point) for point in pointsOf(study)) for study in random
    ]
    (answer,) = scalar[0].analyze()
    best = dict(answer.toDict())
    print(
        f"With weights cost {WEIGHTS['cost']:g} and score {WEIGHTS['score']:g} (one scalar "
        f"preference), {len(scalar)} studies, {seeds}:"
    )
    print(f"  Policy: {recipeOf(scalar[0])}")
    print(
        "  Best weighted value: "
        + ", ".join(f"{value:.3f}" for value in sorted(best_values))
        + f" (median {statistics.median(best_values):.3f}; the best of the front has 0.125)"
    )
    print(
        f"  Best point of the study of seed {scalar[0].seed}: "
        f"cost {best['values']['cost']:.3f}, score {best['values']['score']:.3f} "
        f"(trial {best['trial_id']})"
    )
    print(
        f"  Baseline: {len(random)} runs of random search, median best weighted value "
        f"{statistics.median(random_values):.3f} (best {max(random_values):.3f}, worst "
        f"{min(random_values):.3f})"
    )
    verdict = (
        "beats" if min(best_values) > statistics.median(random_values) else "does not beat"
    )
    print(f"  Each default-recipe study {verdict} the median of random search.")


if __name__ == "__main__":
    main()
