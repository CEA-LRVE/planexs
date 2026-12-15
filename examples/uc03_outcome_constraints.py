"""UC-3: optimization with an outcome constraint.

This is the third reference use case of the specification (section 7): a goal that limits what
an outcome may measure, and the constraint reaching the acquisition (FR15). A caller describes
the problem and the goal in a configuration and takes the default policy, then runs the loop of
section 5.2: ask for a point, evaluate it wherever and however the caller likes, tell the study
what was measured.

The problem has two parameters and two outcomes. The yield, `x1 + x2`, is to be maximized, and
it grows toward the corner (1, 1). The violation, the squared distance of the parameters to
(0.3, 0.3), must stay at or under 0.1, so the points that are allowed are a disc around that
point, about three in ten of the points of the box. The best yield that the constraint allows
is 1.047, at the edge of the disc, and the best yield without the constraint is 2 at a point
that breaks it.

What the example shows:

- the constraint is part of the goal (`outcome_constraints`), and the goal, not the caller,
  decides what the policy has to enforce: the study takes the recipe whose acquisition supports
  outcome constraints, with no policy in the configuration;
- the same problem with a goal that holds no constraint goes straight to the corner, and almost
  every point that it suggests breaks the limit, so it is the constraint that moves the search;
- random search is the same configuration with `policy: {type: random_policy_v1}`, selected by
  name like any other policy. It cannot enforce a constraint, so its goal holds none and the
  points are judged against the bound afterwards;
- `analyze()` reports the best feasible point, and not the best point;
- an acquisition that cannot enforce the constraint is refused when the study is built, with an
  error that names the unmet need and the registered entries that meet it.

The test states the budget and the seeds, and says how they were chosen, in
`tests/use_cases/test_uc03_outcome_constraints.py`.

Run with (it takes about a minute):
    uv run python examples/uc03_outcome_constraints.py
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from typing import Any

import torch

from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.configFiles import parseConfig
from planexs.study.Study import Study

#: The number of evaluations of each study: the same budget as the acceptance test.
BUDGET = 15

#: The seeds of the studies of the default recipe: the same as the acceptance test.
STUDY_SEEDS = (0, 1, 2)

#: The seeds of the random-search runs that they are compared with: the same as the acceptance
#: test, and none is the seed of a study.
BASELINE_SEEDS = tuple(range(10, 25))

#: The points that the default recipe designs before it fits a model, for two parameters.
DESIGN_SIZE = 5

#: The constraint is `violation <= BOUND`, and the best yield that it allows is `OPTIMUM`.
BOUND = 0.1
CENTER = 0.3
OPTIMUM = 1.0472

#: What the caller writes: the problem (two real parameters, two continuous outcomes) and the
#: goal, which maximizes the yield and limits the violation. There is no policy: the goal
#: proposes one.
CONFIG_YAML = """
problem:
  search_space:
    parameters:
      - {type: range, name: x1, bounds: [0.0, 1.0]}
      - {type: range, name: x2, bounds: [0.0, 1.0]}
  outcomes:
    - {name: yield, type: continuous}
    - {name: violation, type: continuous}
goal:
  type: optimize_v1
  outcomes: {yield: maximize}
  outcome_constraints:
    - {outcome: violation, comparator: "<=", bound: 0.1}
"""

#: A policy whose acquisition, the analytic log expected improvement, cannot enforce a
#: constraint on an outcome. The rest is what the default recipe takes.
LOG_EI_POLICY: dict[str, Any] = {
    "type": "composed_v1",
    "design": {"type": "sobol_v1", "n_points": DESIGN_SIZE},
    "surrogate": {"type": "single_task_gp_v1"},
    "acquisition": {"type": "log_ei_v1"},
    "acquisition_optimizer": {"type": "botorch_mixed_v1"},
}


def evaluate(x1: float, x2: float) -> dict[str, float]:
    """The two outcomes of a parameterization.

    Args:
        x1: The first parameter, in [0, 1].
        x2: The second parameter, in [0, 1].

    Returns:
        The yield, to be maximized, and the violation, which must stay at or under `BOUND`.
    """
    return {
        "yield": x1 + x2,
        "violation": (x1 - CENTER) ** 2 + (x2 - CENTER) ** 2,
    }


def buildConfig(
    seed: int, *, constrained: bool = True, policy: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Parses the configuration of the scenario and sets what differs between its variants.

    Args:
        seed: The seed of the study.
        constrained: Whether the goal holds the outcome constraint.
        policy: The configuration of a policy by name, or `None` for the default recipe of the
            goal.

    Returns:
        The configuration, ready for `Study.fromConfig`.
    """
    config = parseConfig(CONFIG_YAML, "yaml")
    config["seed"] = seed
    if not constrained:
        config["goal"]["outcome_constraints"] = []
    if policy is not None:
        config["policy"] = policy
    return config


def runStudy(
    seed: int, budget: int, *, constrained: bool = True, policy: dict[str, Any] | None = None
) -> Study:
    """Builds a study from the configuration and runs the loop of ask and tell on it.

    Args:
        seed: The seed of the study.
        budget: The number of evaluations.
        constrained: Whether the goal holds the outcome constraint.
        policy: The configuration of a policy by name, or `None` for the default recipe of the
            goal.

    Returns:
        The study, with `budget` completed trials.
    """
    # A study that holds an outcome constraint draws from the global random state of torch
    # inside BoTorch, which the seed of the study does not reach, so the global state is set
    # from the seed as well to get the same study from the same seed. See finding (a) of P9-03
    # in docs/ROADMAP.md; this line goes once that is fixed.
    torch.manual_seed(seed)
    study = Study.fromConfig(buildConfig(seed, constrained=constrained, policy=policy))
    for _ in range(budget):
        (trial,) = study.ask(1)
        study.tell(trial.id, evaluate(trial.parameters["x1"], trial.parameters["x2"]))
    return study


def violationRate(study: Study) -> float:
    """The share of the points after the design phase that broke the constraint.

    Args:
        study: A study with more completed trials than the design phase has points.

    Returns:
        A number between 0 and 1.
    """
    after = [
        trial.observation.values["violation"]
        for trial in study.trials()
        if trial.observation is not None
    ][DESIGN_SIZE:]
    return sum(value > BOUND for value in after) / len(after)


def main(
    budget: int = BUDGET,
    study_seeds: Sequence[int] = STUDY_SEEDS,
    baseline_seeds: Sequence[int] = BASELINE_SEEDS,
) -> None:
    """Runs the studies, the baseline and the refused variant, and prints a short report.

    Args:
        budget: The number of evaluations of each study.
        study_seeds: The seeds of the studies of the default recipe, one study for each.
        baseline_seeds: The seeds of the random-search runs, one run for each.
    """
    held = [runStudy(seed, budget) for seed in study_seeds]
    free = runStudy(study_seeds[0], budget, constrained=False)
    random = [
        runStudy(seed, budget, constrained=False, policy={"type": "random_policy_v1"})
        for seed in baseline_seeds
    ]

    description = held[0].describe()
    parts = {c["kind"]: c["type"] for c in description["components"]}
    print(
        f"UC-3: maximize the yield with an outcome constraint (violation <= {BOUND}), "
        f"{budget} evaluations"
    )
    print(
        f"Policy: default recipe, design {parts['design']}, acquisition {parts['acquisition']}"
    )

    rates = [violationRate(study) for study in held]
    random_rates = [violationRate(study) for study in random]
    print(
        f"Broke the constraint, after the design of {DESIGN_SIZE} points: "
        + ", ".join(f"{rate:.2f}" for rate in rates)
        + f" of the suggestions of {len(held)} studies (seeds {study_seeds[0]} to "
        f"{study_seeds[-1]})"
    )
    print(
        f"  Same goal without the constraint (seed {study_seeds[0]}): "
        f"{violationRate(free):.2f}"
    )
    print(
        f"  Baseline: {len(random)} runs of random search with the same budget, median "
        f"{statistics.median(random_rates):.2f} (lowest {min(random_rates):.2f}, "
        f"highest {max(random_rates):.2f})"
    )
    verdict = "beats" if max(rates) < statistics.median(random_rates) else "does not beat"
    print(f"  Each default-recipe study {verdict} the median of random search.")

    (answer,) = held[0].analyze()
    best = dict(answer.toDict())
    print(
        f"Best feasible point of the study of seed {study_seeds[0]}: yield "
        f"{best['values']['yield']:.3f} (the best that the constraint allows is {OPTIMUM}), "
        f"violation {best['values']['violation']:.4f}, trial {best['trial_id']}, "
        f"{best['n_feasible']} feasible points of {best['n_completed']}"
    )

    print("A variant whose acquisition cannot enforce the constraint (log_ei_v1) is refused:")
    try:
        Study.fromConfig(buildConfig(study_seeds[0], policy=LOG_EI_POLICY))
    except CompatibilityError as error:
        for line in error.message.splitlines():
            print(f"  {line}")


if __name__ == "__main__":
    main()
