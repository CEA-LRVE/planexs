"""UC-5: the boundary between two phases, from binary labels.

A synthetic phase diagram in two parameters: a temperature `t` on [0, 1] and a pressure `p` on
[0.01, 100] explored on a **log scale**. A material is in phase 1 inside a circle and in phase
0 outside it, and an experiment gives only the label, 1 or 0, with no noise. The circle is
drawn in the space that the search works in, the unit square of the encoded parameters, where
the pressure is read as `(log10 p + 2) / 4`: its centre is (0.5, 0.5) and its radius is 0.3.
In the natural units it is not a circle, which is what a log scale is for.

What the example shows, with the use case of the specification (section 7, FR20, FR24):

- the study is built from a configuration alone, a YAML text with the problem (one binary
  outcome, one parameter on a log scale) and a level-set goal with **no level and no policy**.
  A binary outcome has a default level, the probability 0.5, and the goal proposes its
  recipes: for a binary outcome the exact GP is refused, so the classifier with the straddle
  acquisition is the one that runs;
- the loop of section 5.2 (ask, label, tell) for a fixed budget, and the boundary that the
  model predicts compared with a random design, `random_policy_v1` selected by name in the
  same configuration. A random design has no model, so its estimate is made with the same
  classifier, named for the analysis (`analyze(surrogate=...)`), on the same candidates;
- **how the level is read, in two spaces** (specification 3.11, FR24), in the last part of the
  report. This is the part to read.

How the level is read. A classifier does not model the probability of phase 1 directly. It
models a latent function `f`, unbounded and smooth, and a link turns it into a probability, the
response: here the probit link, `P(phase 1) = Phi(f)`, with `Phi` the standard normal
distribution function. So there are two spaces, and **every prediction says which one it is
in**:

- in the **latent** space, the default, a prediction is a mean and a standard deviation of
  `f`, numbers that can be negative or large;
- in the **response** space, asked for with `PredictionConfig(through_link=True)`, it is a
  probability between 0 and 1, with the uncertainty of `f` averaged in.

The caller states the level of the goal in the response space, a probability: "the boundary is
where the phase is as likely as not", 0.5. The model cannot compare a probability with a
latent function, so the estimate converts the level with the link, `latent_level = Phi^-1(0.5)
= 0`, and works in the latent space, where the uncertainty is a plain normal band: a candidate
is above if the whole band of `f` around it is above the latent level, below if it is wholly
under it, and uncertain otherwise. The result says so, with the level of the goal and the
latent level side by side (`space = "latent"`). Read back through the link, the points that it
reports as its boundary have a probability of 0.5, inside the circle it is high and outside it
is low: the same fact in the two spaces. A level of 0.9 would be the latent level 1.28, and the
boundary would move inside the circle.

While the history is still short the surrogate logs a warning for each fit on fewer than 10
observations (the classifier needs more than a regression does); it is the model saying that it
is not to be trusted yet, not an error.

The acceptance test of the same use case is `tests/use_cases/test_uc05_phase_boundary.py`,
which states the budget, the seeds and the bar, and says why the boundary is measured as it
is.

Run with:
    uv run python examples/uc05_phase_boundary.py
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from planexs.analyses.LevelSetEstimateResult import LevelSetEstimateResult
from planexs.core.configFiles import parseConfig
from planexs.study.Study import Study
from planexs.surrogates.PredictionConfig import PredictionConfig

#: The seed of the study of the default recipe.
STUDY_SEED = 0

#: The number of evaluations of the study and of each random design.
BUDGET = 40

#: The seeds of the random-design runs that it is compared with: the same as the acceptance
#: test, and none is the seed of the study.
BASELINE_SEEDS = tuple(range(1, 16))

#: The surrogate that the analyses of a random-design study read, since that study has none.
BASELINE_SURROGATE = {"type": "variational_gp_classifier_v1"}

#: What the caller writes: the problem and the goal. There is no level and no policy.
CONFIG = """
problem:
  search_space:
    parameters:
      - {type: range, name: t, bounds: [0.0, 1.0]}
      - {type: range, name: p, bounds: [0.01, 100.0], scaling: log}
  outcomes:
    - {name: phase, type: binary}
goal:
  type: level_set_v1
  outcome: phase
"""

CENTRE = (0.5, 0.5)
RADIUS = 0.3
PRESSURE = (0.01, 100.0)
GRID_SIZE = 41
BAND_WIDTH = 0.25


def encode(parameters: Mapping[str, Any]) -> tuple[float, float]:
    """The place of a parameterization in the unit square: the temperature as it is and the
    pressure on its log scale."""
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


def studyConfig(seed: int, policy: dict[str, Any] | None = None) -> dict[str, Any]:
    """The configuration of a study: what the caller wrote, a seed, and the estimate that the
    study reports, read on a regular grid of the unit square.

    Args:
        seed: The seed of the study.
        policy: The configuration of a policy by name, or `None` for the default recipe.
    """
    config: dict[str, Any] = parseConfig(CONFIG, "yaml")
    steps = GRID_SIZE - 1
    config["seed"] = seed
    config["analyses"] = [
        {
            "type": "level_set_estimate_v1",
            "grid": [
                decode(i / steps, j / steps)
                for i in range(GRID_SIZE)
                for j in range(GRID_SIZE)
            ],
            "band_width": BAND_WIDTH,
            "n_boundary_points": 16,
        }
    ]
    if policy is not None:
        config["policy"] = policy
    return config


def runStudy(seed: int, budget: int, policy: dict[str, Any] | None = None) -> Study:
    """Builds a study from its configuration and runs the loop of ask, label and tell."""
    study = Study.fromConfig(studyConfig(seed, policy))
    for _ in range(budget):
        (trial,) = study.ask(1)
        study.tell(trial.id, {"phase": phase(trial.parameters)})
    return study


def estimateOf(
    study: Study, *, surrogate: dict[str, Any] | None = None
) -> LevelSetEstimateResult:
    """The level-set estimate that the study reports, from its model or from `surrogate`."""
    (result,) = study.analyze() if surrogate is None else study.analyze(surrogate=surrogate)
    assert isinstance(result, LevelSetEstimateResult)
    return result


def predictedBoundary(result: LevelSetEstimateResult) -> list[tuple[float, float]]:
    """The boundary that the model predicts: where the mean of the latent function crosses the
    latent level between two neighbouring candidates of the grid, the crossing placed by linear
    interpolation."""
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


def readTheLevel(study: Study, result: LevelSetEstimateResult) -> None:
    """Prints how the level of the goal is read in the latent space and in the response space,
    at three kinds of points: on the boundary that the estimate reports, well inside the circle
    and well outside it."""
    surrogate = study.surrogate()
    print()
    print("How the level is read")
    print(f"  The goal's level is a probability, {result.level}. The estimate works on the")
    print(f"  latent function (space = {result.space!r}),")
    print(
        f"  so it converts the level with the link: latent level = Phi^-1({result.level}) "
        f"= {result.latent_level:.4f}."
    )
    kinds = {
        "on the reported boundary": [dict(point.parameters) for point in result.boundary[:3]],
        "inside the circle": [decode(0.5, 0.5), decode(0.45, 0.55), decode(0.55, 0.45)],
        "outside the circle": [decode(0.05, 0.05), decode(0.95, 0.95), decode(0.05, 0.95)],
    }
    print(f"  {'points':<26}{'latent mean':>13}  {'response (probability)':>24}")
    for label, points in kinds.items():
        latent = surrogate.predict(points)
        response = surrogate.predict(points, PredictionConfig(through_link=True))
        assert latent.space == "latent" and response.space == "response"
        latent_mean = statistics.fmean(latent.mean["phase"])
        probability = statistics.fmean(response.mean["phase"])
        print(f"  {label:<26}{latent_mean:>13.3f}  {probability:>24.3f}")
    print("  Each prediction says which space it is in: 'latent' by default and 'response'")
    print("  when it is asked through the link. At the boundary the latent mean is the latent")
    print(f"  level and the response is the level, {result.level}; inside it is high and")
    print("  outside it is low.")


def main(budget: int = BUDGET, baseline_seeds: Sequence[int] = BASELINE_SEEDS) -> None:
    """Runs the study and the random-design baseline, and prints a short report.

    Args:
        budget: The number of evaluations of the study and of each random design.
        baseline_seeds: The seeds of the random-design runs, one run for each.
    """
    print("UC-5: the boundary between two phases, from binary labels")
    study = runStudy(STUDY_SEED, budget)
    parts = {c["kind"]: c["type"] for c in study.describe()["components"]}
    result = estimateOf(study)
    reached = meanDistance(predictedBoundary(result))
    baseline = [
        meanDistance(
            predictedBoundary(
                estimateOf(
                    runStudy(seed, budget, {"type": "random_policy_v1"}),
                    surrogate=BASELINE_SURROGATE,
                )
            )
        )
        for seed in baseline_seeds
    ]
    median = statistics.median(baseline)
    print()
    print("Scenario: a circle of radius 0.3 in the unit square of (t, log10 p),")
    print("the pressure p on a log scale")
    print(
        f"Policy: default recipe, design {parts['design']}, surrogate {parts['surrogate']}, "
        f"acquisition {parts['acquisition']}"
    )
    print(f"Budget: {budget} evaluations, one label each (1 inside the circle, 0 outside)")
    print(f"Predicted boundary: mean distance to the true boundary {reached:.5f}")
    print(
        f"Random design: {len(baseline)} runs with the same {budget} evaluations, median mean "
        f"distance {median:.5f} (best {min(baseline):.5f}, worst {max(baseline):.5f})"
    )
    if reached < median:
        print(
            "The study is nearer to the boundary than the median of random design, "
            f"by a factor of {median / reached:.1f}."
        )
    else:
        print("The study is not nearer to the boundary than the median of random design.")
    readTheLevel(study, result)


if __name__ == "__main__":
    main()
