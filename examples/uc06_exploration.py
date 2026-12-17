"""UC-6: pure exploration, learning a function everywhere with no direction.

This is the sixth reference use case of the specification (section 7): a goal that looks for
nothing. The caller does not want the best setting, but a model of the whole response, as
accurate as possible for a small number of measurements (FR21). This is what is called active
learning.

The story. A lab studies a response that depends on two settings, `x1` and `x2`, each scaled to
[0, 1]. It wants a model of the response over the whole square, to read values off later, and
it can afford 20 measurements. The response is `sin(6 x1) + 0.5 cos(4 x2)`: it changes faster
along `x1` than along `x2`, which the model has to find out. In a real use the response is
something slow to measure; here it is a function, `runExperiment`.

What the example shows, in the order in which it prints it:

1. the goal is `explore_v1`: it names the outcome to learn and no direction. The policy is the
   recipe of that goal, an exact GP with the negative integrated variance as acquisition, which
   picks the point that most reduces the uncertainty of the model over the whole square. The
   recipe averages that uncertainty over 512 points, which is too much for an ordinary machine
   on this problem (finding (a) of P9-06 in docs/ROADMAP.md), so the example writes the same
   policy out with 64;
2. the loop of section 5.2, one ask and one tell at a time, and where the study measured, on
   maps next to a random design of the same size;
3. how well each model learned the response, as its error on 400 points that were never
   measured, for the exploration, for random designs, and for a study that maximizes the same
   function (it finds the maximum, and learns the response near it and little else);
4. what `analyze()` reports by default for an exploration: how well the model predicts each
   measurement from the others (leave-one-out);
5. an acquisition of an exploration is refused with a goal that has a direction, with an error
   that names the unmet need.

Only one study of each kind is shown. The acceptance test of the same use case,
`tests/use_cases/test_uc06_exploration.py`, repeats the comparison over three studies of each
and fifteen random designs, and says how its numbers were chosen.

Run with (it takes about a minute):
    uv run python examples/uc06_exploration.py
"""

from __future__ import annotations

import math
import statistics
import textwrap
from collections.abc import Sequence
from typing import Any

from planexs.analyses.LooCrossValidationResult import LooCrossValidationResult
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.configFiles import parseConfig
from planexs.domain.Trial import Trial
from planexs.study.Study import Study

#: The number of measurements of each study: the same budget as the acceptance test.
BUDGET = 20

#: The seed of the study that is shown, and the seeds of the random designs that it is compared
#: with: the same as the acceptance test, and none of the latter is a study seed.
STUDY_SEED = 0
BASELINE_SEEDS = tuple(range(10, 25))

#: The surrogate that every error is measured with: the one that the exploration uses, named
#: for the studies that have none, so that the same model is fitted to each design.
SURROGATE = {"type": "single_task_gp_v1"}

#: The number of cells of the held-out grid along each setting: 20 x 20 = 400 points.
GRID_SIZE = 20

#: What the caller writes: the problem (two settings, one measured outcome), the goal, which
#: names no direction, and the policy of the recipe of the goal written out, with the number
#: of points of the acquisition lowered from 512 to 64.
CONFIG_YAML = """
problem:
  search_space:
    parameters:
      - {type: range, name: x1, bounds: [0.0, 1.0]}
      - {type: range, name: x2, bounds: [0.0, 1.0]}
  outcomes:
    - {name: y, type: continuous}
goal:
  type: explore_v1
policy:
  type: composed_v1
  design: {type: sobol_v1, n_points: 5}
  surrogate: {type: single_task_gp_v1}
  acquisition: {type: neg_integrated_variance_v1, n_points: 64}
  acquisition_optimizer: {type: botorch_mixed_v1}
"""

#: The width of the paragraphs of the report, in characters.
REPORT_WIDTH = 86

#: The size of each map, in characters. A character is about twice as high as it is wide, so
#: there are about half as many rows as columns.
MAP_COLUMNS = 30
MAP_ROWS = 15


def runExperiment(x1: float, x2: float) -> dict[str, float]:
    """The measurement: what the lab reads at a pair of settings.

    In a real use this is where the caller runs something slow, or sends the settings to
    someone who does; the study only needs the number back.

    Args:
        x1: The first setting, in [0, 1].
        x2: The second setting, in [0, 1].

    Returns:
        The response, `y`.
    """
    return {"y": math.sin(6.0 * x1) + 0.5 * math.cos(4.0 * x2)}


def exploreConfig(seed: int) -> dict[str, Any]:
    """The configuration that the caller wrote, with a seed.

    Args:
        seed: The seed of the study.

    Returns:
        The configuration, ready for `Study.fromConfig`.
    """
    config = parseConfig(CONFIG_YAML, "yaml")
    config["seed"] = seed
    return config


def maximizeConfig(seed: int) -> dict[str, Any]:
    """The same problem with a goal that maximizes the response and names no policy, so the
    study takes the default recipe of that goal.

    Args:
        seed: The seed of the study.

    Returns:
        The configuration, ready for `Study.fromConfig`.
    """
    config = exploreConfig(seed)
    config["goal"] = {"type": "optimize_v1", "outcomes": {"y": "maximize"}}
    del config["policy"]
    return config


def randomConfig(seed: int) -> dict[str, Any]:
    """The same problem and goal with random search as the policy, selected by name.

    Args:
        seed: The seed of the study.

    Returns:
        The configuration, ready for `Study.fromConfig`.
    """
    config = exploreConfig(seed)
    config["policy"] = {"type": "random_policy_v1"}
    return config


def runStudy(config: dict[str, Any], budget: int) -> Study:
    """Builds a study from a configuration and runs the loop of ask and tell on it.

    Args:
        config: The configuration of the study.
        budget: The number of measurements.

    Returns:
        The study, with `budget` completed trials.
    """
    study = Study.fromConfig(config)
    for _ in range(budget):
        (trial,) = study.ask(1)
        study.tell(trial.id, runExperiment(trial.parameters["x1"], trial.parameters["x2"]))
    return study


def measured(study: Study) -> list[Trial]:
    """The trials of a study that have been told, in the order in which they were suggested.

    Args:
        study: A study.

    Returns:
        The completed trials.
    """
    return [trial for trial in study.trials() if trial.observation is not None]


def responseOf(trial: Trial) -> float:
    """The response that was measured for a completed trial.

    Args:
        trial: A completed trial.

    Returns:
        The measured response.
    """
    assert trial.observation is not None
    return float(trial.observation.values["y"])


def isDesign(trial: Trial) -> bool:
    """Whether a trial is one of the design points, suggested before there is a model.

    Args:
        trial: A trial.

    Returns:
        `True` if the trial was suggested by the design phase.
    """
    return trial.metadata.get("phase") == "design"


def heldOutError(study: Study) -> float:
    """How well the model of a study has learned the response: the root mean squared error of
    its mean, on the cell centres of a regular grid that no study measures.

    Args:
        study: A study with completed trials.

    Returns:
        The error, in the unit of the response.
    """
    centres = [(i + 0.5) / GRID_SIZE for i in range(GRID_SIZE)]
    grid = [{"x1": x1, "x2": x2} for x1 in centres for x2 in centres]
    mean = study.surrogate(SURROGATE).predict(grid).mean["y"]
    return math.sqrt(
        statistics.fmean(
            (m - runExperiment(p["x1"], p["x2"])["y"]) ** 2
            for m, p in zip(mean, grid, strict=True)
        )
    )


def tableOf(trials: Sequence[Trial]) -> list[str]:
    """The lines of a table of the measurements, in the order in which they were done.

    Args:
        trials: The completed trials.

    Returns:
        The lines of the table, with its header.
    """
    lines = ["trial  phase   x1     x2     response"]
    for trial in trials:
        lines.append(
            f"{trial.id!s:>5}  {'design' if isDesign(trial) else 'model':<6}  "
            f"{trial.parameters['x1']:.2f}   {trial.parameters['x2']:.2f}   "
            f"{responseOf(trial):>6.2f}"
        )
    return lines


def mapOf(trials: Sequence[Trial], title: str) -> list[str]:
    """A text map of the settings, with the places where the measurements were done.

    A design point is an `o` and a point that a model suggested is an `x`. Where several
    points fall in one character, the last one that was done is shown.

    Args:
        trials: The completed trials.
        title: What the map shows, written above it.

    Returns:
        The lines of the map, from the top (`x2` = 1) to the bottom (`x2` = 0), with its frame,
        its title and its axes. Each line is `MAP_COLUMNS + 6` characters wide.
    """
    grid = [[" "] * MAP_COLUMNS for _ in range(MAP_ROWS)]
    for trial in trials:
        column = round(trial.parameters["x1"] * (MAP_COLUMNS - 1))
        row = round(trial.parameters["x2"] * (MAP_ROWS - 1))
        grid[row][column] = "o" if isDesign(trial) else "x"
    lines = [f"{title:^{MAP_COLUMNS + 6}}", "x2 +" + "-" * MAP_COLUMNS + "+"]
    for row in range(MAP_ROWS - 1, -1, -1):
        lines.append(f"   |{''.join(grid[row])}|")
    lines.append("   +" + "-" * MAP_COLUMNS + "+")
    lines.append(f"{'x1':^{MAP_COLUMNS + 6}}")
    return lines


def say(text: str = "") -> None:
    """Prints a paragraph of the report, wrapped and indented.

    Args:
        text: The paragraph, or nothing for an empty line.
    """
    indent = "   "
    if text:
        print(
            textwrap.fill(text, REPORT_WIDTH, initial_indent=indent, subsequent_indent=indent)
        )
    else:
        print()


def main(
    budget: int = BUDGET,
    study_seed: int = STUDY_SEED,
    baseline_seeds: Sequence[int] = BASELINE_SEEDS,
) -> None:
    """Runs the exploration, the two comparisons and the refused variant, and prints a report.

    Args:
        budget: The number of measurements of each study.
        study_seed: The seed of the study that is shown, and of the one that maximizes.
        baseline_seeds: The seeds of the random designs, one run for each.
    """
    print(
        f"UC-6: learning a response everywhere, with {budget} measurements and no best point"
    )
    print()
    print("The process")
    say()
    say(
        "A lab has two settings, x1 and x2, each scaled to [0, 1], and a response y that it "
        "can measure at any pair of them. It wants a model of y over the whole square, not "
        "its maximum. In a real use a measurement is slow; here it is a function, "
        "runExperiment."
    )
    print()
    print("1. What the caller writes")
    say()
    say(
        "A problem, a goal that learns the outcome with no direction, and the policy of the "
        "recipe of that goal written out, with an average over 64 points instead of 512, "
        "which needs several gigabytes on this problem."
    )
    say()
    for line in CONFIG_YAML.strip().splitlines():
        print(f"        {line}")

    study = runStudy(exploreConfig(study_seed), budget)
    trials = measured(study)
    design_size = sum(isDesign(trial) for trial in trials)
    say()
    say(
        f"The first {design_size} measurements are a design, spread over the settings before "
        "the study has measured anything. The following ones are suggested by the model: each "
        "is the point where one more measurement reduces most the uncertainty of the model "
        "over the whole square."
    )

    random = [runStudy(randomConfig(seed), budget) for seed in baseline_seeds]
    print()
    print(f"2. The {budget} measurements, in the order in which they were done")
    say()
    for line in tableOf(trials):
        print(f"   {line}")
    say()
    say(
        "The same measurements on a map of the settings, next to a random design of the same "
        "size (o is a design point, x a suggestion of the model):"
    )
    say()
    left = mapOf(trials, f"exploration (seed {study_seed})")
    right = mapOf(measured(random[0]), f"random design (seed {baseline_seeds[0]})")
    for left_line, right_line in zip(left, right, strict=True):
        print(f"   {left_line}   {right_line}")
    say()
    say(
        "The exploration tends to spread its measurements over the square, including its "
        "edges, where the model is least sure; a random design leaves gaps and clumps."
    )

    maximize = runStudy(maximizeConfig(study_seed), budget)
    errors = [heldOutError(run) for run in random]
    explore_error = heldOutError(study)
    maximize_error = heldOutError(maximize)
    best = max(responseOf(trial) for trial in measured(maximize))
    print()
    print("3. How well the model learned")
    say()
    say(
        "The error is the root mean squared error of the model's mean on 400 points that "
        "were never measured, a regular grid over the square. The response ranges over 3.0. "
        "The same kind of model, an exact GP, is fitted to each design."
    )
    say()
    print(f"   {explore_error:.4f}  the exploration (the study above)")
    print(
        f"   {statistics.median(errors):.4f}  random designs (median of {len(errors)} runs, "
        f"from {min(errors):.4f} to {max(errors):.4f})"
    )
    print(f"   {maximize_error:.4f}  a study that maximizes the same response")
    say()
    say(
        f"The study that maximizes does find the maximum, {best:.2f}, and measures near it, "
        "so it learns the response there and little elsewhere. The exploration has no "
        "direction to follow, so it learns it everywhere."
    )

    (answer,) = study.analyze()
    assert isinstance(answer, LooCrossValidationResult)
    points = answer.outcomes[0].points
    loo_error = math.sqrt(statistics.fmean((p.observed - p.mean) ** 2 for p in points))
    spread = statistics.pstdev(p.observed for p in points)
    print()
    print("4. What the study reports")
    say()
    say(
        f"analyze() with no argument runs the analysis that the goal proposes for an "
        f"exploration, {answer.analysis}: each of the {answer.n_observations} measurements is "
        f"predicted by a model fitted to the other {answer.n_observations - 1}. The typical "
        f"error is {loo_error:.3f}, against a spread of the measurements of {spread:.2f}, so "
        "the model predicts a measurement from the others far better than their mean would."
    )

    print()
    print("5. An exploration has no direction")
    say()
    say(
        "The acquisition of an exploration needs a goal of that kind. With a goal that "
        "maximizes, it is refused when the study is built:"
    )
    say()
    config = maximizeConfig(study_seed)
    config["policy"] = exploreConfig(study_seed)["policy"]
    try:
        Study.fromConfig(config)
    except CompatibilityError as error:
        for line in error.message.splitlines():
            print(f"        {line}")


if __name__ == "__main__":
    main()
