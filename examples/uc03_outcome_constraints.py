"""UC-3: optimization with an outcome constraint.

This is the third reference use case of the specification (section 7): a goal that limits what
an outcome may measure, and the constraint reaching the acquisition (FR15).

The story. A process has two settings, `x1` and `x2`, each scaled to [0, 1]. An experiment at
a pair of settings measures two numbers:

- the yield, `x1 + x2`: how much is produced. It grows with both settings, so the highest
  yield is at the corner (1, 1);
- the impurity, the squared distance to (0.3, 0.3): how much unwanted material comes with it.
  The process is cleanest at (0.3, 0.3), and the impurity must stay at or under 0.1.

So the question is the highest yield among the settings whose impurity is at most 0.1. That
is a disc around (0.3, 0.3), and the best yield on it, 1.047, is on its edge nearest the
corner. A search that ignored the limit would go to the corner and suggest settings that the
process must not use.

What makes it an outcome constraint is that the impurity is known only by measuring it. The
study cannot tell beforehand which settings respect the limit: it learns the allowed area from
the experiments, so it still tries some settings that break the limit, to find where the edge
is, but far fewer than a search that does not know about the limit.

What the example shows, in the order in which it prints it:

1. the constraint is part of the goal (`outcome_constraints`). The caller names no policy: the
   goal asks for what it needs, and the study takes the default recipe, whose acquisition
   (`qlog_nei_v1`) can enforce a constraint on an outcome;
2. the loop of section 5.2, one ask and one tell at a time, with the experiment done wherever
   and however the caller likes. After the design points the suggestions gather along the edge
   of the allowed area, which a map shows;
3. the same goal without the constraint, and random search, as the two things to compare with
   (random search is `policy: {type: random_policy_v1}`, selected by name like any other
   policy; it cannot enforce a constraint, so its goal holds none and its points are judged
   against the limit afterwards);
4. `analyze()` reports the best point that respects the limit, and not the point of highest
   yield;
5. an acquisition that cannot enforce the constraint is refused when the study is built, with
   an error that names the unmet need and the registered entries that meet it.

Only one study is shown. The acceptance test of the same use case,
`tests/use_cases/test_uc03_outcome_constraints.py`, repeats the comparison over three studies
and fifteen runs of random search, and says how its numbers were chosen.

Run with (it takes about a minute):
    uv run python examples/uc03_outcome_constraints.py
"""

from __future__ import annotations

import math
import statistics
import textwrap
from collections.abc import Sequence
from typing import Any

import torch

from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.configFiles import parseConfig
from planexs.domain.Trial import Trial
from planexs.study.Study import Study

#: The number of experiments of each study: the same budget as the acceptance test.
BUDGET = 15

#: The seed of the study that is shown, and the seeds of the random-search runs that it is
#: compared with: the same as the acceptance test, and none of the latter is a study seed.
STUDY_SEED = 0
BASELINE_SEEDS = tuple(range(10, 25))

#: The impurity must stay at or under `LIMIT`. It is lowest, 0, at the settings (`CLEAN`,
#: `CLEAN`), and the best yield that the limit allows is on the edge of the allowed disc.
LIMIT = 0.1
CLEAN = 0.3
BEST_ALLOWED = 2 * CLEAN + math.sqrt(2 * LIMIT)

#: What the caller writes: the problem (two settings, two measured outcomes) and the goal,
#: which maximizes the yield and limits the impurity. There is no policy: the goal proposes
#: one.
CONFIG_YAML = """
problem:
  search_space:
    parameters:
      - {type: range, name: x1, bounds: [0.0, 1.0]}
      - {type: range, name: x2, bounds: [0.0, 1.0]}
  outcomes:
    - {name: yield, type: continuous}
    - {name: impurity, type: continuous}
goal:
  type: optimize_v1
  outcomes: {yield: maximize}
  outcome_constraints:
    - {outcome: impurity, comparator: "<=", bound: 0.1}
"""

#: A policy whose acquisition, the analytic log expected improvement, cannot enforce a
#: constraint on an outcome. The rest is what the default recipe takes.
LOG_EI_POLICY: dict[str, Any] = {
    "type": "composed_v1",
    "design": {"type": "sobol_v1", "n_points": 5},
    "surrogate": {"type": "single_task_gp_v1"},
    "acquisition": {"type": "log_ei_v1"},
    "acquisition_optimizer": {"type": "botorch_mixed_v1"},
}

#: The width of the paragraphs of the report, in characters.
REPORT_WIDTH = 86

#: The size of the map, in characters. A character is about twice as high as it is wide, so
#: there are about half as many rows as columns.
MAP_COLUMNS = 50
MAP_ROWS = 25


def runExperiment(x1: float, x2: float) -> dict[str, float]:
    """The experiment: what the process measures at a pair of settings.

    In a real use this is where the caller runs something slow, or sends the settings to
    someone who does; the study only needs the numbers back.

    Args:
        x1: The first setting, in [0, 1].
        x2: The second setting, in [0, 1].

    Returns:
        The yield, to be maximized, and the impurity, which must stay at or under `LIMIT`.
    """
    return {
        "yield": x1 + x2,
        "impurity": (x1 - CLEAN) ** 2 + (x2 - CLEAN) ** 2,
    }


def respectsLimit(x1: float, x2: float) -> bool:
    """Whether the impurity at a pair of settings is at or under the limit.

    Args:
        x1: The first setting, in [0, 1].
        x2: The second setting, in [0, 1].

    Returns:
        `True` if the settings are in the allowed area.
    """
    return runExperiment(x1, x2)["impurity"] <= LIMIT


def buildConfig(
    seed: int, *, constrained: bool = True, policy: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Parses the configuration of the process and sets what differs between the variants.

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
        budget: The number of experiments.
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


def outcomeOf(trial: Trial, name: str) -> float:
    """An outcome that was measured for a completed trial.

    Args:
        trial: A completed trial.
        name: The name of the outcome, `yield` or `impurity`.

    Returns:
        The measured value.
    """
    assert trial.observation is not None
    return float(trial.observation.values[name])


def isDesign(trial: Trial) -> bool:
    """Whether a trial is one of the design points, suggested before there is a model.

    Args:
        trial: A trial.

    Returns:
        `True` if the trial was suggested by the design phase.
    """
    return trial.metadata.get("phase") == "design"


def countOverLimit(study: Study, design_size: int) -> tuple[int, int]:
    """How many suggestions after the design points broke the limit.

    Args:
        study: A study with more completed trials than `design_size`.
        design_size: The number of trials to leave out at the start.

    Returns:
        The number of those suggestions whose impurity is above `LIMIT`, and their number.
    """
    after = measured(study)[design_size:]
    return sum(outcomeOf(trial, "impurity") > LIMIT for trial in after), len(after)


def tableOf(trials: Sequence[Trial], best_id: Any) -> list[str]:
    """The lines of a table of the experiments, in the order in which they were done.

    Args:
        trials: The completed trials.
        best_id: The identifier of the trial that `analyze()` reports, or `None`.

    Returns:
        The lines of the table, with its header.
    """
    lines = ["trial  phase   x1     x2     yield  impurity  limit"]
    for trial in trials:
        impurity = outcomeOf(trial, "impurity")
        status = "broken" if impurity > LIMIT else "respected"
        if trial.id == best_id:
            status += "   <- reported by analyze()"
        lines.append(
            f"{trial.id!s:>5}  {'design' if isDesign(trial) else 'model':<6}  "
            f"{trial.parameters['x1']:.2f}   {trial.parameters['x2']:.2f}   "
            f"{outcomeOf(trial, 'yield'):.2f}   {impurity:.3f}     {status}"
        )
    return lines


def mapOf(trials: Sequence[Trial], best_id: Any) -> list[str]:
    """A text map of the settings: the area that respects the limit, and the experiments.

    The area that respects the limit is drawn with dots. A design point is an `o`, a point that
    was suggested with a model is an `x`, the best point that respects the limit is a `*`, and
    the corner of the highest yield is a `+`. Where several points fall in one character, the
    last one that was done is shown, except that the best point is always shown.

    Args:
        trials: The completed trials.
        best_id: The identifier of the trial that `analyze()` reports, or `None`.

    Returns:
        The lines of the map, from the top (`x2` = 1) to the bottom (`x2` = 0), with its axes.
    """
    # Only to draw the map, the experiment is called here at every character. A study cannot do
    # that: each call would be an experiment of the process.
    grid = [
        [
            "." if respectsLimit(c / (MAP_COLUMNS - 1), r / (MAP_ROWS - 1)) else " "
            for c in range(MAP_COLUMNS)
        ]
        for r in range(MAP_ROWS)
    ]
    grid[MAP_ROWS - 1][MAP_COLUMNS - 1] = "+"
    for trial in sorted(trials, key=lambda trial: trial.id == best_id):
        column = round(trial.parameters["x1"] * (MAP_COLUMNS - 1))
        row = round(trial.parameters["x2"] * (MAP_ROWS - 1))
        grid[row][column] = "*" if trial.id == best_id else "o" if isDesign(trial) else "x"
    lines = ["x2"]
    for row in range(MAP_ROWS - 1, -1, -1):
        label = {MAP_ROWS - 1: "1.0", (MAP_ROWS - 1) // 2: "0.5", 0: "0.0"}.get(row, "")
        lines.append(f"{label:>3} |{''.join(grid[row])}")
    lines.append("    +" + "-" * MAP_COLUMNS)
    axis = [" "] * MAP_COLUMNS
    for text, at in (("0.0", 0), ("0.5", (MAP_COLUMNS - 3) // 2), ("1.0", MAP_COLUMNS - 3)):
        axis[at : at + 3] = text
    lines.append("     " + "".join(axis) + "  x1")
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
    """Runs the study, the two comparisons and the refused variant, and prints a report.

    Args:
        budget: The number of experiments of each study.
        study_seed: The seed of the study that is shown, and of the same goal without the
            constraint.
        baseline_seeds: The seeds of the random-search runs, one run for each.
    """
    print(f"UC-3: the highest yield, with the impurity at or under {LIMIT}")
    print()
    print("The process")
    say()
    say(
        "It has two settings, x1 and x2, each scaled to [0, 1]. An experiment measures two "
        "numbers. The yield, x1 + x2, is to be maximized. The impurity grows with the "
        f"distance to the settings ({CLEAN}, {CLEAN}) and must stay at or under {LIMIT}. In a "
        "real use an experiment is something slow, done by someone or somewhere else; here it "
        "is a function, runExperiment."
    )
    print()
    print("1. What the caller writes")
    say()
    say(
        "It holds a problem and a goal, and no policy: the study finds one that can enforce "
        "the "
        "constraint of the goal."
    )
    say()
    for line in CONFIG_YAML.strip().splitlines():
        print(f"        {line}")

    study = runStudy(study_seed, budget)
    parts = {c["kind"]: c["type"] for c in study.describe()["components"]}
    trials = measured(study)
    design_size = sum(isDesign(trial) for trial in trials)
    say()
    say(
        f"The study took the default recipe: {design_size} design points, made with "
        f"{parts['design']}, then a model, with the acquisition {parts['acquisition']}."
    )

    (answer,) = study.analyze()
    best = dict(answer.toDict())
    best_id = best["trial_id"]
    print()
    print(f"2. The {budget} experiments, in the order in which they were done")
    say()
    for line in tableOf(trials, best_id):
        print(f"   {line}")
    say()
    say(
        f"The first {design_size} experiments are a design, spread over the settings before "
        "the study has measured anything. The following ones are suggested by a model, from "
        "what the experiments have measured so far. The last column says whether the impurity "
        "respects the limit."
    )
    say()
    say(
        "The same experiments on a map of the settings. The dots are the settings that "
        "respect "
        "the limit; o is a design point, x a suggestion of the model, * the point that "
        "analyze() reports and + the corner where the yield is highest."
    )
    say()
    for line in mapOf(trials, best_id):
        print(f"   {line}")
    say()
    say(
        "The suggestions of the model tend to gather along the edge of the allowed area, on "
        "the "
        "side of the corner, where the yield is highest while the limit still holds."
    )

    free = runStudy(study_seed, budget, constrained=False)
    random = [
        runStudy(seed, budget, constrained=False, policy={"type": "random_policy_v1"})
        for seed in baseline_seeds
    ]
    random_counts = [countOverLimit(run, design_size)[0] for run in random]
    broken, total = countOverLimit(study, design_size)
    free_broken = countOverLimit(free, design_size)[0]
    print()
    print("3. What the constraint changed")
    say()
    say(f"Suggestions that break the limit, among the {total} that follow the design points:")
    say()
    print(f"   {broken:>3}  with the constraint (the study above)")
    print(f"   {free_broken:>3}  with the same goal and no constraint")
    print(
        f"   {statistics.median(random_counts):>3.0f}  with random search (median of "
        f"{len(random)} runs, from {min(random_counts)} to {max(random_counts)})"
    )
    say()
    say(
        "Without the constraint the search goes to the corner, where the yield is highest and "
        "the limit is always broken. The impurity is known only once it is measured, so the "
        "study cannot avoid every break: it has to try the edge of the allowed area."
    )

    print()
    print("4. The result")
    say()
    if best_id is None:
        say("No experiment respects the limit, so analyze() reports no best point.")
    else:
        say(
            f"analyze() reports trial {best_id}: x1 = {best['parameters']['x1']:.2f}, "
            f"x2 = {best['parameters']['x2']:.2f}, yield {best['values']['yield']:.3f}, "
            f"impurity {best['values']['impurity']:.4f}. Of the {best['n_completed']} "
            f"experiments, {best['n_feasible']} respect the limit, and the best yield that "
            "the "
            f"limit allows is {BEST_ALLOWED:.3f}."
        )
    highest = max(trials, key=lambda trial: outcomeOf(trial, "yield"))
    if highest.id != best_id:
        say()
        say(
            f"Trial {highest.id} has a higher yield, {outcomeOf(highest, 'yield'):.2f}, but "
            "its "
            f"impurity, {outcomeOf(highest, 'impurity'):.2f}, breaks the limit, so it is not "
            "reported."
        )

    print()
    print("5. An acquisition that cannot enforce the constraint")
    say()
    say(
        "Asked for with this goal, it is refused when the study is built, instead of "
        "searching "
        "without the limit:"
    )
    say()
    try:
        Study.fromConfig(buildConfig(study_seed, policy=LOG_EI_POLICY))
    except CompatibilityError as error:
        for line in error.message.splitlines():
            print(f"        {line}")


if __name__ == "__main__":
    main()
