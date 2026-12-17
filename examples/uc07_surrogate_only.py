"""UC-7: a model of a table of measurements, with no study and no loop.

This is the seventh reference use case of the specification (section 7): the surrogate used
alone. The caller has measurements that already exist, in a table, and wants what a model of
them gives: predictions, samples, which settings matter, whether the model can be trusted.
There is nothing to suggest and nothing to measure, so there is no study and no loop of ask and
tell (FR22).

The story. A lab has a file of 200 measurements of a response `y` at three settings, `x1`, `x2`
and `x3`, each between -pi and pi, made over the years. Each measurement carries a noise of
about 0.5. The response is the Ishigami function, `sin(x1) + 7 sin(x2)^2 + 0.1 x3^4 sin(x1)`,
the test that sensitivity analysis is usually tried on, because how much each setting matters
is known in closed form: this lets the example compare what the model says with the truth. The
lab itself would not know the function; it would only have the file.

What the example shows, in the order in which it prints it:

1. the table, read from text in the format of a file, and the problem that describes its
   settings, written as configuration;
2. the surrogate, built from the rows in one call, by name (`single_task_gp_v1`);
3. predictions at settings that are not in the table: the function itself and a new
   measurement are two different things, and the model says which one a number is about;
4. samples: joint draws from the model, which answer a question that predictions do not (which
   of two settings is higher);
5. `parameter_importance_v1`: how much each setting matters, with the true values next to it;
6. `loo_cross_validation_v1`: whether the model can be trusted, by predicting each measurement
   from the others;
7. `prediction_grid_v1`: a map of the model over two of the settings, next to the true one;
8. what is refused: a row outside the search space.

No analysis has a shortcut on a surrogate yet, so the example runs them the way a study does,
by hand (see `runAnalysis`). Everything else is a name and a configuration. The acceptance
test of the same use case, `tests/use_cases/test_uc07_surrogate_only.py`, repeats the
comparisons over five tables, checks that no study is ever created, and says how its numbers
were chosen.

Run with (it takes a few seconds):
    uv run python examples/uc07_surrogate_only.py
"""

from __future__ import annotations

import csv
import io
import math
import random
import statistics
import textwrap
from collections.abc import Mapping, Sequence
from typing import Any

from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.AnalysisState import AnalysisState
from planexs.core.configFiles import parseConfig
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RngTree import RngTree
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.core.validateConfig import validateConfig
from planexs.domain.Observation import Observation
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.encoding.torch_runtime import torchGenerator
from planexs.goals.goalRegistry import goalRegistry
from planexs.surrogates.buildSurrogate import buildSurrogate
from planexs.surrogates.PredictionConfig import PredictionConfig
from planexs.surrogates.SamplingConfig import SamplingConfig
from planexs.surrogates.Surrogate import Surrogate
from planexs.surrogates.SurrogateContextError import SurrogateContextError

#: The number of rows of the table, and the seed that makes it. The table is of the kind that
#: the acceptance test uses (200 rows, the same noise), but it is not one of its five.
N_ROWS = 200
TABLE_SEED = 0

#: The standard deviation of the noise of each measurement. The lab does not know it: it is
#: what the model has to find out.
NOISE_STD = 0.5

#: The shape of the Ishigami function: `sin(x1) + A sin(x2)^2 + B x3^4 sin(x1)`.
A = 7.0
B = 0.1

#: The settings, in the order of the columns of the file, and the measured response.
PARAMETERS = ("x1", "x2", "x3")
OUTCOME = "y"

#: The surrogate, by name, with all its defaults.
SURROGATE = {"type": "single_task_gp_v1"}

#: How many points are held out to judge the predictions, and the seed that draws them.
N_HELD_OUT = 400
HELD_OUT_SEED = 99

#: The number of draws of the samples, and the seed of their generator.
N_SAMPLES = 2000
SAMPLE_SEED = 123

#: The seed of the analyses. An analysis that draws points (the importance does) draws the same
#: ones for the same seed.
ANALYSIS_SEED = 0

#: What the caller writes to describe the table: three settings, each a range, and one measured
#: outcome. The bounds are -pi and pi.
PROBLEM_YAML = """
problem:
  search_space:
    parameters:
      - {type: range, name: x1, bounds: [-3.141592653589793, 3.141592653589793]}
      - {type: range, name: x2, bounds: [-3.141592653589793, 3.141592653589793]}
      - {type: range, name: x3, bounds: [-3.141592653589793, 3.141592653589793]}
  outcomes:
    - {name: y, type: continuous}
"""

#: The configuration of the three analyses: the first two are their defaults, and the grid is a
#: slice along `x2` and a map over `x1` and `x2`, each with the other settings held at 0.
IMPORTANCE = {"type": "parameter_importance_v1"}
LOO = {"type": "loo_cross_validation_v1"}
SLICE = {
    "type": "prediction_grid_v1",
    "axes": [{"parameter": "x2", "n_points": 13}],
    "fixed": {"x1": 0.0, "x3": 0.0},
}
MAP = {
    "type": "prediction_grid_v1",
    "axes": [{"parameter": "x1", "n_points": 14}, {"parameter": "x2", "n_points": 14}],
    "fixed": {"x3": 0.0},
}

#: Three settings that are not in the table, one in each part of the search space, and the pair
#: that the samples compare.
NEW_SETTINGS = (
    {"x1": 1.5, "x2": 1.5, "x3": 0.0},
    {"x1": 0.5, "x2": -1.6, "x3": 0.0},
    {"x1": -2.0, "x2": 2.0, "x3": 2.5},
)

#: The width of the paragraphs of the report, in characters.
REPORT_WIDTH = 86

#: The characters of a map, from the lowest value to the highest.
SHADES = " .:-=+*#%@"


def ishigami(x1: float, x2: float, x3: float) -> float:
    """The response that the lab measures, with no noise.

    Args:
        x1: The first setting.
        x2: The second setting.
        x3: The third setting.

    Returns:
        The value of the function.
    """
    return math.sin(x1) + A * math.sin(x2) ** 2 + B * x3**4 * math.sin(x1)


def knownImportance() -> tuple[dict[str, float], dict[str, float]]:
    """How much each setting matters, from the closed forms of the Ishigami function.

    Returns:
        The first-order and the total-order indices, each a mapping from setting to index. The
        first-order index is the share of the variance of the response that the setting
        explains alone, and the total-order index the share that depends on it at all, alone
        or through its interactions with the others.
    """
    variance = A**2 / 8 + B * math.pi**4 / 5 + B**2 * math.pi**8 / 18 + 0.5
    v1 = (1 + B * math.pi**4 / 5) ** 2 / 2
    v2 = A**2 / 8
    v13 = B**2 * math.pi**8 * (1 / 18 - 1 / 50)
    first = {"x1": v1 / variance, "x2": v2 / variance, "x3": 0.0}
    total = {"x1": (v1 + v13) / variance, "x2": v2 / variance, "x3": v13 / variance}
    return first, total


def tableText(n_rows: int, seed: int) -> str:
    """The text of a file of measurements: a header and one line for each row.

    The settings are drawn uniformly, as a table of past measurements is not designed, and the
    response is the function plus a noise. In a real use this text would be the content of a
    file that somebody else made.

    Args:
        n_rows: The number of measurements.
        seed: The seed of the draws.

    Returns:
        The text, in the format of a comma-separated file.
    """
    settings = random.Random(seed)
    noise = random.Random(seed + 1000)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([*PARAMETERS, OUTCOME])
    for _ in range(n_rows):
        point = [settings.uniform(-math.pi, math.pi) for _ in PARAMETERS]
        response = ishigami(*point) + noise.gauss(0.0, NOISE_STD)
        writer.writerow([f"{value:.6f}" for value in (*point, response)])
    return out.getvalue()


def trialsFromRows(problem: Problem, rows: Sequence[Mapping[str, str]]) -> list[Trial]:
    """The rows of a table as completed trials, which is what the surrogate is built from.

    A setting with its measurement is a completed trial, and the first row is trial 0.

    Args:
        problem: The problem that the table is a table of.
        rows: The rows, each a mapping from column name to text.

    Returns:
        The trials, in the order of the rows.
    """
    return [
        Trial(
            id=position,
            parameters={name: float(row[name]) for name in PARAMETERS},
            state=TrialState.completed,
            observation=Observation.create(problem.outcomes, {OUTCOME: float(row[OUTCOME])}),
        )
        for position, row in enumerate(rows)
    ]


def runAnalysis(
    surrogate: Surrogate,
    trials: Sequence[Trial],
    config: Mapping[str, Any],
    seed: int = ANALYSIS_SEED,
) -> Any:
    """Runs a registered analysis on a surrogate, with no study.

    A study runs an analysis on a state that holds the problem, the goal, the trials and the
    seeds, and on a provider of its surrogate. With no study the example makes both. The goal
    is one that these analyses do not read, and the state asks for one: it is `explore_v1`, the
    goal that names no direction.

    Args:
        surrogate: The surrogate to analyse.
        trials: The trials that the surrogate was built from.
        config: The configuration of the analysis, with its `type`.
        seed: The seed of the analysis.

    Returns:
        The result of the analysis.
    """
    goal_choice = resolveComponent(goalRegistry(), {"type": "explore_v1"})
    goal = goal_choice.entry.builder(goal_choice.config)
    choice = resolveComponent(analysisRegistry(), dict(config))
    analysis = choice.entry.builder(
        choice.config, problem=surrogate.problem, goal=goal, runtime=RuntimeConfig()
    )

    class Provider:
        """Gives the surrogate to the analysis, as a study would."""

        def surrogate(self) -> Surrogate:
            return surrogate

    state = AnalysisState(
        problem=surrogate.problem,
        goal=goal,
        trials=trials,
        history_version=0,
        ask_index=0,
        random_sources=RngTree(seed),
    )
    return analysis.compute(state, Provider())


def heldOutPoints() -> list[dict[str, float]]:
    """Settings that are in no table, to judge the predictions on.

    Returns:
        `N_HELD_OUT` settings, drawn uniformly from their own seed.
    """
    draw = random.Random(HELD_OUT_SEED)
    return [
        {name: draw.uniform(-math.pi, math.pi) for name in PARAMETERS}
        for _ in range(N_HELD_OUT)
    ]


def mapOf(
    values: Sequence[float], shape: tuple[int, int], title: str, low: float, high: float
) -> list[str]:
    """A text map of values over the plane of `x1` (across) and `x2` (up).

    Each value is a character of `SHADES`, from the lowest (`low`) to the highest (`high`),
    written twice so that a cell is about as wide as it is high.

    Args:
        values: The values of the grid, `x1` first: `x2` varies fastest.
        shape: The number of points along `x1` and along `x2`.
        title: What the map shows, written above it.
        low: The value shown as the first shade.
        high: The value shown as the last shade.

    Returns:
        The lines of the map, from the top (`x2` high) to the bottom, with its frame, its title
        and its axis.
    """
    columns, rows = shape
    width = 2 * columns
    lines = [f"{title:^{width + 6}}", "x2 +" + "-" * width + "+"]
    for row in range(rows - 1, -1, -1):
        cells = ""
        for column in range(columns):
            fraction = (values[column * rows + row] - low) / (high - low)
            shade = SHADES[min(len(SHADES) - 1, max(0, int(fraction * len(SHADES))))]
            cells += shade * 2
        lines.append(f"   |{cells}|")
    lines.append("   +" + "-" * width + "+")
    lines.append(f"{'x1':^{width + 6}}")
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


def main(n_rows: int = N_ROWS, table_seed: int = TABLE_SEED) -> None:
    """Builds a surrogate from a table, uses it, and prints a report.

    Args:
        n_rows: The number of rows of the table.
        table_seed: The seed that makes the table.
    """
    print("UC-7: a model of a table of measurements, with no study and no loop")
    print()
    print("The process")
    say()
    say(
        "A lab has a file of past measurements of a response y at three settings, x1, x2 and "
        "x3, each between -pi and pi. There is nothing left to measure and nobody to suggest "
        "the next point. It wants what the model of the table gives. In this example the "
        "response is a known test function plus noise, so the answers can be checked."
    )

    text = tableText(n_rows, table_seed)
    rows = list(csv.DictReader(io.StringIO(text)))
    problem = validateConfig(
        Problem, parseConfig(PROBLEM_YAML, "yaml")["problem"], label="the problem"
    )
    trials = trialsFromRows(problem, rows)
    print()
    print("1. The table and the problem")
    say()
    say(
        f"The table is {n_rows} rows of text in the format of a file. These are its first "
        "lines:"
    )
    say()
    for line in text.splitlines()[:6]:
        print(f"        {line}")
    say("        ...")
    say()
    say(
        "The problem says what the columns mean: three settings, each a range, and one "
        "measured outcome."
    )
    say()
    for line in PROBLEM_YAML.strip().splitlines():
        print(f"        {line}")

    surrogate = buildSurrogate(problem, SURROGATE, trials, {"seed": table_seed})
    print()
    print("2. The surrogate")
    say()
    say(
        f"One call builds the model of the {surrogate.status.n_observations} rows: "
        f"buildSurrogate(problem, {SURROGATE}, trials, {{'seed': {table_seed}}}). The model "
        "is an exact Gaussian process, chosen by name. There is no study: no object that "
        "suggests points, no ask, no tell. Everything below reads this model and the table."
    )

    points = heldOutPoints()
    latent = surrogate.predict(NEW_SETTINGS)
    response = surrogate.predict(
        NEW_SETTINGS, PredictionConfig(include_observation_noise=True)
    )
    held = surrogate.predict(points)
    held_response = surrogate.predict(points, PredictionConfig(include_observation_noise=True))
    truth = [ishigami(p["x1"], p["x2"], p["x3"]) for p in points]
    error = math.sqrt(
        statistics.fmean((m - t) ** 2 for m, t in zip(held.mean[OUTCOME], truth, strict=True))
    )
    covered = statistics.fmean(
        abs(t - m) <= 1.96 * s
        for m, s, t in zip(held.mean[OUTCOME], held.std[OUTCOME], truth, strict=True)
    )
    implied = statistics.median(
        math.sqrt(max(r**2 - s**2, 0.0))
        for r, s in zip(held_response.std[OUTCOME], held.std[OUTCOME], strict=True)
    )
    print()
    print("3. Predictions at settings that are not in the table")
    say()
    say(
        "predict() takes any settings that the problem allows. Each number is about one of "
        f"two things, and the prediction says which: the function itself (space "
        f"'{latent.space}', noise included: {latent.includes_observation_noise}), or a new "
        f"measurement at those settings (space '{response.space}', noise included: "
        f"{response.includes_observation_noise}). A new measurement is as uncertain as the "
        "function plus the noise of a measurement."
    )
    say()
    print(
        f"   {'x1':>5}  {'x2':>5}  {'x3':>5}  {'true function':>13}  "
        f"{'function (mean +- std)':>22}  {'new measurement (std)':>21}"
    )
    for position, setting in enumerate(NEW_SETTINGS):
        function = ishigami(setting["x1"], setting["x2"], setting["x3"])
        mean, std = latent.mean[OUTCOME][position], latent.std[OUTCOME][position]
        print(
            f"   {setting['x1']:5.1f}  {setting['x2']:5.1f}  {setting['x3']:5.1f}  "
            f"{function:13.2f}  {f'{mean:.2f} +- {std:.2f}':>22}  "
            f"{response.std[OUTCOME][position]:21.2f}"
        )
    say()
    say(
        f"On {len(points)} other settings, the mean is off by {error:.2f} (root mean "
        f"squared), "
        f"against a spread of the true function of {statistics.pstdev(truth):.1f}, and the "
        f"interval of two standard deviations contains the true function at {covered:.0%} of "
        f"them (it claims 95%). The noise that the model finds in the table is "
        f"{implied:.2f}; the table was made with {NOISE_STD}."
    )

    generator = torchGenerator(SAMPLE_SEED, RuntimeConfig())
    draws = surrogate.sample(
        NEW_SETTINGS, SamplingConfig(n_samples=N_SAMPLES), generator=generator
    )
    first, second = draws[:, 0, 0], draws[:, 1, 0]
    print()
    print("4. Samples")
    say()
    say(
        f"sample() draws {N_SAMPLES} possible versions of the function at the three "
        f"settings at once (an array of shape {tuple(draws.shape)}), from a generator that "
        f"the caller seeds ({SAMPLE_SEED} here), so the same seed gives the same draws and "
        "no global random state is read. Their mean and spread are the prediction. What "
        "they add is the joint behavior: a prediction describes each setting on its own, so "
        "it does not say how likely it is that the function is higher at the first setting "
        "than at the second. The draws do:"
    )
    say()
    say(
        f"The function is higher at the first setting than at the second in "
        f"{float((first > second).float().mean()):.0%} of the draws. The true values are "
        f"{ishigami(**NEW_SETTINGS[0]):.2f} and {ishigami(**NEW_SETTINGS[1]):.2f}."
    )

    importance = runAnalysis(surrogate, trials, IMPORTANCE).forOutcome(OUTCOME)
    known_first, known_total = knownImportance()
    print()
    print("5. Which settings matter")
    say()
    say(
        "parameter_importance_v1 asks the model, not the table, how much of the variation of "
        "the response each setting explains: alone (first order) and counting its "
        "interactions with the others (total order). The known values of the function are "
        "next to the estimates."
    )
    say()
    print("             first order           total order")
    print("             model   known         model   known")
    for name in PARAMETERS:
        print(
            f"   {name}      {importance.first_order[name]:5.2f}   {known_first[name]:5.2f}"
            f"         {importance.total_order[name]:5.2f}   {known_total[name]:5.2f}"
        )
    say()
    say(
        "x2 matters most on its own. x3 explains almost nothing alone, but a good share of "
        "the response depends on it through x1: its total order is far above its first, and "
        "so is that of x1 above its own. A look at one setting at a time, in the table, "
        "cannot say this."
    )

    loo = runAnalysis(surrogate, trials, LOO)
    record = loo.forOutcome(OUTCOME)
    spread = statistics.pstdev(point.standardized_residual for point in record.points)
    print()
    print("6. Can the model be trusted")
    say()
    say(
        f"loo_cross_validation_v1 removes each of the {loo.n_observations} rows in turn, "
        "predicts it from the others, and compares the prediction with the measurement. If "
        "the uncertainty of the model is honest, an interval that claims a level contains "
        "the measurement about that often:"
    )
    say()
    print("   claimed   observed")
    for level, share in zip(loo.coverage_levels, record.coverage, strict=True):
        print(f"   {level:7.0%}   {share:8.0%}")
    say()
    say(
        f"Shares a little below the claimed levels mean a model a little too sure of itself, "
        f"and above them a model too cautious. The errors, divided by the uncertainty that "
        f"the model claimed, have a spread of {spread:.2f}: 1 would be an uncertainty that is "
        f"exactly right. These are predictions of measurements, so they are in the space "
        f"'{loo.space}', noise included."
    )

    slice_grid = runAnalysis(surrogate, trials, SLICE)
    map_grid = runAnalysis(surrogate, trials, MAP)
    x1s, x2s = (axis.values for axis in map_grid.axes)
    model_map = list(map_grid.forOutcome(OUTCOME).mean)
    true_map = [ishigami(a, b, 0.0) for a in x1s for b in x2s]
    map_error = math.sqrt(
        statistics.fmean((m - t) ** 2 for m, t in zip(model_map, true_map, strict=True))
    )
    low, high = min(true_map), max(true_map)
    print()
    print("7. A picture of the model")
    say()
    say(
        "prediction_grid_v1 predicts on a regular grid over one or two settings and holds the "
        "others where the configuration says. Along x2, with x1 and x3 at 0, the response is "
        "7 sin(x2)^2:"
    )
    say()
    print("   x2       true   model   +- std")
    for value, mean, std in zip(
        slice_grid.axes[0].values,
        slice_grid.forOutcome(OUTCOME).mean,
        slice_grid.forOutcome(OUTCOME).std,
        strict=True,
    ):
        print(f"   {value:5.2f}  {A * math.sin(value) ** 2:6.2f}  {mean:6.2f}  {std:6.2f}")
    say()
    say(
        "Over x1 and x2, with x3 at 0, the model and the true function side by side (the "
        f"darker the character, the higher the response, from {low:.0f} to {high:.0f}). The "
        f"two differ by {map_error:.2f} on average (root mean squared)."
    )
    say()
    left = mapOf(model_map, (len(x1s), len(x2s)), "the model", low, high)
    right = mapOf(true_map, (len(x1s), len(x2s)), "the true function", low, high)
    for left_line, right_line in zip(left, right, strict=True):
        print(f"   {left_line}   {right_line}".rstrip())

    print()
    print("8. What is refused")
    say()
    say(
        "A row that is not a point of the search space cannot be encoded for the model. It is "
        "refused when the surrogate is built, and the message names the row:"
    )
    say()
    broken = [dict(row) for row in rows]
    broken[17]["x1"] = "4.2"
    try:
        buildSurrogate(problem, SURROGATE, trialsFromRows(problem, broken), {"seed": 0})
    except SurrogateContextError as refusal:
        for line in refusal.message.splitlines():
            print(
                textwrap.fill(
                    line, REPORT_WIDTH, initial_indent=" " * 8, subsequent_indent=" " * 10
                )
            )


if __name__ == "__main__":
    main()
