"""UC-9: a mixed search space with conditional and derived parameters and with constraints.

This is the use case of the specification (section 7) about the search space and its encoding
(FR1, FR9, FR13, FR14, FR17). A caller describes a space that is not a box of reals: a
log-scaled real, an integer with a step, an unordered and an ordered choice, a parameter that
exists only for one solvent, a parameter that is computed, a mixture that has to sum to one and
a nonlinear bound. Then the caller takes the default recipe and runs the loop of section 5.2:
ask for a point, evaluate it wherever and however, tell the study what was measured.

The process is a coating line. The parameters that are searched are `rate` (a real in
[0.001, 1] on a log scale), `layers` (an integer from 2 to 20 in steps of 2), `solvent` (water,
ethanol or acetone), `grade` (low, medium or high, in that order), `reflux_hours` (a real that
exists only with ethanol) and the three `fraction_*` of a mixture. `throughput` is computed
from the rate and the layers. The mixture sums to one, and `rate * layers + 3 * fraction_a *
fraction_b` stays at or below 2.5.

What the example shows:

- the study is built from a configuration alone, here a YAML text that holds a problem and a
  goal and names no policy and no component of a policy, so the study takes the default recipe
  of its goal;
- every suggestion is a legal point of the space, a feasible one, and the study's own check
  agrees: the solvent is one of three, the layers are on the grid, the reflux time is there
  exactly when the solvent is ethanol, the fractions add up to one, and the derived value is
  there;
- the encoding of the space is a round trip: a suggestion encoded as a point of the unit cube
  and decoded again is the suggestion.

The acceptance test of the same use case is `tests/use_cases/test_uc09_mixed_space.py`, which
states the budget, the seeds and the tolerances, and says how they were chosen.

Run with:
    uv run python examples/uc09_mixed_space.py
"""

from __future__ import annotations

import math
import textwrap
from collections import Counter
from collections.abc import Mapping
from typing import Any

from planexs.core.configFiles import parseConfig
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.study.Study import Study

#: The number of evaluations: the 16 of the design that the recipe takes for eight searched
#: parameters, and 4 of the model. A model ask takes about ten seconds on two cores.
BUDGET = 20

#: The seed of the study.
STUDY_SEED = 0

#: What the caller writes: the problem (the space, its two constraints and one continuous
#: outcome) and the goal. There is no policy: the goal proposes one.
CONFIG_YAML = """
problem:
  search_space:
    parameters:
      - {type: range, name: rate, bounds: [0.001, 1.0], scaling: log, default: 0.1}
      - {type: range, name: layers, bounds: [2, 20], parameter_type: int, step_size: 2,
         default: 8}
      - {type: choice, name: solvent, values: [water, ethanol, acetone],
         parameter_type: str, is_ordered: false, default: water,
         dependent_parameters: [[ethanol, [reflux_hours]]]}
      - {type: choice, name: grade, values: [low, medium, high], parameter_type: str,
         is_ordered: true, default: medium}
      - {type: range, name: reflux_hours, bounds: [1.0, 8.0], default: 4.0}
      - {type: range, name: fraction_a, bounds: [0.0, 1.0]}
      - {type: range, name: fraction_b, bounds: [0.0, 1.0]}
      - {type: range, name: fraction_c, bounds: [0.0, 1.0]}
      - {type: derived, name: throughput, expression: "rate * layers",
         parameter_type: float}
    constraints:
      - type: linear
        coefficients: {fraction_a: 1.0, fraction_b: 1.0, fraction_c: 1.0}
        comparator: "="
        bound: 1.0
      - type: nonlinear
        expression: "rate * layers + 3 * fraction_a * fraction_b"
        comparator: "<="
        bound: 2.5
  outcomes:
    - {name: y, type: continuous}
goal:
  type: optimize_v1
  outcomes: {y: maximize}
"""

FRACTIONS = ("fraction_a", "fraction_b", "fraction_c")


def say(text: str) -> None:
    """Prints a paragraph, wrapped."""
    print(textwrap.fill(text, width=96, subsequent_indent="  "))


def evaluate(parameters: Mapping[str, Any]) -> dict[str, float]:
    """The evaluation that the caller does between an ask and a tell: a smooth function of
    every parameter, known exactly. The reflux time matters only with ethanol, as it only
    exists there."""
    solvent = {"water": 0.0, "ethanol": 0.5, "acetone": 0.3}[parameters["solvent"]]
    grade = {"low": 0.0, "medium": 0.3, "high": 0.5}[parameters["grade"]]
    value = solvent + grade
    value -= 0.2 * (math.log10(parameters["rate"]) + 1.5) ** 2
    value -= ((parameters["layers"] - 12) / 10) ** 2
    value -= (parameters["fraction_a"] - 0.5) ** 2 + (parameters["fraction_b"] - 0.3) ** 2
    value += 0.3 * parameters["throughput"]
    if parameters["solvent"] == "ethanol":
        value -= ((parameters["reflux_hours"] - 5.0) ** 2) / 10
    return {"y": value}


def roundTripDeviation(encoder: SearchSpaceEncoder, parameters: Mapping[str, Any]) -> float:
    """How far a suggestion is from itself after one round trip through the encoder: encoded
    as a point of the unit cube, then decoded.

    Values that are not real numbers (the layer count, the solvent, the grade) have to come
    back equal, and the same parameters have to be there, so any difference in them is an
    error and not a deviation.

    Args:
        encoder: The encoder of the search space.
        parameters: A suggestion.

    Returns:
        The largest deviation of a real value, relative to the value (to 1e-12 where the value
        is smaller: a fraction can be exactly zero).

    Raises:
        AssertionError: if a parameter changed in a way that is not a rounding.
    """
    decoded: dict[str, Any] = encoder.decode(encoder.encodeParameters(parameters))
    assert list(decoded) == list(parameters), (decoded, parameters)
    deviation = 0.0
    for name, value in parameters.items():
        if isinstance(value, float):
            deviation = max(deviation, abs(decoded[name] - value) / max(abs(value), 1e-12))
        else:
            assert decoded[name] == value and type(decoded[name]) is type(value), name
    return deviation


def main(budget: int = BUDGET) -> None:
    """Runs the study of the default recipe and prints a short report.

    Args:
        budget: The number of evaluations. The design takes the first 16, so a budget under 17
            never fits a model.
    """
    config = parseConfig(CONFIG_YAML, "yaml")
    config["seed"] = STUDY_SEED
    study = Study.fromConfig(config)
    encoder = SearchSpaceEncoder(study.problem.search_space)

    legal = 0
    worst_gap = 0.0
    tightest_slack = math.inf
    worst_deviation = 0.0
    for _ in range(budget):
        (trial,) = study.ask(1)
        parameters: dict[str, Any] = dict(trial.parameters)
        # The study's own check: it raises if a value is illegal, a parameter that should be
        # there is not or one that should not is, or a constraint is broken.
        study.problem.validateParameterization(parameters)
        legal += 1
        worst_gap = max(worst_gap, abs(sum(parameters[name] for name in FRACTIONS) - 1.0))
        tightest_slack = min(
            tightest_slack,
            2.5
            - (
                parameters["rate"] * parameters["layers"]
                + 3 * parameters["fraction_a"] * parameters["fraction_b"]
            ),
        )
        worst_deviation = max(worst_deviation, roundTripDeviation(encoder, parameters))
        study.tell(trial.id, evaluate(parameters))

    trials = study.trials()
    description = study.describe()
    parts = {c["kind"]: c["type"] for c in description["components"]}
    phases = Counter(trial.metadata["phase"] for trial in trials)
    solvents = Counter(trial.parameters["solvent"] for trial in trials)
    with_reflux = sum("reflux_hours" in trial.parameters for trial in trials)
    ethanol = solvents["ethanol"]
    (best,) = study.analyze()
    answer: dict[str, Any] = dict(best.toDict())

    print(
        f"UC-9: a coating line with a mixed, conditional and constrained space, {budget} asks"
    )
    say(
        f"Space: {len(study.problem.search_space.parameter_names)} parameters, encoded in "
        f"{encoder.n_columns} columns (the solvent takes three, the derived throughput none), "
        f"and {len(study.problem.search_space.constraints)} constraints."
    )
    say(
        f"Policy: default recipe (position {description['policy']['recipe_position']} of the "
        f"goal's recipes), {description['policy']['type']} with design {parts['design']}, "
        f"surrogate {parts['surrogate']}, acquisition {parts['acquisition']} and optimizer "
        f"{parts['acquisition_optimizer']}"
    )
    print(
        f"Spent: {phases['design']} evaluations from the design and "
        f"{phases['model']} from the model"
    )
    say(
        f"Legal: the study's own check accepted {legal} of {len(trials)} suggestions "
        "(bounds, grid, levels, conditional and constraints)"
    )
    say(
        f"Feasible: the mixture was off by at most {worst_gap:.1e} from one, and the "
        f"nonlinear bound had a slack of at least {tightest_slack:.3f}"
    )
    say(
        f"Conditional: {ethanol} suggestions used ethanol and {with_reflux} had a reflux "
        f"time; the {len(trials) - ethanol} others had none "
        f"(water {solvents['water']}, acetone {solvents['acetone']})"
    )
    say(
        f"Encoder round trip: all {len(trials)} suggestions came back as they were "
        f"(largest relative deviation of a real {worst_deviation:.1e})"
    )
    parameters = answer["parameters"]
    print(
        f"Best observed value: {answer['values']['y']:.3f} (trial {answer['trial_id']}: "
        f"{parameters['solvent']}, grade {parameters['grade']}, "
        f"{parameters['layers']} layers, rate {parameters['rate']:.4f})"
    )


if __name__ == "__main__":
    main()
