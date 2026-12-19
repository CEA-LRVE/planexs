"""UC-9: a mixed search space with conditional and derived parameters, and with linear and
nonlinear constraints (roadmap task P9-09; specification 7, FR1, FR9, FR13, FR14, FR17).

The scenario is a study as a caller gives it: a configuration with a search space, one
continuous outcome and an optimize goal, and no policy, so the study takes the default recipe
of its goal. The test drives it through the loop of specification 5.2 (ask, evaluate, tell) and
checks the one thing that this use case is about: that what the study suggests is always a
point of the space, however strange the space is. No component class is imported: everything
is selected by name, so the test also stands for the rule that a use case runs from
configuration plus registered components (specification 7.2). What it imports besides the
study is the search-space encoder and its settings, which are not components: the encoder is
what the second half of the card puts to the test.

The space is a coating process, with eight parameters that are searched and one that is
computed:

- `rate`, a real in [0.001, 1] on a log scale, which a learned model treats as a decade scale;
- `layers`, an integer in [2, 20] with a step of 2, so the legal values are 2, 4, ..., 20;
- `solvent`, an unordered categorical (water, ethanol, acetone);
- `grade`, an ordered choice (low, medium, high);
- `reflux_hours`, a real in [1, 8] that exists only when the solvent is ethanol: a conditional
  parameter (FR14), absent from every other suggestion;
- `fraction_a`, `fraction_b` and `fraction_c`, three reals in [0, 1] that make a mixture and
  have to sum to one: a linear equality constraint (FR9);
- `throughput`, `rate * layers`, a derived parameter that is computed and never searched;
- a nonlinear constraint, `rate * layers + 3 * fraction_a * fraction_b <= 2.5` (FR17), which
  the study has to respect and which a fifth of the legal-looking points break (see the
  acceptance numbers).

Some of the parameters have a default (FR13), and the step of `layers` is the discrete step of
the same requirement. The evaluation is a smooth function of all of them, known exactly, so the
test needs no noise and no model of its own.

What is checked, in the order of the card:

- the configuration builds a space with the stated parameters, defaults and constraints, and a
  default that does not fit its own parameter is refused with a message that names it;
- a goal with no policy takes the default recipe, a design and then a model;
- every suggestion, in the design and in the model phase, is legal and feasible. This is judged
  twice: by the study's own check (`Problem.validateParameterization`) and by a check written
  in this module from the declarations above, which does not call the library. Another test
  breaks a legal point in sixteen ways and shows that both checks notice each time (the
  derived value is the one thing that the study checks by type only, and the test says so);
- the encoder round trip holds: the encoding of a suggestion is the one that the layout of the
  specification gives, decoding it returns the suggestion, and the same is true from the other
  side, from encoded points that nobody evaluated;
- the nonlinear constraint, and the mixture, are saved and reloaded with the study (FR17), and
  a reloaded study suggests what the original would;
- a study is reproducible from its seed.

What is not checked: that the study finds the optimum of the function (the quality of the
search is the subject of UC-1 to UC-6; here a bad suggestion is one that is not in the space),
noise, a mixture of more than three components, and a second conditional parameter.
"""

from __future__ import annotations

import copy
import importlib.util
import logging
import math
import random
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch

from planexs.core.ConfigError import ConfigError
from planexs.core.configFiles import parseConfig
from planexs.domain.ParameterizationError import ParameterizationError
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.study.Study import Study

# ---------------------------------------------------------------------------------------------
# The acceptance numbers, and how they were chosen.
#
# What "many asks" is. The default recipe designs `max(5, 2 d)` points, 16 for eight searched
# parameters, and then fits a model. The design is cheap (the 16 points of a study take about a
# tenth of a second) and the model phase is not (an ask takes 8 to 10 s on two cores, mostly
# the optimization of the acquisition over a space with a categorical block, an ordered column,
# a grid and a conditional parameter). Two kinds of run follow from that, both fixed before the
# first measurement and not changed:
#
#   - one study, seed 0, that spends the whole design (16 points, asked for in four batches of
#     four, which is also a test of a batch) and then 6 asks of the model, one at a time: 22
#     suggestions, of which 6 come from a fitted model. More model asks would be a better test
#     and a slower one: this study takes 55 to 75 s, and 6 is as many as fits in a minute;
#   - five studies, seeds 1 to 5, that ask for their design in one batch of 16 and do not fit a
#     model: 80 more suggestions, in half a second. A design is where a point is most likely to
#     be illegal, because no model has yet pulled it towards the points that were told.
#
# So 102 suggestions are judged, 96 of them from a design. The seeds are the first ones, not
# chosen after looking: a probe of the design for seeds 0 to 9 found every suggestion legal.
#
# The tolerances. `CONSTRAINT_TOLERANCE` is 1e-8, for the equality of the mixture, for the
# nonlinear constraint and for the derived value. It is the one number of this module that was
# first set too tight, and the reason is worth keeping. The design makes its mixtures add up to
# one within 2.2e-16, a rounding. The model phase does not: its suggestions come from an
# optimizer, and over the runs made for this card the worst gap of a model-phase suggestion was
# 3.3e-15, 7.8e-15, 6.5e-14 and, in this study, 3.3e-11 (the runs differ in the function, in
# the order of the asks and in what was told). A first tolerance of 1e-9 passed, and was only
# 30 times above the worst case: too thin a margin for another platform, whose trajectory is
# not the same. 1e-8 is 300 times above it, two orders below the 1e-6 that the study accepts
# for a constraint (`ParameterizationCheckConfig`) and eight below the scale of the
# constraints, so that a suggestion which breaks one by a hundredth fails. The nonlinear
# constraint was never broken, not even by a rounding: the least slack of the 102 suggestions
# was 0.015 (a design point) and of the model phase 0.018. Bounds, steps and the names of the
# levels are checked exactly: a legal value is, by the declaration, exactly one of them. Three
# fractions are exactly 0.0, on a bound, and none is 1.0.
#
# `ROUND_TOLERANCE` is 1e-9, for the encoder round trip. A suggestion encoded and decoded came
# back with a deviation of 0.0 for every one of the 102 (relative to the value, or to 1e-12 for
# a value below that: a fraction can be 0.0). The encoding of each suggestion was within
# 1.1e-16 of the one written out by hand in `expectedRow`, rounding left every encoded
# suggestion where it was (0.0), and 256 encoded points that nobody evaluated came back within
# 1.1e-16 of their rounded selves, 170 of the 256 having no conditional parameter. The log
# scale is where an exponential and a logarithm meet, and it is why the tolerance is not zero.
# It is seven orders above the rounding of one subtraction.
#
# The constraint is not vacuous. A sampler written in this module, not the library's, draws
# `SAMPLER_SIZE` points of the legal values, a rate that is uniform in the logarithm, a layer
# count from the grid, and a mixture uniform on the simplex, and counts those that break the
# nonlinear constraint: 4,073 of 20,000 (20.4 %, seed 12345). `MIN_VIOLATING_SHARE` is 10 %, so
# that the constraint takes about a fifth of the points that look legal, and the suggestions
# are feasible because the study knows it, not because it could not be otherwise.
#
# The coverage. A design does not visit every level (with these seeds the design of seed 1 has
# one point with water and none with the grade high, and that of seed 2 has none with the
# grade high), so what is asserted is what holds for every study: both branches of the
# conditional parameter, points with a `reflux_hours` and points without it, are in the design
# of each of the six studies (ethanol in 5, 4, 10, 4, 4 and 10 of the 16), and, for the pooled
# suggestions, every solvent (ethanol 43, acetone 33, water 26), every grade (medium 60, low
# 23, high 19) and the three decades of the rate occur. Which levels the model prefers is not
# asserted: in this study all six of its suggestions are ethanol with the grade high and 10 or
# 12 layers, because that is what the function rewards, and that is the model doing its work.
# ---------------------------------------------------------------------------------------------

#: The number of points of the design: `max(5, 2 d)` for the 8 searched parameters.
DESIGN_SIZE = 16

#: The size of the batches in which the one long study asks for its design.
BATCH_SIZE = 4

#: The number of asks of the model phase of the one long study, one suggestion each.
MODEL_ASKS = 6

#: The seed of the one long study.
MAIN_SEED = 0

#: The seeds of the studies that ask for their design in one batch.
SWEEP_SEEDS = (1, 2, 3, 4, 5)

#: How far a constraint (the mixture, the nonlinear one) or the derived value may be from what
#: it should be, in the units of the constraint.
CONSTRAINT_TOLERANCE = 1e-8

#: How far an encoded or decoded value may be from the one that the round trip started with,
#: relative for a parameter value and absolute for a column of the unit cube.
ROUND_TOLERANCE = 1e-9

#: The number of points that the independent sampler draws, its seed, and the share of them
#: that has to break the nonlinear constraint.
SAMPLER_SIZE = 20000
SAMPLER_SEED = 12345
MIN_VIOLATING_SHARE = 0.10

#: The number of encoded points that nobody evaluated, and the seed that draws them.
ENCODED_SAMPLE_SIZE = 256
ENCODED_SAMPLE_SEED = 7

EXAMPLE = Path(__file__).parents[2] / "examples" / "uc09_mixed_space.py"

SOLVENTS = ("water", "ethanol", "acetone")
GRADES = ("low", "medium", "high")
FRACTIONS = ("fraction_a", "fraction_b", "fraction_c")

#: The bounds of the two reals that are not fractions, and the grid of the integer.
RATE_BOUNDS = (0.001, 1.0)
REFLUX_BOUNDS = (1.0, 8.0)
LAYER_GRID = tuple(range(2, 21, 2))

#: The parameters that every suggestion has; `reflux_hours` is added when the solvent is
#: ethanol.
ALWAYS_PRESENT = frozenset({"rate", "layers", "solvent", "grade", *FRACTIONS, "throughput"})

#: The nonlinear constraint as it is written, and its bound.
NONLINEAR_EXPRESSION = "rate * layers + 3 * fraction_a * fraction_b"
NONLINEAR_BOUND = 2.5

#: The defaults that the configuration gives (FR13). The mixture has none: a default for one
#: of its parts would have to be the whole of a mixture to be a legal point.
DEFAULTS: dict[str, Any] = {
    "rate": 0.1,
    "layers": 8,
    "solvent": "water",
    "grade": "medium",
    "reflux_hours": 4.0,
}

CONFIG: dict[str, Any] = {
    "problem": {
        "search_space": {
            "parameters": [
                {
                    "type": "range",
                    "name": "rate",
                    "bounds": list(RATE_BOUNDS),
                    "scaling": "log",
                    "default": DEFAULTS["rate"],
                },
                {
                    "type": "range",
                    "name": "layers",
                    "bounds": [2, 20],
                    "parameter_type": "int",
                    "step_size": 2,
                    "default": DEFAULTS["layers"],
                },
                {
                    "type": "choice",
                    "name": "solvent",
                    "values": list(SOLVENTS),
                    "parameter_type": "str",
                    "is_ordered": False,
                    "dependent_parameters": [["ethanol", ["reflux_hours"]]],
                    "default": DEFAULTS["solvent"],
                },
                {
                    "type": "choice",
                    "name": "grade",
                    "values": list(GRADES),
                    "parameter_type": "str",
                    "is_ordered": True,
                    "default": DEFAULTS["grade"],
                },
                {
                    "type": "range",
                    "name": "reflux_hours",
                    "bounds": list(REFLUX_BOUNDS),
                    "default": DEFAULTS["reflux_hours"],
                },
                {"type": "range", "name": "fraction_a", "bounds": [0.0, 1.0]},
                {"type": "range", "name": "fraction_b", "bounds": [0.0, 1.0]},
                {"type": "range", "name": "fraction_c", "bounds": [0.0, 1.0]},
                {
                    "type": "derived",
                    "name": "throughput",
                    "expression": "rate * layers",
                    "parameter_type": "float",
                },
            ],
            "constraints": [
                {
                    "type": "linear",
                    "coefficients": {name: 1.0 for name in FRACTIONS},
                    "bound": 1.0,
                    "comparator": "=",
                },
                {
                    "type": "nonlinear",
                    "expression": NONLINEAR_EXPRESSION,
                    "comparator": "<=",
                    "bound": NONLINEAR_BOUND,
                },
            ],
        },
        "outcomes": [{"name": "y", "type": "continuous"}],
    },
    "goal": {"type": "optimize_v1", "outcomes": {"y": "maximize"}},
}


def studyConfig(seed: int) -> dict[str, Any]:
    """The configuration of a study of the scenario. It holds no policy, so the study takes the
    recipe of its goal."""
    config = copy.deepcopy(CONFIG)
    config["seed"] = seed
    return config


def evaluate(parameters: Mapping[str, Any]) -> dict[str, float]:
    """The evaluation that a caller does between an ask and a tell: a smooth function of every
    parameter, known exactly, with its best region inside the space. The derived value is used
    as the study returns it, so a missing or a wrong one would be seen. A solvent has a value,
    a grade has a value, and the reflux time matters only for ethanol, as it only exists
    there."""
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


def violations(parameters: Mapping[str, Any]) -> list[str]:
    """What is wrong with a parameterization, judged from the declarations of the scenario and
    nothing else: the library is not called. The list is empty for a point of the space.

    A message starts with the name of the parameter, or the constraint, that it is about.
    """
    found: list[str] = []
    expected = ALWAYS_PRESENT | (
        {"reflux_hours"} if parameters.get("solvent") == "ethanol" else frozenset()
    )
    for name in sorted(expected - set(parameters)):
        found.append(f"{name}: missing")
    for name in sorted(set(parameters) - expected):
        found.append(f"{name}: not a parameter here")

    def real(name: str, bounds: tuple[float, float]) -> float | None:
        value = parameters.get(name)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int | float):
            found.append(f"{name}: not a number")
            return None
        if not bounds[0] <= value <= bounds[1]:
            found.append(f"{name}: {value!r} outside {bounds}")
        return float(value)

    rate = real("rate", RATE_BOUNDS)
    if "reflux_hours" in parameters:
        real("reflux_hours", REFLUX_BOUNDS)
    fractions = [real(name, (0.0, 1.0)) for name in FRACTIONS]

    layers = parameters.get("layers")
    if layers is not None and (type(layers) is not int or layers not in LAYER_GRID):
        found.append(f"layers: {layers!r} not one of {LAYER_GRID}")
    if "solvent" in parameters and parameters["solvent"] not in SOLVENTS:
        found.append(f"solvent: {parameters['solvent']!r} not one of {SOLVENTS}")
    if "grade" in parameters and parameters["grade"] not in GRADES:
        found.append(f"grade: {parameters['grade']!r} not one of {GRADES}")

    if all(f is not None for f in fractions):
        total = sum(f for f in fractions if f is not None)
        if abs(total - 1.0) > CONSTRAINT_TOLERANCE:
            found.append(f"mixture: the fractions sum to {total!r}, not 1")
    if rate is not None and type(layers) is int and fractions[0] is not None:
        if fractions[1] is not None:
            nonlinear = rate * layers + 3 * fractions[0] * fractions[1]
            if nonlinear > NONLINEAR_BOUND + CONSTRAINT_TOLERANCE:
                found.append(f"nonlinear: {nonlinear!r} is above {NONLINEAR_BOUND}")
        throughput = parameters.get("throughput")
        computed = rate * layers
        if (
            isinstance(throughput, int | float)
            and not isinstance(throughput, bool)
            and abs(throughput - computed) > CONSTRAINT_TOLERANCE * max(1.0, computed)
        ):
            found.append(f"throughput: {throughput!r} is not rate * layers")
    return found


def mixtureGap(parameters: Mapping[str, Any]) -> float:
    """How far the fractions of a suggestion are from summing to one."""
    return float(abs(sum(parameters[name] for name in FRACTIONS) - 1.0))


def nonlinearSlack(parameters: Mapping[str, Any]) -> float:
    """How far below its bound the nonlinear constraint is at a suggestion; negative if it is
    broken."""
    left = (
        parameters["rate"] * parameters["layers"]
        + 3 * parameters["fraction_a"] * parameters["fraction_b"]
    )
    return float(NONLINEAR_BOUND - left)


def tellAll(study: Study, trials: Sequence[Trial]) -> None:
    """Evaluates the trials, as a caller does, and tells the study."""
    for trial in trials:
        study.tell(trial.id, evaluate(trial.parameters))


def runMain(model_asks: int = MODEL_ASKS) -> Study:
    """The one long study: the design in batches of `BATCH_SIZE`, then `model_asks` asks of
    the model, one suggestion each."""
    study = Study.fromConfig(studyConfig(MAIN_SEED))
    for _ in range(DESIGN_SIZE // BATCH_SIZE):
        tellAll(study, study.ask(BATCH_SIZE))
    for _ in range(model_asks):
        tellAll(study, study.ask(1))
    return study


def runSweep(seed: int) -> tuple[Study, list[Trial]]:
    """A study that asks for its whole design in one batch and is not told anything."""
    study = Study.fromConfig(studyConfig(seed))
    return study, study.ask(DESIGN_SIZE)


class WarningCollector(logging.Handler):
    """Keeps the warnings that the library logs while it runs, as `logger: message`."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(f"{record.name}: {record.getMessage()}")


@pytest.fixture(scope="module")
def mainRun() -> tuple[Study, list[str]]:
    """The one long study, and the warnings that the library logged while it ran."""
    collector = WarningCollector()
    library = logging.getLogger("planexs")
    library.addHandler(collector)
    try:
        study = runMain()
    finally:
        library.removeHandler(collector)
    return study, collector.messages


@pytest.fixture(scope="module")
def mainStudy(mainRun: tuple[Study, list[str]]) -> Study:
    return mainRun[0]


@pytest.fixture(scope="module")
def sweeps() -> dict[int, tuple[Study, list[Trial]]]:
    return {seed: runSweep(seed) for seed in SWEEP_SEEDS}


@pytest.fixture(scope="module")
def everySuggestion(
    mainStudy: Study, sweeps: dict[int, tuple[Study, list[Trial]]]
) -> list[dict[str, Any]]:
    """The parameters of every suggestion of the module, the long study's first."""
    parameters = [dict(trial.parameters) for trial in mainStudy.trials()]
    for _, trials in sweeps.values():
        parameters.extend(dict(trial.parameters) for trial in trials)
    return parameters


@pytest.fixture(scope="module")
def encoder(mainStudy: Study) -> SearchSpaceEncoder:
    """The encoder of the search space of the scenario, with the encoder settings that the
    study resolved. The study has no accessor for the object that its policy built from them,
    so this one is built the same way, from the space and the settings."""
    settings = EncoderConfig.model_validate(mainStudy.resolvedPolicyConfig()["encoder"])
    return SearchSpaceEncoder(mainStudy.problem.search_space, config=settings)


class TestTheSearchSpace:
    def test_the_configuration_builds_the_parameters_that_it_declares(
        self, mainStudy: Study
    ) -> None:
        space = mainStudy.problem.search_space

        assert list(space.parameter_names) == [
            "rate",
            "layers",
            "solvent",
            "grade",
            "reflux_hours",
            *FRACTIONS,
            "throughput",
        ]
        assert len(space.constraints) == 2

    def test_the_defaults_and_the_step_are_kept(self, mainStudy: Study) -> None:
        # FR13. A default is data: it is validated when the space is built (next test) and it
        # is what an analysis holds a parameter at when it is not an axis.
        parameters: dict[str, Any] = {
            p.name: p for p in mainStudy.problem.search_space.parameters
        }
        defaults = {n: p.default for n, p in parameters.items() if p.default is not None}

        assert defaults == DEFAULTS
        assert parameters["layers"].step_size == 2

    def test_the_constraints_are_the_two_that_the_card_asks_for(
        self, mainStudy: Study
    ) -> None:
        constraints: list[Any] = list(mainStudy.problem.search_space.constraints)
        linear, nonlinear = constraints

        assert linear.coefficients == {name: 1.0 for name in FRACTIONS}
        assert (linear.comparator, linear.bound) == ("=", 1.0)
        assert nonlinear.expression == NONLINEAR_EXPRESSION
        assert (nonlinear.comparator, nonlinear.bound) == ("<=", NONLINEAR_BOUND)

    @pytest.mark.parametrize(
        ("name", "default", "words"),
        [
            ("layers", 7, "step_size"),
            ("layers", 30, "outside its own bounds"),
            ("rate", 5.0, "outside its own bounds"),
            ("solvent", "toluene", "not one of its own values"),
        ],
    )
    def test_a_default_that_does_not_fit_its_parameter_is_refused_by_name(
        self, name: str, default: Any, words: str
    ) -> None:
        config = studyConfig(0)
        for parameter in config["problem"]["search_space"]["parameters"]:
            if parameter["name"] == name:
                parameter["default"] = default

        with pytest.raises(ConfigError) as caught:
            Study.fromConfig(config)

        assert f"'{name}'" in str(caught.value)
        assert words in str(caught.value)

    def test_the_nonlinear_constraint_takes_points_away(self) -> None:
        # A sampler of this module, not the library's: points of the legal values, a rate
        # uniform in the logarithm, a layer count of the grid and a mixture uniform on the
        # simplex (two sorted uniforms cut the unit interval in three). If the constraint
        # took nothing away, a study would be feasible without knowing about it.
        rng = random.Random(SAMPLER_SEED)
        broken = 0
        for _ in range(SAMPLER_SIZE):
            rate = 10 ** rng.uniform(math.log10(RATE_BOUNDS[0]), math.log10(RATE_BOUNDS[1]))
            layers = rng.choice(LAYER_GRID)
            low, high = sorted((rng.random(), rng.random()))
            broken += rate * layers + 3 * low * (high - low) > NONLINEAR_BOUND

        assert broken / SAMPLER_SIZE >= MIN_VIOLATING_SHARE


class TestTheDefaultRecipe:
    def test_a_goal_with_no_policy_takes_the_recipe_of_the_goal(
        self, mainStudy: Study
    ) -> None:
        description = mainStudy.describe()

        assert "policy" not in CONFIG
        assert mainStudy.recipe_position is not None
        assert description["policy"]["origin"] == "recipe"
        assert mainStudy.resolvedPolicyConfig()["type"] == "composed_v1"

    def test_the_design_comes_first_and_then_the_model(self, mainStudy: Study) -> None:
        trials = mainStudy.trials()
        phases = [trial.metadata["phase"] for trial in trials]

        assert mainStudy.resolvedPolicyConfig()["model_phase_start"] == DESIGN_SIZE
        assert phases == ["design"] * DESIGN_SIZE + ["model"] * MODEL_ASKS

    def test_the_budget_is_spent_and_every_trial_is_completed(self, mainStudy: Study) -> None:
        trials = mainStudy.trials()

        assert mainStudy.ask_count == DESIGN_SIZE // BATCH_SIZE + MODEL_ASKS
        assert [trial.id for trial in trials] == list(range(DESIGN_SIZE + MODEL_ASKS))
        assert {trial.state for trial in trials} == {TrialState.completed}


class TestEverySuggestionIsLegalAndFeasible:
    def test_the_number_of_suggestions_judged_is_the_stated_one(
        self, everySuggestion: list[dict[str, Any]]
    ) -> None:
        assert (
            len(everySuggestion) == DESIGN_SIZE + MODEL_ASKS + len(SWEEP_SEEDS) * DESIGN_SIZE
        )

    def test_the_check_of_this_module_finds_nothing_wrong_with_any_of_them(
        self, everySuggestion: list[dict[str, Any]]
    ) -> None:
        for parameters in everySuggestion:
            assert violations(parameters) == [], parameters

    def test_the_check_of_the_study_accepts_every_one_of_them(
        self, mainStudy: Study, everySuggestion: list[dict[str, Any]]
    ) -> None:
        for parameters in everySuggestion:
            mainStudy.problem.validateParameterization(parameters)

    def test_the_model_phase_is_as_legal_as_the_design(self, mainStudy: Study) -> None:
        model = [t for t in mainStudy.trials() if t.metadata["phase"] == "model"]

        assert len(model) == MODEL_ASKS
        for trial in model:
            assert violations(trial.parameters) == [], trial.parameters
            assert mixtureGap(trial.parameters) <= CONSTRAINT_TOLERANCE
            assert nonlinearSlack(trial.parameters) >= -CONSTRAINT_TOLERANCE

    def test_the_model_phase_met_the_constraints_without_a_fallback(
        self, mainRun: tuple[Study, list[str]]
    ) -> None:
        # When the candidate of the optimizer is not feasible after rounding, the optimizer
        # falls back to the best of a set of random feasible points and logs a warning. The
        # suggestion is then feasible all the same, so the checks above cannot tell that the
        # optimizer ignored a constraint: its repair would hide it. This one can. Here the
        # nonlinear constraint binds (the least slack of the model phase is 0.018, for a
        # throughput of 2.48 against 2.5), and the optimizer meets it by itself.
        _, warnings = mainRun

        assert warnings == []

    def test_the_mixture_adds_up_and_the_derived_value_is_computed(
        self, everySuggestion: list[dict[str, Any]]
    ) -> None:
        for parameters in everySuggestion:
            assert mixtureGap(parameters) <= CONSTRAINT_TOLERANCE
            assert parameters["throughput"] == pytest.approx(
                parameters["rate"] * parameters["layers"], rel=CONSTRAINT_TOLERANCE
            )

    def test_the_conditional_parameter_is_there_exactly_when_its_solvent_is(
        self, everySuggestion: list[dict[str, Any]]
    ) -> None:
        for parameters in everySuggestion:
            assert ("reflux_hours" in parameters) == (parameters["solvent"] == "ethanol")

    def test_both_branches_of_the_conditional_are_in_the_design_of_every_study(
        self, mainStudy: Study, sweeps: dict[int, tuple[Study, list[Trial]]]
    ) -> None:
        designs = {MAIN_SEED: list(mainStudy.trials())[:DESIGN_SIZE]}
        designs.update({seed: trials for seed, (_, trials) in sweeps.items()})

        for seed, trials in designs.items():
            with_reflux = sum("reflux_hours" in t.parameters for t in trials)
            assert 0 < with_reflux < DESIGN_SIZE, (
                f"seed {seed}: {with_reflux} of {len(trials)}"
            )

    def test_every_solvent_and_every_grade_is_suggested_somewhere(
        self, everySuggestion: list[dict[str, Any]]
    ) -> None:
        assert {p["solvent"] for p in everySuggestion} == set(SOLVENTS)
        assert {p["grade"] for p in everySuggestion} == set(GRADES)

    def test_the_layers_are_whole_numbers_of_the_grid_and_the_rate_covers_its_decades(
        self, everySuggestion: list[dict[str, Any]]
    ) -> None:
        layers = {p["layers"] for p in everySuggestion}
        decades = {math.floor(math.log10(p["rate"])) for p in everySuggestion}

        assert layers <= set(LAYER_GRID)
        assert all(type(p["layers"]) is int for p in everySuggestion)
        assert decades == {-3, -2, -1}


class TestTheCheckCanFail:
    LEGAL_WATER: ClassVar[dict[str, Any]] = {
        "rate": 0.05,
        "layers": 8,
        "solvent": "water",
        "grade": "low",
        "fraction_a": 0.5,
        "fraction_b": 0.3,
        "fraction_c": 0.2,
        "throughput": 0.4,
    }
    LEGAL_ETHANOL: ClassVar[dict[str, Any]] = {
        **LEGAL_WATER,
        "solvent": "ethanol",
        "reflux_hours": 3.0,
    }

    #: Sixteen ways to leave the space, each from a legal point: the first column names the
    #: way, the second the legal point it starts from, the third what is changed (None removes
    #: the parameter) and the fourth the start of the message that this module's check gives.
    BROKEN: ClassVar[list[tuple[str, str, dict[str, Any], str]]] = [
        ("rate below its bound", "water", {"rate": 0.0005}, "rate: "),
        ("rate above its bound", "water", {"rate": 2.0}, "rate: "),
        ("layers off the step", "water", {"layers": 7}, "layers: "),
        ("layers not whole", "water", {"layers": 8.5}, "layers: "),
        ("layers above the bound", "water", {"layers": 22}, "layers: "),
        ("unknown solvent", "water", {"solvent": "toluene"}, "solvent: "),
        ("unknown grade", "water", {"grade": "top"}, "grade: "),
        ("reflux time given with water", "water", {"reflux_hours": 3.0}, "reflux_hours: "),
        (
            "reflux time missing with ethanol",
            "ethanol",
            {"reflux_hours": None},
            "reflux_hours: ",
        ),
        ("reflux time out of bounds", "ethanol", {"reflux_hours": 9.0}, "reflux_hours: "),
        ("mixture that sums to 0.9", "water", {"fraction_c": 0.1}, "mixture: "),
        ("mixture that sums to 1.1", "water", {"fraction_c": 0.3}, "mixture: "),
        ("fraction missing", "water", {"fraction_a": None}, "fraction_a: "),
        (
            "nonlinear bound broken by the rate",
            "water",
            {"rate": 0.9, "layers": 20, "throughput": 18.0},
            "nonlinear: ",
        ),
        (
            "nonlinear bound broken by the mixture",
            "water",
            {
                "rate": 0.2,
                "layers": 12,
                "fraction_a": 0.7,
                "fraction_c": 0.0,
                "throughput": 2.4,
            },
            "nonlinear: ",
        ),
        ("a parameter that is not there", "water", {"color": "red"}, "color: "),
    ]

    @staticmethod
    def broken(base: str, changes: Mapping[str, Any]) -> dict[str, Any]:
        point = dict(
            TestTheCheckCanFail.LEGAL_ETHANOL
            if base == "ethanol"
            else TestTheCheckCanFail.LEGAL_WATER
        )
        for name, value in changes.items():
            if value is None:
                del point[name]
            else:
                point[name] = value
        return point

    def test_the_legal_points_that_the_cases_start_from_are_legal_for_both_checks(
        self, mainStudy: Study
    ) -> None:
        for point in (self.LEGAL_WATER, self.LEGAL_ETHANOL):
            assert violations(point) == []
            mainStudy.problem.validateParameterization(point)

    @pytest.mark.parametrize(("way", "base", "changes", "start"), BROKEN)
    def test_the_check_of_this_module_notices_it(
        self, way: str, base: str, changes: dict[str, Any], start: str
    ) -> None:
        found = violations(self.broken(base, changes))

        assert found, way
        assert any(message.startswith(start) for message in found), (way, found)

    @pytest.mark.parametrize(("way", "base", "changes", "start"), BROKEN)
    def test_the_check_of_the_study_notices_it_too(
        self, mainStudy: Study, way: str, base: str, changes: dict[str, Any], start: str
    ) -> None:
        with pytest.raises(ParameterizationError):
            mainStudy.problem.validateParameterization(self.broken(base, changes))

    def test_a_wrong_derived_value_is_seen_by_this_module_and_judged_by_type_by_the_study(
        self, mainStudy: Study
    ) -> None:
        # The study checks a derived value that a caller gives by its type only, as the
        # docstring of `Derived.validateValue` says: it computes the value where it needs it.
        # So a suggestion's `throughput` is held to its expression by this module alone.
        wrong = {**self.LEGAL_WATER, "throughput": 5.0}

        assert violations(wrong) == ["throughput: 5.0 is not rate * layers"]
        mainStudy.problem.validateParameterization(wrong)

    def test_the_check_of_this_module_is_not_deceived_by_a_boolean_for_a_number(self) -> None:
        found = violations({**self.LEGAL_WATER, "rate": True})

        assert any(message.startswith("rate: ") for message in found)


class TestTheEncoderRoundTrip:
    @staticmethod
    def expectedRow(parameters: Mapping[str, Any]) -> list[float]:
        """The encoding that the layout of specification 3.4 gives to a suggestion, written out
        by hand: a log range as the position of its logarithm, a grid range as the position
        of its index, an unordered choice as one 0/1 column per level, an ordered choice as
        its rank, a conditional parameter that is absent at the middle of its range, and
        a plain range as its position in the bounds."""
        low, high = (math.log10(bound) for bound in RATE_BOUNDS)
        row = [
            (math.log10(parameters["rate"]) - low) / (high - low),
            (parameters["layers"] - LAYER_GRID[0]) / (LAYER_GRID[-1] - LAYER_GRID[0]),
            *[1.0 if parameters["solvent"] == level else 0.0 for level in SOLVENTS],
            GRADES.index(parameters["grade"]) / (len(GRADES) - 1),
        ]
        if "reflux_hours" in parameters:
            row.append(
                (parameters["reflux_hours"] - REFLUX_BOUNDS[0])
                / (REFLUX_BOUNDS[1] - REFLUX_BOUNDS[0])
            )
        else:
            row.append(0.5)
        row.extend(parameters[name] for name in FRACTIONS)
        return row

    def test_the_encoding_has_the_columns_that_the_layout_gives_it(
        self, encoder: SearchSpaceEncoder
    ) -> None:
        # Eight searched parameters in ten columns: the solvent takes three. The derived
        # parameter takes none.
        layout = {e.name: (e.kind, e.column, e.n_columns) for e in encoder.encodings}

        assert encoder.n_columns == 10
        assert layout == {
            "rate": ("range", 0, 1),
            "layers": ("range", 1, 1),
            "solvent": ("categorical", 2, 3),
            "grade": ("ordered", 5, 1),
            "reflux_hours": ("range", 6, 1),
            "fraction_a": ("range", 7, 1),
            "fraction_b": ("range", 8, 1),
            "fraction_c": ("range", 9, 1),
        }
        assert encoder.unit_bounds.tolist() == [[0.0] * 10, [1.0] * 10]

    def test_a_suggestion_is_encoded_as_the_layout_says(
        self, encoder: SearchSpaceEncoder, everySuggestion: list[dict[str, Any]]
    ) -> None:
        for parameters in everySuggestion:
            encoded = encoder.encodeParameters(parameters)

            assert encoded.tolist() == pytest.approx(
                self.expectedRow(parameters), abs=ROUND_TOLERANCE
            )
            assert bool(((encoded >= 0.0) & (encoded <= 1.0)).all())

    def test_a_suggestion_comes_back_from_its_encoding_as_it_was(
        self, encoder: SearchSpaceEncoder, everySuggestion: list[dict[str, Any]]
    ) -> None:
        for parameters in everySuggestion:
            decoded = encoder.decode(encoder.encodeParameters(parameters))

            assert list(decoded) == list(parameters)
            for name, value in parameters.items():
                assert type(decoded[name]) is type(value), name
                if isinstance(value, float):
                    assert decoded[name] == pytest.approx(value, rel=ROUND_TOLERANCE), name
                else:
                    assert decoded[name] == value, name

    def test_an_encoded_suggestion_is_a_point_that_rounding_leaves_where_it_is(
        self, encoder: SearchSpaceEncoder, everySuggestion: list[dict[str, Any]]
    ) -> None:
        for parameters in everySuggestion:
            encoded = encoder.encodeParameters(parameters)

            assert torch.allclose(encoder.snapColumns(encoded), encoded, atol=ROUND_TOLERANCE)

    def test_an_encoded_point_that_nobody_evaluated_decodes_to_legal_values(
        self, encoder: SearchSpaceEncoder
    ) -> None:
        # The other side of the round trip. A point of the unit cube, rounded onto valid values
        # by the decoding, is a parameterization of the space as far as the values go (it is
        # not a feasible point: the constraints are not the encoder's business). Encoding it
        # again and decoding it again changes nothing, and the encoding is the rounded point
        # itself, except that a conditional parameter that is not there is at its middle.
        points = encoder.sampleEncoded(
            ENCODED_SAMPLE_SIZE, seed=ENCODED_SAMPLE_SEED, snap=False
        )
        inactive = 0

        for point in points:
            decoded: dict[str, Any] = encoder.decode(point)
            again = encoder.encodeParameters(decoded)
            snapped = encoder.snapColumns(point)

            assert encoder.decode(again) == decoded
            assert ("reflux_hours" in decoded) == (decoded["solvent"] == "ethanol")
            for encoding in encoder.encodings:
                columns = slice(encoding.column, encoding.column + encoding.n_columns)
                if encoding.name in decoded:
                    assert torch.allclose(
                        again[columns], snapped[columns], atol=ROUND_TOLERANCE
                    )
                else:
                    inactive += 1
                    assert again[columns].tolist() == [0.5] * encoding.n_columns
            assert decoded["layers"] in LAYER_GRID
            assert decoded["grade"] in GRADES
            assert RATE_BOUNDS[0] <= decoded["rate"] <= RATE_BOUNDS[1]

        assert 0 < inactive < len(points)


class TestSavingAndReloading:
    def test_the_constraints_and_the_derived_parameter_survive_a_save(
        self, tmp_path: Path
    ) -> None:
        # FR17, and the same for the mixture. A study with a few trials is saved, the file is
        # read as text to see the expression written in it, and the study is loaded.
        study = Study.fromConfig(studyConfig(MAIN_SEED))
        tellAll(study, study.ask(BATCH_SIZE))
        path = tmp_path / "uc09.json"

        study.save({"type": "json_v1", "path": str(path)})
        loaded = Study.load({"type": "json_v1", "path": str(path)})

        assert NONLINEAR_EXPRESSION in path.read_text(encoding="utf-8")
        assert loaded.problem.search_space == study.problem.search_space
        assert (
            loaded.problem.search_space.constraints == study.problem.search_space.constraints
        )
        assert list(loaded.problem.search_space.parameter_names) == list(
            study.problem.search_space.parameter_names
        )

    def test_a_reloaded_study_suggests_what_the_original_would_and_it_is_feasible(
        self, tmp_path: Path
    ) -> None:
        study = Study.fromConfig(studyConfig(MAIN_SEED))
        tellAll(study, study.ask(BATCH_SIZE))
        study.save({"type": "json_v1", "path": str(tmp_path / "uc09.json")})
        loaded = Study.load({"type": "json_v1", "path": str(tmp_path / "uc09.json")})

        original_next = study.ask(DESIGN_SIZE - BATCH_SIZE)
        loaded_next = loaded.ask(DESIGN_SIZE - BATCH_SIZE)

        assert [t.parameters for t in loaded_next] == [t.parameters for t in original_next]
        for trial in loaded_next:
            assert violations(trial.parameters) == [], trial.parameters


class TestReproducibility:
    def test_the_same_seed_gives_the_same_design(
        self, sweeps: dict[int, tuple[Study, list[Trial]]]
    ) -> None:
        seed = SWEEP_SEEDS[0]
        _, first = sweeps[seed]
        _, second = runSweep(seed)

        assert [t.parameters for t in second] == [t.parameters for t in first]

    def test_another_seed_gives_another_design(
        self, sweeps: dict[int, tuple[Study, list[Trial]]]
    ) -> None:
        designs = [[t.parameters for t in trials] for _, trials in sweeps.values()]

        assert all(a != b for i, a in enumerate(designs) for b in designs[i + 1 :])

    def test_the_first_suggestion_of_the_model_is_the_same_in_a_second_run(
        self, mainStudy: Study
    ) -> None:
        # One model ask is 8 to 10 s, so a second run goes as far as the first one of them.
        # The same process and the same threads: the difference is zero where it was
        # measured, and the tolerance is the one of the round trip.
        again = runMain(model_asks=1).trials()
        first = mainStudy.trials()[: DESIGN_SIZE + 1]

        assert len(again) == len(first)
        for trial, reference in zip(again, first, strict=True):
            assert list(trial.parameters) == list(reference.parameters)
            for name, value in reference.parameters.items():
                assert trial.parameters[name] == pytest.approx(value, rel=ROUND_TOLERANCE), (
                    name
                )


def loadExample() -> Any:
    spec = importlib.util.spec_from_file_location("uc09_mixed_space_example", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestTheExample:
    def test_the_example_names_no_component_but_the_goal(self) -> None:
        # The card: the example uses the default recipe, with no component named explicitly.
        # Every registered component is named with a version suffix, so the names that the
        # source of the example contains say what it selects.
        source = EXAMPLE.read_text(encoding="utf-8")
        module = loadExample()
        config = parseConfig(module.CONFIG_YAML, "yaml")

        assert "policy" not in config
        assert set(re.findall(r"\b[a-z][a-z0-9_]*_v\d+\b", source)) == {"optimize_v1"}

    def test_the_example_runs_and_says_what_it_found(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        module = loadExample()

        module.main(budget=DESIGN_SIZE + 1)

        out = capsys.readouterr().out.lower()
        assert "default recipe" in out
        assert "design" in out and "model" in out
        assert "legal" in out and "feasible" in out
        assert "round trip" in out
