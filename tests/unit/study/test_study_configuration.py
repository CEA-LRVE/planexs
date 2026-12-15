"""Unit tests for `Study.toConfig`, `Study.fromConfig` and `Study.describe` (roadmap task
P6-15, specification 5.9, 5.12, FR18, FR26; ADR-0013, decision 4).

What is tested: that `toConfig` writes the resolved configuration, complete and
JSON-compatible, with the policy that runs and a concrete seed; that `fromConfig` builds a
study from a mapping, a `StudyConfig`, a JSON file or a YAML file, with an empty history, and
refuses what does not validate or does not fit; that `toConfig`, then `fromConfig`, then
`toConfig` is a fixed point, for every goal, every kind of outcome, a given policy and every
setting; and that `describe` names the goal, the policy, the recipe that was chosen, the
components and the capability report.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from study_fakes import (
    composed,
    continuous,
    explore,
    levelSet,
    maximize,
    problemOf,
)

from planexs import (
    Boolean,
    Categorical,
    Derived,
    Fixed,
    Integer,
    LinearConstraint,
    Real,
    SearchSpace,
)
from planexs.config.StudyConfig import StudyConfig
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ConfigError import ConfigError
from planexs.core.configFiles import dumpConfig, parseConfig, readConfig, writeConfig
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.domain.Outcome import Outcome
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.Problem import Problem
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.study.Study import Study

BINARY = Outcome(name="phase", type="binary")

RANDOM = {"type": "random_policy_v1", "design": {"type": "sobol_v1", "n_points": 4}}

KEYS = [
    "name",
    "problem",
    "goal",
    "policy",
    "seed",
    "runtime",
    "parameterization_check",
    "analyses",
    "stopping",
]

YAML_STUDY = """\
problem:
  search_space:
    parameters:
      - {type: range, name: temperature, bounds: [20.0, 80.0]}
      - {type: choice, name: catalyst, values: [a, b, c], parameter_type: str}
  outcomes:
    - {name: yield, type: continuous}
goal:
  type: optimize_v1
  outcomes: {yield: maximize}
seed: 7
"""


class ProposingGoal(OptimizeGoal):
    """An optimize goal that proposes the recipes it was given and counts being asked."""

    def __init__(self, recipes: list[dict[str, Any]]) -> None:
        super().__init__(OptimizeGoalConfig(outcomes={"y": "maximize"}))
        self._proposed = recipes
        self.asked = 0

    def recipes(self, problem: Problem) -> list[dict[str, Any]]:
        """The recipes given to the constructor, as new dictionaries."""
        self.asked += 1
        return copy.deepcopy(self._proposed)


def constrainedProblem() -> Problem:
    """Every kind of parameter, a constraint and a continuous and a binary outcome."""
    return Problem(
        search_space=SearchSpace(
            [
                Real("x", 0.0, 1.0),
                Real("y", 0.0, 1.0),
                Real("ratio", 0.0, 1.0, step_size=0.1),
                Integer("cycles", 1, 10),
                Boolean("stirred"),
                Categorical(
                    "model", ["linear", "tree"], dependent_parameters={"tree": ["depth"]}
                ),
                Integer("depth", 1, 8),
                Fixed("scale", 3),
                Derived("total", "x + y", "float"),
            ],
            [LinearConstraint({"x": 1.0, "y": 1.0}, bound=1.0, comparator="<=")],
        ),
        outcomes=[
            Outcome(name="yield", type="continuous"),
            Outcome(name="phase", type="binary"),
        ],
    )


def constrainedStudy(**settings: Any) -> Study:
    """A study of the constrained problem with random search, which supports every kind of
    parameter and outcome that it has (the recipes of the optimize goal do not support a
    binary outcome next to a continuous objective)."""
    return Study(constrainedProblem(), maximize("yield"), policy=RANDOM, **settings)


def fixedPoint(study: Study) -> Study:
    """Rebuilds a study from its own configuration and checks that nothing was lost.

    Returns:
        The rebuilt study, for further checks.
    """
    first = study.toConfig()
    rebuilt = Study.fromConfig(first)
    assert rebuilt.toConfig() == first
    assert Study.fromConfig(rebuilt.toConfig()).toConfig() == first
    return rebuilt


CASES = [
    pytest.param(lambda: Study(problemOf(), maximize()), id="optimize, recipe"),
    pytest.param(
        lambda: Study(problemOf(*continuous("y", "z")), maximize("y", "z")),
        id="two objectives, recipe at position 1",
    ),
    pytest.param(lambda: Study(problemOf(), levelSet()), id="level set, recipe"),
    pytest.param(
        lambda: Study(problemOf(BINARY), levelSet("phase")), id="binary level set, recipe 1"
    ),
    pytest.param(lambda: Study(problemOf(), explore()), id="explore, recipe"),
    pytest.param(
        lambda: Study(problemOf(categorical=True), maximize(), seed=3),
        id="categorical parameter",
    ),
    pytest.param(
        lambda: Study(problemOf(), maximize(), policy=RANDOM, seed=5), id="given opaque policy"
    ),
    pytest.param(
        lambda: Study(
            problemOf(),
            maximize(),
            policy=composed(design={"type": "sobol_v1", "n_points": 9}),
            seed=2,
        ),
        id="given composed policy",
    ),
    pytest.param(
        lambda: Study(
            problemOf(),
            maximize(),
            seed=2**100 + 5,
            runtime={"dtype": "float32"},
            parameterization_check={"constraint_tolerance": 1e-4},
        ),
        id="a seed of any size and every setting",
    ),
    pytest.param(lambda: constrainedStudy(), id="every kind of parameter"),
]


class TestToConfig:
    def test_it_has_the_keys_of_a_study_configuration_in_order(self) -> None:
        assert list(Study(problemOf(), maximize()).toConfig()) == KEYS

    def test_it_is_plain_json_data(self) -> None:
        config = constrainedStudy(seed=1).toConfig()

        assert json.loads(json.dumps(config)) == config

    def test_it_is_a_new_dictionary_each_time(self) -> None:
        study = Study(problemOf(), maximize(), seed=1)
        first = study.toConfig()
        first["goal"]["outcomes"]["y"] = "minimize"
        first["policy"]["design"]["n_points"] = 1000
        first["problem"]["outcomes"].clear()
        del first["seed"]

        assert study.toConfig() == Study(problemOf(), maximize(), seed=1).toConfig()
        assert study.toConfig()["goal"]["outcomes"] == {"y": "maximize"}

    def test_it_is_the_study_configuration_schema_resolved(self) -> None:
        study = Study(problemOf(), maximize(), policy=RANDOM, seed=4)

        parsed = validateConfig(StudyConfig, study.toConfig())

        assert toResolvedConfig(parsed) == study.toConfig()
        assert toResolvedConfig(parsed.problem) == toResolvedConfig(study.problem)
        assert parsed.goal == study.goal.config
        assert parsed.seed == 4

    def test_the_problem_and_the_goal_are_written_out(self) -> None:
        config = Study(problemOf(), maximize()).toConfig()

        assert config["problem"]["outcomes"] == [
            {"name": "y", "type": "continuous", "description": None}
        ]
        assert config["problem"]["search_space"]["parameters"][0]["name"] == "x"
        assert config["goal"]["type"] == "optimize_v1"
        assert config["goal"]["outcomes"] == {"y": "maximize"}

    def test_the_settings_are_written_with_every_default(self) -> None:
        config = Study(problemOf(), maximize()).toConfig()

        assert config["runtime"] == toResolvedConfig(RuntimeConfig())
        assert config["parameterization_check"] == toResolvedConfig(
            ParameterizationCheckConfig()
        )

    def test_the_settings_that_were_given_are_written(self) -> None:
        study = Study(
            problemOf(),
            maximize(),
            runtime=RuntimeConfig(dtype="float32"),
            parameterization_check={"grid_tolerance": 1e-5},
        )

        config = study.toConfig()

        assert config["runtime"]["dtype"] == "float32"
        assert config["parameterization_check"]["grid_tolerance"] == 1e-5

    def test_a_seed_that_was_given_is_written(self) -> None:
        assert Study(problemOf(), maximize(), seed=7).toConfig()["seed"] == 7

    def test_a_seed_that_was_drawn_is_written_as_a_number(self) -> None:
        study = Study(problemOf(), maximize())

        config = study.toConfig()

        assert type(config["seed"]) is int
        assert config["seed"] == study.seed
        assert config["seed"] >= 0

    def test_the_policy_is_the_one_that_runs_when_the_caller_gave_none(self) -> None:
        study = Study(problemOf(), maximize())

        config = study.toConfig()

        assert config["policy"] == study.resolvedPolicyConfig()
        assert config["policy"]["type"] == "composed_v1"
        assert config["policy"]["acquisition"]["type"] == "qlog_nei_v1"

    def test_the_policy_that_was_given_is_written_with_every_default_and_nested_component(
        self,
    ) -> None:
        minimal = {
            "type": "composed_v1",
            "design": {"type": "sobol_v1", "n_points": 4},
            "surrogate": {"type": "single_task_gp_v1"},
            "acquisition": {"type": "qlog_nei_v1"},
            "acquisition_optimizer": {"type": "botorch_mixed_v1"},
        }
        study = Study(problemOf(), maximize(), policy=minimal)

        policy = study.toConfig()["policy"]

        assert policy == study.resolvedPolicyConfig()
        assert {"type", "n_points", "scramble"} <= set(policy["design"])
        assert policy["surrogate"]["kernel"]["type"] == "botorch_default_v1"
        assert policy["surrogate"]["likelihood"]["type"] == "gaussian_v1"
        assert policy["surrogate"]["outcome_transform"][0]["type"] == "standardize_v1"
        assert policy["surrogate"]["fitter"]["type"] == "map_v1"
        assert "num_restarts" in policy["acquisition_optimizer"]

    def test_it_does_not_say_which_recipe_produced_the_policy(self) -> None:
        text = json.dumps(
            Study(problemOf(*continuous("y", "z")), maximize("y", "z")).toConfig()
        )

        assert "recipe_position" not in text
        assert "origin" not in text

    def test_the_trials_are_not_configuration(self) -> None:
        study = Study(problemOf(), maximize(), policy=RANDOM, seed=1)
        before = study.toConfig()

        study.attach({"x": 0.25}, {"y": 1.0})
        study.attach({"x": 0.5}, reason="the furnace tripped")

        assert study.toConfig() == before
        assert "trial" not in json.dumps(before)

    def test_it_reads_the_study_and_changes_nothing(self) -> None:
        study = Study(problemOf(), maximize(), seed=1)
        version = study.history_version

        study.toConfig()

        assert study.history_version == version
        assert study.trials() == ()
        assert study.seed == 1


class TestFromConfig:
    def test_a_study_is_built_from_a_mapping(self) -> None:
        config = Study(problemOf(), maximize(), policy=RANDOM, seed=9).toConfig()

        study = Study.fromConfig(config)

        assert isinstance(study, Study)
        assert toResolvedConfig(study.problem) == config["problem"]
        assert study.goal.config == OptimizeGoalConfig(outcomes={"y": "maximize"})
        assert study.seed == 9
        assert study.resolvedPolicyConfig() == config["policy"]

    def test_a_study_is_built_from_a_validated_configuration(self) -> None:
        data = Study(problemOf(), maximize(), policy=RANDOM, seed=9).toConfig()
        parsed = validateConfig(StudyConfig, data)

        study = Study.fromConfig(parsed)

        assert study.toConfig() == data

    def test_the_history_is_empty(self) -> None:
        source = Study(problemOf(), maximize(), policy=RANDOM, seed=1)
        source.attach({"x": 0.25}, {"y": 1.0})

        study = Study.fromConfig(source.toConfig())

        assert study.trials() == ()
        assert study.history_version == 0

    def test_the_goal_is_built_from_its_configuration(self) -> None:
        study = Study.fromConfig(Study(problemOf(), levelSet("y", 0.25)).toConfig())

        assert type(study.goal).__name__ == "LevelSetGoal"
        assert study.goal.config.level == 0.25  # type: ignore[attr-defined]

    def test_the_runtime_and_the_check_settings_reach_the_study(self) -> None:
        source = Study(
            problemOf(),
            maximize(),
            runtime={"dtype": "float32"},
            parameterization_check={"constraint_tolerance": 1e-4},
        )

        study = Study.fromConfig(source.toConfig())

        assert study.runtime.dtype == "float32"
        assert study.parameterization_check.constraint_tolerance == 1e-4

    def test_a_given_seed_is_the_seed_of_the_study(self) -> None:
        data = {**Study(problemOf(), maximize()).toConfig(), "seed": 2**100 + 5}

        assert Study.fromConfig(data).seed == 2**100 + 5

    def test_without_a_seed_one_is_drawn_and_each_study_draws_its_own(self) -> None:
        data = Study(problemOf(), maximize()).toConfig()
        data["seed"] = None

        first, second = Study.fromConfig(data), Study.fromConfig(data)

        assert isinstance(first.seed, int)
        assert first.seed != second.seed
        assert first.toConfig()["seed"] == first.seed

    def test_without_a_policy_the_first_compatible_recipe_is_taken_and_recorded(self) -> None:
        data = Study(problemOf(*continuous("y", "z")), maximize("y", "z")).toConfig()
        data["policy"] = None

        study = Study.fromConfig(data)

        assert study.recipe_position == 1
        assert study.resolvedPolicyConfig()["acquisition"]["type"] == "qlog_nehvi_v1"

    def test_with_the_policy_left_out_it_is_the_same(self) -> None:
        data = Study(problemOf(), maximize(), seed=1).toConfig()
        del data["policy"]

        study = Study.fromConfig(data)

        assert study.recipe_position == 0

    def test_a_policy_that_is_given_is_kept_and_no_recipe_takes_over(self) -> None:
        data = Study(problemOf(), maximize(), seed=1).toConfig()
        data["policy"] = RANDOM

        study = Study.fromConfig(data)

        assert study.recipe_position is None
        assert study.resolvedPolicyConfig()["type"] == "random_policy_v1"

    def test_the_mapping_is_not_modified(self) -> None:
        data = constrainedStudy(seed=1).toConfig()
        before = copy.deepcopy(data)

        Study.fromConfig(data)

        assert data == before

    def test_a_subclass_builds_itself(self) -> None:
        class MyStudy(Study):
            """A study that is a subclass."""

        study = MyStudy.fromConfig(Study(problemOf(), maximize()).toConfig())

        assert type(study) is MyStudy

    def test_a_policy_that_does_not_fit_the_problem_is_refused_and_no_recipe_takes_over(
        self,
    ) -> None:
        data = Study(problemOf(categorical=True), maximize()).toConfig()
        data["policy"] = composed(acquisition_optimizer={"type": "botorch_relaxed_v1"})

        with pytest.raises(CompatibilityError) as raised:
            Study.fromConfig(data)

        assert "space:categorical" in raised.value.message

    def test_a_goal_that_does_not_fit_the_problem_is_refused(self) -> None:
        data = Study(problemOf(), maximize()).toConfig()
        data["goal"] = {"type": "optimize_v1", "outcomes": {"missing": "maximize"}}

        with pytest.raises(ConfigError, match="missing"):
            Study.fromConfig(data)

    @pytest.mark.parametrize("bad", [None, "study.yaml", 3, [("problem", {})]])
    def test_what_is_not_a_mapping_or_a_configuration_is_refused(self, bad: object) -> None:
        with pytest.raises(ConfigError):
            Study.fromConfig(bad)  # type: ignore[arg-type]

    def test_an_unknown_field_is_refused_and_named(self) -> None:
        # `analyses` and `stopping` were the unknown fields of this test until P7-11 gave them
        # a place in the study, and `name` until P8-07. The history is not configuration.
        data = {**Study(problemOf(), maximize()).toConfig(), "history": []}

        with pytest.raises(ConfigError) as raised:
            Study.fromConfig(data)

        assert raised.value.field_path == "history"
        assert "Unknown field" in str(raised.value)
        assert "the study configuration" in str(raised.value)

    def test_a_missing_goal_is_refused_and_named(self) -> None:
        data = Study(problemOf(), maximize()).toConfig()
        del data["goal"]

        with pytest.raises(ConfigError) as raised:
            Study.fromConfig(data)

        assert raised.value.field_path == "goal"

    def test_a_mistake_in_a_nested_component_is_named_with_its_path(self) -> None:
        data = Study(problemOf(), maximize()).toConfig()
        data["policy"] = {
            "type": "random_policy_v1",
            "design": {"type": "sobol_v1", "n_points": 0},
        }

        with pytest.raises(ConfigError) as raised:
            Study.fromConfig(data)

        assert raised.value.field_path == "policy.design.n_points"

    def test_a_seed_that_is_not_allowed_is_refused_and_named(self) -> None:
        data = {**Study(problemOf(), maximize()).toConfig(), "seed": -1}

        with pytest.raises(ConfigError) as raised:
            Study.fromConfig(data)

        assert raised.value.field_path == "seed"


class TestTheRoundTrip:
    @pytest.mark.parametrize("build", CASES)
    def test_toConfig_then_fromConfig_then_toConfig_is_a_fixed_point(self, build: Any) -> None:
        study = build()

        rebuilt = fixedPoint(study)

        assert toResolvedConfig(rebuilt.problem) == toResolvedConfig(study.problem)
        assert rebuilt.goal.config == study.goal.config
        assert rebuilt.seed == study.seed
        assert rebuilt.runtime == study.runtime
        assert rebuilt.parameterization_check == study.parameterization_check
        assert rebuilt.resolvedPolicyConfig() == study.resolvedPolicyConfig()
        assert type(rebuilt.policy) is type(study.policy)
        assert type(rebuilt.goal) is type(study.goal)

    @pytest.mark.parametrize("build", CASES)
    def test_the_configuration_survives_json_text(self, build: Any) -> None:
        first = build().toConfig()

        text = dumpConfig(first, "json")
        again = Study.fromConfig(parseConfig(text, "json")).toConfig()

        assert again == first

    @pytest.mark.parametrize("build", CASES)
    def test_the_configuration_survives_yaml_text(self, build: Any) -> None:
        first = build().toConfig()

        text = dumpConfig(first, "yaml")
        again = Study.fromConfig(parseConfig(text, "yaml")).toConfig()

        assert again == first

    def test_a_recipe_chosen_policy_becomes_a_given_one_with_the_same_content(self) -> None:
        source = Study(problemOf(*continuous("y", "z")), maximize("y", "z"))

        rebuilt = Study.fromConfig(source.toConfig())

        assert source.recipe_position == 1
        assert rebuilt.recipe_position is None
        assert rebuilt.resolvedPolicyConfig() == source.resolvedPolicyConfig()


class TestFromFiles:
    def test_a_json_file_written_from_a_study_builds_an_equal_study(
        self, tmp_path: Path
    ) -> None:
        source = constrainedStudy(seed=12)
        path = tmp_path / "study.json"

        writeConfig(path, source.toConfig())
        study = Study.fromConfig(readConfig(path))

        assert study.toConfig() == source.toConfig()

    def test_a_yaml_file_written_from_a_study_builds_an_equal_study(
        self, tmp_path: Path
    ) -> None:
        source = constrainedStudy(seed=12)
        path = tmp_path / "study.yaml"

        writeConfig(path, source.toConfig())
        study = Study.fromConfig(readConfig(path))

        assert study.toConfig() == source.toConfig()

    @pytest.mark.parametrize("name", ["study.yaml", "study.yml", "study.json"])
    def test_a_handwritten_file_builds_a_study(self, tmp_path: Path, name: str) -> None:
        path = tmp_path / name
        if name.endswith(".json"):
            path.write_text(json.dumps(parseConfig(YAML_STUDY, "yaml")), encoding="utf-8")
        else:
            path.write_text(YAML_STUDY, encoding="utf-8")

        study = Study.fromConfig(readConfig(path))

        assert [p.name for p in study.problem.search_space.parameters] == [
            "temperature",
            "catalyst",
        ]
        assert study.goal.config == OptimizeGoalConfig(outcomes={"yield": "maximize"})
        assert study.seed == 7
        assert study.trials() == ()

    def test_a_handwritten_file_gets_the_recipe_of_its_goal(self, tmp_path: Path) -> None:
        path = tmp_path / "study.yaml"
        path.write_text(YAML_STUDY, encoding="utf-8")

        study = Study.fromConfig(readConfig(path))

        assert study.recipe_position == 0
        assert study.resolvedPolicyConfig()["type"] == "composed_v1"
        assert study.describe()["policy"]["origin"] == "recipe"

    def test_a_handwritten_file_that_gives_a_policy_keeps_it(self, tmp_path: Path) -> None:
        path = tmp_path / "study.yaml"
        path.write_text(
            YAML_STUDY
            + "policy:\n"
            + "  type: random_policy_v1\n"
            + "  design: {type: sobol_v1, n_points: 4}\n",
            encoding="utf-8",
        )

        study = Study.fromConfig(readConfig(path))

        assert study.recipe_position is None
        assert study.describe()["policy"]["origin"] == "given"

    def test_a_file_with_a_mistake_names_the_field(self, tmp_path: Path) -> None:
        path = tmp_path / "study.yaml"
        path.write_text(YAML_STUDY.replace("optimize_v1", "optimise_v1"), encoding="utf-8")

        with pytest.raises(ConfigError) as raised:
            Study.fromConfig(readConfig(path))

        assert raised.value.field_path == "goal.type"
        assert "optimize_v1" in str(raised.value)

    def test_the_file_a_study_wrote_is_a_study_configuration(self, tmp_path: Path) -> None:
        path = tmp_path / "study.yaml"
        writeConfig(path, Study(problemOf(), maximize(), seed=3).toConfig())

        parsed = validateConfig(StudyConfig, readConfig(path))

        assert parsed.seed == 3
        assert list(readConfig(path)) == KEYS


class TestDescribe:
    def test_it_has_the_four_parts_in_order(self) -> None:
        description = Study(problemOf(), maximize()).describe()

        assert list(description) == ["goal", "policy", "components", "capabilities"]
        assert list(description["goal"]) == ["type", "description", "config"]
        assert list(description["policy"]) == [
            "type",
            "description",
            "origin",
            "recipe_position",
            "config",
        ]

    def test_it_is_plain_json_data(self) -> None:
        description = constrainedStudy(seed=1).describe()

        assert json.loads(json.dumps(description)) == description

    def test_it_is_a_new_dictionary_each_time(self) -> None:
        study = Study(problemOf(), maximize())
        first = study.describe()
        first["policy"]["config"]["acquisition"]["type"] = "tampered"
        first["components"].clear()
        first["capabilities"]["participants"].clear()

        again = study.describe()

        assert again["policy"]["config"]["acquisition"]["type"] == "qlog_nei_v1"
        assert again["components"]
        assert again["capabilities"]["participants"]

    def test_the_goal_is_named_with_its_description_and_its_resolved_configuration(
        self,
    ) -> None:
        study = Study(problemOf(), maximize())

        goal = study.describe()["goal"]

        assert goal["type"] == "optimize_v1"
        assert goal["description"] == (
            "Optimize one or several outcomes, each with a direction."
        )
        assert goal["config"] == toResolvedConfig(study.goal.config)
        assert goal["config"]["outcomes"] == {"y": "maximize"}

    @pytest.mark.parametrize(
        ("problem", "goal", "position", "acquisition"),
        [
            pytest.param(problemOf(), maximize(), 0, "qlog_nei_v1", id="optimize"),
            pytest.param(
                problemOf(*continuous("y", "z")),
                maximize("y", "z"),
                1,
                "qlog_nehvi_v1",
                id="two objectives, the second recipe",
            ),
            pytest.param(problemOf(), levelSet(), 0, "straddle_v1", id="level set"),
            pytest.param(
                problemOf(BINARY), levelSet("phase"), 1, "straddle_v1", id="binary level set"
            ),
            pytest.param(
                problemOf(), explore(), 0, "neg_integrated_variance_v1", id="explore"
            ),
        ],
    )
    def test_a_recipe_that_was_chosen_is_named_with_its_position(
        self, problem: Problem, goal: AbstractGoal[Any], position: int, acquisition: str
    ) -> None:
        study = Study(problem, goal)

        policy = study.describe()["policy"]

        assert policy["origin"] == "recipe"
        assert policy["recipe_position"] == position == study.recipe_position
        assert policy["type"] == "composed_v1"
        assert policy["config"] == study.resolvedPolicyConfig()
        assert policy["config"]["acquisition"]["type"] == acquisition

    def test_a_policy_that_was_given_says_so_and_names_no_recipe(self) -> None:
        policy = Study(problemOf(), maximize(), policy=RANDOM).describe()["policy"]

        assert policy["origin"] == "given"
        assert policy["recipe_position"] is None
        assert policy["type"] == "random_policy_v1"
        assert policy["description"]

    def test_a_skipped_recipe_shows_in_the_position_and_the_recipes_are_not_asked_again(
        self,
    ) -> None:
        skipped = composed(acquisition_optimizer={"type": "botorch_relaxed_v1"})
        goal = ProposingGoal([skipped, composed()])
        study = Study(problemOf(categorical=True), goal)
        asked = goal.asked

        description = study.describe()

        assert description["policy"]["recipe_position"] == 1
        assert description["policy"]["origin"] == "recipe"
        assert goal.asked == asked == 1

    def test_the_policy_is_the_one_that_runs_and_not_a_later_recipe(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = Study(problemOf(), maximize())
        before = study.describe()
        monkeypatch.setattr(
            OptimizeGoal,
            "recipes",
            lambda self, problem: [composed(acquisition={"type": "ucb_v1"})],
        )

        assert study.describe() == before

    def test_the_components_are_the_nested_ones_parent_before_child(self) -> None:
        components = Study(problemOf(), maximize()).describe()["components"]

        assert [(c["kind"], c["type"]) for c in components] == [
            ("design", "sobol_v1"),
            ("surrogate", "single_task_gp_v1"),
            ("kernel", "botorch_default_v1"),
            ("likelihood", "gaussian_v1"),
            ("outcome_transform", "standardize_v1"),
            ("fitter", "map_v1"),
            ("acquisition", "qlog_nei_v1"),
            ("acquisition_optimizer", "botorch_mixed_v1"),
        ]

    def test_each_component_has_its_description_and_its_tags_from_the_registry(self) -> None:
        from planexs.core.KindTable import KindTable

        table = KindTable.default()
        components = Study(problemOf(), maximize()).describe()["components"]

        for component in components:
            entry = table.registry(component["kind"]).lookup(component["type"])
            assert list(component) == ["kind", "type", "description", "needs", "supports"]
            assert component["description"] == entry.description
            assert component["needs"] == sorted(entry.needs)
            assert component["supports"] == sorted(entry.supports)
        acquisition = next(c for c in components if c["kind"] == "acquisition")
        assert "goal:optimize" in acquisition["needs"]
        assert "posterior:gaussian" in acquisition["needs"]

    def test_an_opaque_policy_has_the_components_it_nests_and_no_more(self) -> None:
        components = Study(problemOf(), maximize(), policy=RANDOM).describe()["components"]

        assert [(c["kind"], c["type"]) for c in components] == [("design", "sobol_v1")]

    def test_the_capabilities_are_those_of_the_participants_of_the_check(self) -> None:
        description = Study(problemOf(), maximize()).describe()

        labels = [p["label"] for p in description["capabilities"]["participants"]]

        assert labels == [
            "problem",
            "goal 'optimize_v1'",
            "policy 'composed_v1'",
            "design 'sobol_v1'",
            "surrogate 'single_task_gp_v1'",
            "kernel 'botorch_default_v1'",
            "likelihood 'gaussian_v1'",
            "outcome_transform 'standardize_v1'",
            "fitter 'map_v1'",
            "acquisition 'qlog_nei_v1'",
            "acquisition_optimizer 'botorch_mixed_v1'",
        ]

    @pytest.mark.parametrize("build", CASES)
    def test_a_study_that_was_built_has_no_unmet_need(self, build: Any) -> None:
        assert build().describe()["capabilities"]["unmet"] == []

    def test_the_report_says_who_needs_a_tag_and_who_supports_it(self) -> None:
        capabilities = Study(problemOf(), maximize()).describe()["capabilities"]

        rows = {row["tag"]: row for row in capabilities["needs"]}

        assert rows["goal:optimize"]["needed_by"] == ["acquisition 'qlog_nei_v1'"]
        assert rows["goal:optimize"]["supported_by"] == ["goal 'optimize_v1'"]
        assert rows["goal:optimize"]["description"]
        assert rows["posterior:gaussian"]["supported_by"] == ["surrogate 'single_task_gp_v1'"]

    def test_the_problem_is_a_participant_and_its_needs_are_met_by_the_components(
        self,
    ) -> None:
        capabilities = Study(problemOf(categorical=True), maximize()).describe()[
            "capabilities"
        ]

        rows = {row["tag"]: row for row in capabilities["needs"]}

        assert rows["space:categorical"]["needed_by"] == ["problem"]
        assert rows["space:categorical"]["supported_by"] == [
            "acquisition_optimizer 'botorch_mixed_v1'"
        ]
        assert rows["outcome_kind:continuous"]["needed_by"] == ["problem"]

    def test_the_report_agrees_with_the_check_that_the_study_passed(self) -> None:
        study = constrainedStudy()

        capabilities = study.describe()["capabilities"]
        needed = {row["tag"] for row in capabilities["needs"]}
        supported = {tag for p in capabilities["participants"] for tag in p["supports"]}

        assert needed <= supported
        assert "constraints:linear" in needed
        assert "space:conditional" in needed

    def test_it_reads_the_study_and_changes_nothing(self) -> None:
        study = Study(problemOf(), maximize(), seed=1)
        configuration = study.toConfig()
        version = study.history_version

        study.describe()

        assert study.toConfig() == configuration
        assert study.history_version == version
        assert study.trials() == ()

    def test_the_description_of_a_rebuilt_study_says_its_policy_was_given(self) -> None:
        source = Study(problemOf(), maximize(), seed=1)

        rebuilt = Study.fromConfig(source.toConfig())

        assert source.describe()["policy"]["origin"] == "recipe"
        assert rebuilt.describe()["policy"]["origin"] == "given"
        assert rebuilt.describe()["policy"]["config"] == source.describe()["policy"]["config"]

    def test_it_reads_well_as_yaml(self) -> None:
        text = dumpConfig(Study(problemOf(), maximize(), seed=1).describe(), "yaml")

        assert "origin: recipe" in text
        assert "recipe_position: 0" in text
        assert "type: optimize_v1" in text
        assert "unmet: []" in text
        assert parseConfig(text, "yaml") == Study(problemOf(), maximize(), seed=1).describe()


class TestTheConfigurationIsAStudy:
    """The two directions of the same document (specification 5.12)."""

    def test_the_configuration_of_a_study_is_a_complete_study_configuration(self) -> None:
        config = constrainedStudy(seed=1).toConfig()

        assert set(config) == set(StudyConfig.model_fields)

    def test_what_a_person_writes_and_what_a_study_writes_build_equal_studies(self) -> None:
        written = parseConfig(YAML_STUDY, "yaml")
        first = Study.fromConfig(written)

        second = Study.fromConfig(first.toConfig())

        assert second.toConfig() == first.toConfig()
        assert second.describe()["policy"]["config"] == first.describe()["policy"]["config"]
