"""Unit tests for `StudyConfig`, the configuration of a whole study (roadmap task P6-15,
specification 5.12, FR18, FR26).

What is tested: the fields and their defaults; that the goal and the policy are components,
selected by their registered `type` and validated to any depth with the path of a mistake; the
seed, the runtime and the check settings; that an unknown field is refused (the analyses and
the stopping criteria, which had no place before roadmap task P7-11, are fields now and are
tested in `test_study_config_components.py`); that a mapping, JSON text and YAML
text have the same meaning; that a resolved configuration validates back to an equal one; and
that a process which imports nothing but this module can read a goal and a policy by name.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from typing import Any

import pytest
from pydantic import ValidationError

from planexs.config.StudyConfig import StudyConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.configFiles import dumpConfig, parseConfig
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.policies.ComposedPolicyConfig import ComposedPolicyConfig
from planexs.policies.RandomPolicyConfig import RandomPolicyConfig

MINIMAL: dict[str, Any] = {
    "problem": {
        "search_space": {"parameters": [{"type": "range", "name": "x", "bounds": [0.0, 1.0]}]},
        "outcomes": [{"name": "y", "type": "continuous"}],
    },
    "goal": {"type": "optimize_v1", "outcomes": {"y": "maximize"}},
}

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


def read(**changes: Any) -> StudyConfig:
    """The minimal configuration with the given top-level fields replaced, validated."""
    data = copy.deepcopy(MINIMAL)
    data.update(changes)
    return validateConfig(StudyConfig, data, label="the study configuration")


def refused(**changes: Any) -> ConfigError:
    """The error that the minimal configuration with the given fields replaced gives."""
    data = copy.deepcopy(MINIMAL)
    data.update(changes)
    with pytest.raises(ConfigError) as caught:
        validateConfig(StudyConfig, data, label="the study configuration")
    return caught.value


class TestTheFields:
    def test_the_fields_are_those_of_a_study_in_this_order(self) -> None:
        assert list(StudyConfig.model_fields) == KEYS

    def test_only_the_problem_and_the_goal_are_required(self) -> None:
        required = [name for name, f in StudyConfig.model_fields.items() if f.is_required()]
        assert required == ["problem", "goal"]

    def test_every_field_says_what_it_is_for(self) -> None:
        for name, field in StudyConfig.model_fields.items():
            assert field.description, f"{name} has no description"
            assert len(field.description) > 40, f"{name} says too little"

    def test_the_defaults_are_the_defaults_of_the_settings_schemas(self) -> None:
        config = read()
        assert config.policy is None
        assert config.seed is None
        assert config.runtime == RuntimeConfig()
        assert config.parameterization_check == ParameterizationCheckConfig()

    def test_the_minimal_configuration_has_a_validated_goal(self) -> None:
        config = read()
        assert isinstance(config.goal, OptimizeGoalConfig)
        assert config.goal.outcomes == {"y": "maximize"}

    def test_the_problem_is_a_validated_problem(self) -> None:
        config = read()
        assert [outcome.name for outcome in config.problem.outcomes] == ["y"]
        assert [p.name for p in config.problem.search_space.parameters] == ["x"]

    def test_the_configuration_cannot_be_changed(self) -> None:
        config = read()
        with pytest.raises(ValidationError):
            config.seed = 3  # type: ignore[misc]

    def test_a_null_policy_and_a_missing_one_mean_the_same(self) -> None:
        assert read(policy=None) == read()
        assert read(seed=None) == read()


class TestTheGoalAndThePolicy:
    def test_a_goal_is_selected_by_its_registered_type(self) -> None:
        for goal in (
            {"type": "level_set_v1", "outcome": "y", "level": 0.5},
            {"type": "explore_v1"},
        ):
            assert read(goal=goal).goal.type == goal["type"]

    def test_the_default_of_a_goal_is_written_when_it_is_resolved(self) -> None:
        dumped = toResolvedConfig(read(goal={"type": "explore_v1"}))
        assert dumped["goal"]["type"] == "explore_v1"
        assert len(dumped["goal"]) > 1

    def test_a_goal_is_required(self) -> None:
        data = copy.deepcopy(MINIMAL)
        del data["goal"]
        with pytest.raises(ConfigError) as caught:
            validateConfig(StudyConfig, data, label="the study configuration")
        assert caught.value.field_path == "goal"

    def test_a_goal_that_is_not_registered_gives_the_names_that_are(self) -> None:
        error = refused(goal={"type": "optimise_v1"})
        assert error.field_path == "goal.type"
        for name in ("explore_v1", "level_set_v1", "optimize_v1"):
            assert name in str(error)

    def test_a_goal_without_a_type_is_refused(self) -> None:
        error = refused(goal={"outcomes": {"y": "maximize"}})
        assert error.field_path == "goal.type"
        assert "no 'type' field" in str(error)

    def test_a_goal_that_is_not_a_mapping_is_refused(self) -> None:
        error = refused(goal=None)
        assert error.field_path == "goal"
        assert "must be a mapping" in str(error)

    def test_an_unknown_field_of_the_goal_is_refused_with_its_path(self) -> None:
        assert refused(goal={**MINIMAL["goal"], "bogus": 1}).field_path == "goal.bogus"

    def test_a_policy_is_selected_by_its_registered_type(self) -> None:
        config = read(policy=RANDOM)
        assert isinstance(config.policy, RandomPolicyConfig)
        assert config.policy.design.type == "sobol_v1"

    def test_a_composed_policy_resolves_its_nested_components(self) -> None:
        policy = {
            "type": "composed_v1",
            "design": {"type": "sobol_v1", "n_points": 8},
            "surrogate": {"type": "single_task_gp_v1"},
            "acquisition": {"type": "qlog_nei_v1"},
            "acquisition_optimizer": {"type": "botorch_mixed_v1"},
        }
        config = read(policy=policy)
        assert isinstance(config.policy, ComposedPolicyConfig)
        assert config.policy.surrogate.type == "single_task_gp_v1"
        assert config.policy.design.n_points == 8

    def test_a_policy_that_is_not_registered_gives_the_names_that_are(self) -> None:
        error = refused(policy={"type": "composed_v2"})
        assert error.field_path == "policy.type"
        assert "composed_v1" in str(error)
        assert "random_policy_v1" in str(error)

    def test_a_mistake_in_a_nested_component_has_its_full_path(self) -> None:
        error = refused(
            policy={"type": "random_policy_v1", "design": {"type": "sobol_v1", "n_points": -3}}
        )
        assert error.field_path == "policy.design.n_points"
        assert "policy.design.n_points" in str(error)

    def test_a_nested_component_that_is_not_registered_has_its_full_path(self) -> None:
        error = refused(policy={"type": "random_policy_v1", "design": {"type": "halton_v9"}})
        assert error.field_path == "policy.design.type"
        assert "sobol_v1" in str(error)

    def test_several_mistakes_are_reported_together(self) -> None:
        error = refused(seed=-1, runtime={"dtype": "float7"})
        message = str(error)
        assert "seed" in message
        assert "runtime.dtype" in message

    def test_the_policy_may_be_given_as_an_already_validated_configuration(self) -> None:
        validated = read(policy=RANDOM).policy
        assert read(policy=validated) == read(policy=RANDOM)


class TestTheSeed:
    @pytest.mark.parametrize("seed", [0, 1, 7, 2**64, 2**127 + 12345])
    def test_a_non_negative_integer_of_any_size_is_kept_exactly(self, seed: int) -> None:
        assert read(seed=seed).seed == seed

    @pytest.mark.parametrize("seed", [-1, 1.5, 2.0, "3", True, False, [1], {}])
    def test_anything_else_is_refused_with_the_field(self, seed: object) -> None:
        assert refused(seed=seed).field_path == "seed"

    def test_a_large_seed_survives_json_text(self) -> None:
        seed = 2**127 + 12345
        text = json.dumps({**MINIMAL, "seed": seed})
        parsed = parseConfig(text, "json")
        assert read(**{k: v for k, v in parsed.items() if k not in MINIMAL}).seed == seed


class TestTheSettings:
    def test_runtime_settings_are_read_into_the_runtime_schema(self) -> None:
        config = read(runtime={"dtype": "float32"})
        assert isinstance(config.runtime, RuntimeConfig)
        assert config.runtime.dtype == "float32"

    def test_the_parameterization_check_is_read_into_its_schema(self) -> None:
        config = read(parameterization_check={"constraint_tolerance": 1e-4})
        assert isinstance(config.parameterization_check, ParameterizationCheckConfig)
        assert config.parameterization_check.constraint_tolerance == 1e-4

    def test_a_bad_runtime_value_names_its_field(self) -> None:
        assert refused(runtime={"dtype": "float7"}).field_path == "runtime.dtype"

    def test_a_bad_check_value_names_its_field(self) -> None:
        error = refused(parameterization_check={"constraint_tolerance": -1})
        assert error.field_path == "parameterization_check.constraint_tolerance"

    def test_an_unknown_runtime_setting_is_refused(self) -> None:
        assert refused(runtime={"precision": "high"}).field_path == "runtime.precision"


class TestUnknownFields:
    @pytest.mark.parametrize(
        "field",
        ["recipe", "history", "optimizer", "polcy", "analysis", "stop", "format_version"],
    )
    def test_an_unknown_top_level_field_is_refused_and_the_known_ones_are_listed(
        self, field: str
    ) -> None:
        error = refused(**{field: {}})
        assert error.field_path == field
        assert "Unknown field" in str(error)
        for known in KEYS:
            assert known in str(error)

    def test_a_missing_problem_is_refused(self) -> None:
        data = copy.deepcopy(MINIMAL)
        del data["problem"]
        with pytest.raises(ConfigError) as caught:
            validateConfig(StudyConfig, data, label="the study configuration")
        assert caught.value.field_path == "problem"

    def test_an_empty_mapping_is_refused_for_the_two_required_fields(self) -> None:
        with pytest.raises(ConfigError) as caught:
            validateConfig(StudyConfig, {}, label="the study configuration")
        assert "problem" in str(caught.value)
        assert "goal" in str(caught.value)

    def test_something_that_is_not_a_mapping_is_refused(self) -> None:
        with pytest.raises(ConfigError):
            validateConfig(StudyConfig, ["problem"], label="the study configuration")  # type: ignore[arg-type]

    def test_a_problem_that_the_domain_refuses_is_refused(self) -> None:
        error = refused(problem={"search_space": {"parameters": []}, "outcomes": []})
        assert "at least one outcome" in str(error)

    def test_a_parameter_type_that_is_not_registered_is_refused(self) -> None:
        problem = copy.deepcopy(MINIMAL["problem"])
        problem["search_space"]["parameters"] = [{"type": "nope", "name": "x"}]
        error = refused(problem=problem)
        assert "Unknown parameter type 'nope'" in str(error)


FULL: dict[str, Any] = {
    **MINIMAL,
    "policy": RANDOM,
    "seed": 11,
    "runtime": {"dtype": "float32"},
    "parameterization_check": {"constraint_tolerance": 1e-4},
}


class TestTheSameMeaningInEveryForm:
    @pytest.mark.parametrize("file_format", ["json", "yaml"])
    def test_a_text_reads_as_the_mapping_it_was_written_from(self, file_format: Any) -> None:
        text = dumpConfig(FULL, file_format)
        parsed = parseConfig(text, file_format)
        assert validateConfig(StudyConfig, parsed) == validateConfig(StudyConfig, FULL)

    def test_json_and_yaml_give_equal_configurations(self) -> None:
        from_json = validateConfig(StudyConfig, parseConfig(dumpConfig(FULL, "json"), "json"))
        from_yaml = validateConfig(StudyConfig, parseConfig(dumpConfig(FULL, "yaml"), "yaml"))
        assert from_json == from_yaml

    def test_a_handwritten_yaml_reads_with_the_defaults_filled_in(self) -> None:
        text = (
            "problem:\n"
            "  search_space:\n"
            "    parameters:\n"
            "      - {type: range, name: x, bounds: [0.0, 1.0]}\n"
            "  outcomes:\n"
            "    - {name: y, type: continuous}\n"
            "goal:\n"
            "  type: optimize_v1\n"
            "  outcomes: {y: maximize}\n"
            "seed: 7\n"
        )
        config = validateConfig(StudyConfig, parseConfig(text, "yaml"))
        assert config.seed == 7
        assert config.policy is None
        assert config.runtime == RuntimeConfig()

    def test_a_key_written_twice_is_refused_before_it_is_validated(self) -> None:
        with pytest.raises(ConfigError):
            parseConfig("seed: 1\nseed: 2\n", "yaml")

    def test_a_resolved_configuration_validates_back_to_an_equal_one(self) -> None:
        config = validateConfig(StudyConfig, FULL)
        resolved = toResolvedConfig(config)
        assert validateConfig(StudyConfig, resolved) == config
        assert toResolvedConfig(validateConfig(StudyConfig, resolved)) == resolved

    def test_the_resolved_form_has_every_default_written(self) -> None:
        resolved = toResolvedConfig(read())
        assert list(resolved) == KEYS
        assert resolved["policy"] is None
        assert resolved["seed"] is None
        assert resolved["runtime"] == toResolvedConfig(RuntimeConfig())
        assert resolved["parameterization_check"] == toResolvedConfig(
            ParameterizationCheckConfig()
        )
        assert resolved["analyses"] is None
        assert resolved["stopping"] == []

    def test_the_resolved_form_is_json_compatible(self) -> None:
        resolved = toResolvedConfig(validateConfig(StudyConfig, FULL))
        assert json.loads(json.dumps(resolved)) == resolved

    def test_the_mapping_that_is_read_is_not_modified(self) -> None:
        data = copy.deepcopy(FULL)
        validateConfig(StudyConfig, data)
        assert data == FULL


class TestTheRegistriesAreFilled:
    CODE = (
        "from planexs.config.StudyConfig import StudyConfig\n"
        "from planexs.core.validateConfig import validateConfig\n"
        "data = {\n"
        "    'problem': {\n"
        "        'search_space': {'parameters': [\n"
        "            {'type': 'range', 'name': 'x', 'bounds': [0.0, 1.0]}]},\n"
        "        'outcomes': [{'name': 'y', 'type': 'continuous'}],\n"
        "    },\n"
        "    'goal': {'type': 'optimize_v1', 'outcomes': {'y': 'maximize'}},\n"
        "    'policy': {'type': 'random_policy_v1',\n"
        "               'design': {'type': 'sobol_v1', 'n_points': 4}},\n"
        "}\n"
        "config = validateConfig(StudyConfig, data)\n"
        "print(type(config.goal).__name__, type(config.policy).__name__)\n"
    )

    def test_a_process_that_imports_only_the_model_can_read_a_goal_and_a_policy(self) -> None:
        result = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", self.CODE],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.split() == ["OptimizeGoalConfig", "RandomPolicyConfig"]


class TestTheName:
    """A study may be named; a configuration without a name has none (roadmap task P8-07)."""

    def test_a_configuration_with_no_name_has_none(self) -> None:
        assert read().name is None

    def test_a_name_is_kept(self) -> None:
        assert read(name="yield-campaign-3").name == "yield-campaign-3"

    def test_a_null_name_is_a_study_with_none(self) -> None:
        assert read(name=None).name is None

    @pytest.mark.parametrize("bad", [3, 2.5, ["a"], {"a": 1}, True, b"name"])
    def test_a_name_that_is_not_a_string_is_refused_with_its_path(self, bad: object) -> None:
        assert refused(name=bad).field_path == "name"

    def test_the_resolved_configuration_writes_the_name_first_with_its_default(self) -> None:
        resolved = toResolvedConfig(read())
        assert next(iter(resolved)) == "name"
        assert resolved["name"] is None

    def test_the_field_is_described_with_its_default(self) -> None:
        field = StudyConfig.model_fields["name"]
        assert field.default is None
        assert field.description and "null" in field.description
