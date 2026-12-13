"""Unit tests for the `analyses` and `stopping` fields of `StudyConfig` (roadmap task P7-11,
specification 5.10, 5.12, FR18, FR28).

What is tested: the defaults of the two fields (the analyses are left to the goal, the criteria
are none); that each item is a component selected by its registered `type`, validated against
its own schema with the position of the item and the name of the field in the path of a
mistake; the resolved form that is written out; that a mapping, JSON text and YAML text mean
the same; and that a process which imports nothing but `StudyConfig` can read an analysis and a
criterion by name.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from typing import Any, ClassVar

import pytest

from planexs.analyses.BestObservedConfig import BestObservedConfig
from planexs.config.StudyConfig import StudyConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.configFiles import dumpConfig, parseConfig
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.stopping.MaxTrialsConfig import MaxTrialsConfig

MINIMAL: dict[str, Any] = {
    "problem": {
        "search_space": {"parameters": [{"type": "range", "name": "x", "bounds": [0.0, 1.0]}]},
        "outcomes": [{"name": "y", "type": "continuous"}],
    },
    "goal": {"type": "optimize_v1", "outcomes": {"y": "maximize"}},
}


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


class TestTheDefaults:
    def test_the_analyses_are_left_to_the_goal_which_is_null_and_not_an_empty_list(
        self,
    ) -> None:
        assert read().analyses is None

    def test_there_are_no_stopping_criteria(self) -> None:
        assert read().stopping == []

    def test_neither_field_is_required(self) -> None:
        required = [name for name, f in StudyConfig.model_fields.items() if f.is_required()]

        assert "analyses" not in required and "stopping" not in required

    def test_two_configurations_do_not_share_the_default_list(self) -> None:
        first, second = read(), read()

        first.stopping.append(MaxTrialsConfig(n_trials=3))

        assert second.stopping == []

    def test_every_field_is_described(self) -> None:
        for name in ("analyses", "stopping"):
            assert StudyConfig.model_fields[name].description


class TestEachItemIsAComponent:
    def test_an_analysis_is_read_into_its_own_configuration_class_with_its_defaults(
        self,
    ) -> None:
        config = read(analyses=[{"type": "best_observed_v1"}])

        assert config.analyses is not None
        (analysis,) = config.analyses
        assert isinstance(analysis, BestObservedConfig)
        assert analysis.respect_outcome_constraints is True

    def test_a_criterion_is_read_into_its_own_configuration_class(self) -> None:
        config = read(stopping=[{"type": "max_trials_v1", "n_trials": 40}])

        (criterion,) = config.stopping
        assert isinstance(criterion, MaxTrialsConfig)
        assert criterion.n_trials == 40

    def test_the_order_is_kept_and_a_type_can_be_listed_twice(self) -> None:
        config = read(
            stopping=[
                {"type": "max_trials_v1", "n_trials": 40},
                {"type": "max_trials_v1", "n_trials": 10},
            ]
        )

        assert [c.n_trials for c in config.stopping] == [40, 10]  # type: ignore[attr-defined]

    def test_a_validated_configuration_object_is_accepted_as_it_is(self) -> None:
        config = read(analyses=[BestObservedConfig(respect_outcome_constraints=False)])

        assert config.analyses is not None
        assert config.analyses[0].respect_outcome_constraints is False  # type: ignore[attr-defined]

    def test_an_empty_list_of_analyses_is_kept_apart_from_none(self) -> None:
        assert read(analyses=[]).analyses == []


class TestWhereAMistakeIs:
    def test_a_missing_budget_names_the_field_the_position_and_the_item(self) -> None:
        error = refused(
            stopping=[{"type": "max_trials_v1", "n_trials": 3}, {"type": "max_trials_v1"}]
        )

        assert error.field_path == "stopping[1].n_trials"

    def test_a_wrong_setting_of_an_analysis_names_it(self) -> None:
        error = refused(
            analyses=[
                {"type": "best_observed_v1"},
                {"type": "best_observed_v1", "respect_outcome_constraints": "yes"},
            ]
        )

        assert error.field_path == "analyses[1].respect_outcome_constraints"

    def test_an_unknown_type_lists_the_registered_names(self) -> None:
        error = refused(analyses=[{"type": "best_obseved_v1"}])

        assert error.field_path == "analyses[0].type"
        assert "best_observed_v1" in str(error)

    def test_an_unknown_field_of_a_criterion_is_refused(self) -> None:
        error = refused(stopping=[{"type": "max_trials_v1", "n_trials": 3, "budget": 3}])

        assert error.field_path == "stopping[0].budget"

    def test_a_criterion_where_an_analysis_belongs_is_not_found_in_the_analysis_registry(
        self,
    ) -> None:
        error = refused(analyses=[{"type": "max_trials_v1", "n_trials": 3}])

        assert error.field_path == "analyses[0].type"

    @pytest.mark.parametrize("field", ["analyses", "stopping"])
    @pytest.mark.parametrize("value", [{"type": "best_observed_v1"}, "best_observed_v1", 3])
    def test_something_that_is_not_a_list_is_refused_at_the_field(
        self, field: str, value: Any
    ) -> None:
        assert refused(**{field: value}).field_path == field


class TestTheResolvedForm:
    def test_every_default_of_every_item_is_written_out(self) -> None:
        resolved = toResolvedConfig(
            read(
                analyses=[{"type": "best_observed_v1"}],
                stopping=[{"type": "max_trials_v1", "n_trials": 5}],
            )
        )

        assert resolved["analyses"] == [
            {"type": "best_observed_v1", "respect_outcome_constraints": True}
        ]
        assert resolved["stopping"] == [{"type": "max_trials_v1", "n_trials": 5}]

    def test_none_and_an_empty_list_stay_apart_when_written(self) -> None:
        assert toResolvedConfig(read())["analyses"] is None
        assert toResolvedConfig(read(analyses=[]))["analyses"] == []

    def test_it_validates_back_to_an_equal_resolved_form(self) -> None:
        once = toResolvedConfig(
            read(
                analyses=[{"type": "best_posterior_mean_v1"}],
                stopping=[{"type": "max_trials_v1", "n_trials": 5}],
            )
        )

        assert toResolvedConfig(validateConfig(StudyConfig, once)) == once

    def test_it_is_json_compatible(self) -> None:
        resolved = toResolvedConfig(
            read(
                analyses=[{"type": "best_posterior_mean_v1"}],
                stopping=[{"type": "max_trials_v1", "n_trials": 5}],
            )
        )

        assert json.loads(json.dumps(resolved)) == resolved

    def test_the_mapping_that_is_read_is_not_modified(self) -> None:
        data = copy.deepcopy(MINIMAL)
        data["analyses"] = [{"type": "best_observed_v1"}]
        data["stopping"] = [{"type": "max_trials_v1", "n_trials": 5}]
        snapshot = copy.deepcopy(data)

        validateConfig(StudyConfig, data)

        assert data == snapshot


class TestTheSameMeaningInEveryForm:
    DATA: ClassVar[dict[str, Any]] = {
        **MINIMAL,
        "analyses": [{"type": "best_observed_v1", "respect_outcome_constraints": False}],
        "stopping": [{"type": "max_trials_v1", "n_trials": 12}],
    }

    @pytest.mark.parametrize("form", ["json", "yaml"])
    def test_text_means_what_the_mapping_means(self, form: str) -> None:
        text = dumpConfig(self.DATA, form)

        assert parseConfig(text, form) == self.DATA
        assert validateConfig(StudyConfig, parseConfig(text, form)) == validateConfig(
            StudyConfig, self.DATA
        )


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
        "    'analyses': [{'type': 'best_observed_v1'}],\n"
        "    'stopping': [{'type': 'max_trials_v1', 'n_trials': 3}],\n"
        "}\n"
        "config = validateConfig(StudyConfig, data)\n"
        "print(type(config.analyses[0]).__name__, type(config.stopping[0]).__name__)\n"
    )

    def test_a_process_that_imports_only_the_model_can_read_an_analysis_and_a_criterion(
        self,
    ) -> None:
        result = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", self.CODE],
            capture_output=True,
            text=True,
            check=False,
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.split() == ["BestObservedConfig", "MaxTrialsConfig"]
