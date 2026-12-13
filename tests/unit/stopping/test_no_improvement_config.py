"""Unit tests for `NoImprovementConfig` (roadmap task P7-09, specification 3.4, 5.12).

What is tested: the schema and the reasons written for it, which fields have a default and
which do not, what it accepts and refuses, and the round trips. The window, the relative amount
and the flag are policy values, so they are configuration and each has a description.
"""

from __future__ import annotations

import json

import pytest
import yaml
from pydantic import ValidationError

import planexs.stopping  # noqa: F401
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.stopping.NoImprovementConfig import NoImprovementConfig
from planexs.stopping.stoppingRegistry import stoppingRegistry


class TestTheSchema:
    def test_it_is_a_component_configuration_whose_every_field_is_described(self) -> None:
        assert issubclass(NoImprovementConfig, ComponentConfig)
        for name, field in NoImprovementConfig.model_fields.items():
            assert field.description, name

    def test_the_type_is_pinned_to_the_registered_name(self) -> None:
        assert NoImprovementConfig(window=1).type == "no_improvement_v1"
        with pytest.raises(ValidationError):
            NoImprovementConfig(type="no_improvement_v2", window=1)  # type: ignore[arg-type]

    def test_the_window_has_no_default_and_the_description_says_why(self) -> None:
        field = NoImprovementConfig.model_fields["window"]

        assert field.is_required()
        assert field.description is not None
        assert "It has no default" in field.description

    def test_the_description_of_the_window_says_what_counts_and_how_many_are_needed(
        self,
    ) -> None:
        description = NoImprovementConfig.model_fields["window"].description

        assert description is not None
        assert "completed trials" in description
        assert "failed, abandoned or pending" in description
        assert "more than 'window' completed trials" in description

    def test_the_amount_defaults_to_zero_and_the_description_says_why(self) -> None:
        field = NoImprovementConfig.model_fields["min_relative_improvement"]

        assert field.default == 0.0
        assert field.description is not None
        assert "The default is 0.0" in field.description
        assert "relative" in field.description or "fraction" in field.description

    def test_the_flag_defaults_to_the_default_of_the_best_point_analyses(self) -> None:
        field = NoImprovementConfig.model_fields["respect_outcome_constraints"]

        assert field.default is True
        assert field.description is not None
        assert "The default is True" in field.description


class TestWhatIsAccepted:
    @pytest.mark.parametrize("window", [1, 2, 20, 10**6])
    def test_a_whole_number_of_one_or_more_as_the_window(self, window: int) -> None:
        assert validateConfig(NoImprovementConfig, {"window": window}).window == window

    @pytest.mark.parametrize("amount", [0, 0.0, 0.01, 0.25, 1, 2.0, 1e6])
    def test_a_finite_number_of_zero_or_more_as_the_amount(self, amount: float) -> None:
        config = validateConfig(
            NoImprovementConfig, {"window": 5, "min_relative_improvement": amount}
        )

        assert config.min_relative_improvement == amount

    @pytest.mark.parametrize("flag", [True, False])
    def test_a_boolean_as_the_flag(self, flag: bool) -> None:
        config = validateConfig(
            NoImprovementConfig, {"window": 5, "respect_outcome_constraints": flag}
        )

        assert config.respect_outcome_constraints is flag

    def test_the_defaults_fill_what_is_left_out(self) -> None:
        config = validateConfig(NoImprovementConfig, {"window": 5})

        assert config.min_relative_improvement == 0.0
        assert config.respect_outcome_constraints is True


class TestWhatIsRefused:
    def test_a_window_that_is_not_given(self) -> None:
        with pytest.raises(ConfigError, match="window") as caught:
            validateConfig(NoImprovementConfig, {})

        assert caught.value.field_path == "window"

    @pytest.mark.parametrize(
        "value",
        [0, -1, -20, True, False, 2.5, 5.0, "5", None, [5]],
        ids=[
            "zero",
            "one below",
            "negative",
            "true",
            "false",
            "fraction",
            "float",
            "text",
            "none",
            "list",
        ],
    )
    def test_a_window_that_is_not_a_whole_number_of_one_or_more(self, value: object) -> None:
        with pytest.raises(ConfigError, match="window") as caught:
            validateConfig(NoImprovementConfig, {"window": value})

        assert caught.value.field_path == "window"

    @pytest.mark.parametrize(
        "value",
        [-0.01, -1, float("nan"), float("inf"), float("-inf"), True, False, "0.1", None],
        ids=[
            "negative",
            "negative whole",
            "nan",
            "infinity",
            "minus infinity",
            "true",
            "false",
            "text",
            "none",
        ],
    )
    def test_an_amount_that_is_not_a_finite_number_of_zero_or_more(
        self, value: object
    ) -> None:
        with pytest.raises(ConfigError, match="min_relative_improvement") as caught:
            validateConfig(
                NoImprovementConfig, {"window": 5, "min_relative_improvement": value}
            )

        assert caught.value.field_path == "min_relative_improvement"

    @pytest.mark.parametrize(
        "value", [1, 0, "true", None], ids=["one", "zero", "text", "none"]
    )
    def test_a_flag_that_is_not_a_boolean(self, value: object) -> None:
        with pytest.raises(ConfigError, match="respect_outcome_constraints") as caught:
            validateConfig(
                NoImprovementConfig, {"window": 5, "respect_outcome_constraints": value}
            )

        assert caught.value.field_path == "respect_outcome_constraints"

    def test_an_unknown_field_is_named(self) -> None:
        with pytest.raises(ConfigError, match="n_trials"):
            validateConfig(NoImprovementConfig, {"window": 5, "n_trials": 6})

    def test_a_configuration_for_another_criterion(self) -> None:
        with pytest.raises(ConfigError, match="type"):
            validateConfig(NoImprovementConfig, {"type": "max_trials_v1", "window": 5})


class TestItIsConfiguration:
    def test_values_can_be_set_from_a_mapping_like_a_file_gives(self) -> None:
        resolved = resolveComponent(
            stoppingRegistry(),
            {"type": "no_improvement_v1", "window": 20, "min_relative_improvement": 0.01},
        )

        assert isinstance(resolved.config, NoImprovementConfig)
        assert resolved.config.window == 20
        assert resolved.config.min_relative_improvement == 0.01
        assert resolved.config.respect_outcome_constraints is True

    def test_yaml_and_python_mean_the_same(self) -> None:
        text = "{type: no_improvement_v1, window: 20, min_relative_improvement: 0.01}"

        from_yaml = resolveComponent(stoppingRegistry(), yaml.safe_load(text))
        from_python = resolveComponent(
            stoppingRegistry(),
            {"type": "no_improvement_v1", "window": 20, "min_relative_improvement": 0.01},
        )

        assert from_yaml.config == from_python.config

    def test_a_mapping_without_the_window_is_refused_by_the_registry_too(self) -> None:
        with pytest.raises(ConfigError, match="window"):
            resolveComponent(stoppingRegistry(), {"type": "no_improvement_v1"})

    def test_it_round_trips_through_json_with_every_default_written_out(self) -> None:
        config = NoImprovementConfig(window=20)

        written = json.loads(config.model_dump_json())

        assert written == {
            "type": "no_improvement_v1",
            "window": 20,
            "min_relative_improvement": 0.0,
            "respect_outcome_constraints": True,
        }
        assert validateConfig(NoImprovementConfig, written) == config

    def test_the_resolved_configuration_resolves_to_the_same_one_again(self) -> None:
        first = resolveComponent(
            stoppingRegistry(),
            {"type": "no_improvement_v1", "window": 20, "min_relative_improvement": 0.01},
        )

        stored = toResolvedConfig(first.config)
        again = resolveComponent(stoppingRegistry(), stored)

        assert stored == {
            "type": "no_improvement_v1",
            "window": 20,
            "min_relative_improvement": 0.01,
            "respect_outcome_constraints": True,
        }
        assert again.config == first.config
