"""Unit tests for `OptimizeRecipeConfig`: the numbers of the recipes of the optimize goal."""

from __future__ import annotations

import json

import pytest

from planexs.core.ConfigError import ConfigError
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.goals.OptimizeRecipeConfig import OptimizeRecipeConfig


class TestTheDefaults:
    def test_the_initial_design_is_twice_the_dimension_and_at_least_five_points(self) -> None:
        # The budget that the default strategy of the 0.1.0 layer (Ax's) gave to its initial
        # design: twice the number of parameters tuned, and at least five.
        config = OptimizeRecipeConfig()

        assert config.initial_points_per_dimension == 2
        assert config.min_initial_points == 5

    def test_the_resolved_configuration_writes_every_default_out(self) -> None:
        assert toResolvedConfig(OptimizeRecipeConfig()) == {
            "initial_points_per_dimension": 2,
            "min_initial_points": 5,
        }

    def test_the_resolved_configuration_survives_json(self) -> None:
        config = OptimizeRecipeConfig(initial_points_per_dimension=4, min_initial_points=8)

        reloaded = validateConfig(
            OptimizeRecipeConfig, json.loads(json.dumps(toResolvedConfig(config)))
        )

        assert reloaded == config


class TestWhatIsRefused:
    @pytest.mark.parametrize("field", ["initial_points_per_dimension", "min_initial_points"])
    @pytest.mark.parametrize("value", [0, -3])
    def test_a_count_below_one_is_refused_and_the_message_names_the_field(
        self, field: str, value: int
    ) -> None:
        with pytest.raises(ConfigError, match=field):
            validateConfig(OptimizeRecipeConfig, {field: value})

    def test_a_setting_that_does_not_exist_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="initial_point_per_dimension"):
            validateConfig(OptimizeRecipeConfig, {"initial_point_per_dimension": 3})

    def test_a_count_that_is_not_a_whole_number_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="min_initial_points"):
            validateConfig(OptimizeRecipeConfig, {"min_initial_points": 5.5})


class TestEveryFieldIsDocumented:
    def test_each_field_has_a_description(self) -> None:
        for name, field in OptimizeRecipeConfig.model_fields.items():
            assert field.description, name
