"""Unit tests for the recipe schemas of the level-set and explore goals (roadmap task P6-08)
and for what the schemas of the three goals have in common.

The schema of the optimize goal has its own tests (`test_optimize_recipe_config.py`); these
check that the other two goals have the same numbers, with the same defaults and the same
refusals, and that all three come from one base, so that the budget of the initial design is
written once.
"""

from __future__ import annotations

import json

import pytest

from planexs.core.ConfigError import ConfigError
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.goals.ExploreRecipeConfig import ExploreRecipeConfig
from planexs.goals.InitialDesignRecipeConfig import InitialDesignRecipeConfig
from planexs.goals.LevelSetRecipeConfig import LevelSetRecipeConfig
from planexs.goals.OptimizeRecipeConfig import OptimizeRecipeConfig

NEW_SCHEMAS = [LevelSetRecipeConfig, ExploreRecipeConfig, InitialDesignRecipeConfig]
ALL_SCHEMAS = [OptimizeRecipeConfig, *NEW_SCHEMAS]


@pytest.mark.parametrize("schema", NEW_SCHEMAS)
class TestEachSchema:
    def test_the_initial_design_is_twice_the_dimension_and_at_least_five_points(
        self, schema: type[InitialDesignRecipeConfig]
    ) -> None:
        # The budget that the default strategy of the 0.1.0 layer (Ax's) gave to its initial
        # design: twice the number of parameters tuned, and at least five.
        config = schema()

        assert config.initial_points_per_dimension == 2
        assert config.min_initial_points == 5

    def test_the_resolved_configuration_writes_every_default_out(
        self, schema: type[InitialDesignRecipeConfig]
    ) -> None:
        assert toResolvedConfig(schema()) == {
            "initial_points_per_dimension": 2,
            "min_initial_points": 5,
        }

    def test_the_resolved_configuration_survives_json(
        self, schema: type[InitialDesignRecipeConfig]
    ) -> None:
        config = schema(initial_points_per_dimension=4, min_initial_points=8)

        reloaded = validateConfig(schema, json.loads(json.dumps(toResolvedConfig(config))))

        assert reloaded == config

    @pytest.mark.parametrize("field", ["initial_points_per_dimension", "min_initial_points"])
    @pytest.mark.parametrize("value", [0, -3])
    def test_a_count_below_one_is_refused_and_the_message_names_the_field(
        self, schema: type[InitialDesignRecipeConfig], field: str, value: int
    ) -> None:
        with pytest.raises(ConfigError, match=field):
            validateConfig(schema, {field: value})

    def test_a_setting_that_does_not_exist_is_refused(
        self, schema: type[InitialDesignRecipeConfig]
    ) -> None:
        with pytest.raises(ConfigError, match="initial_point_per_dimension"):
            validateConfig(schema, {"initial_point_per_dimension": 3})

    def test_a_count_that_is_not_a_whole_number_is_refused(
        self, schema: type[InitialDesignRecipeConfig]
    ) -> None:
        with pytest.raises(ConfigError, match="min_initial_points"):
            validateConfig(schema, {"min_initial_points": 5.5})

    def test_a_recipe_setting_does_not_change_after_it_is_made(
        self, schema: type[InitialDesignRecipeConfig]
    ) -> None:
        config = schema()

        with pytest.raises(ValueError, match="frozen"):
            config.min_initial_points = 9  # type: ignore[misc]

    def test_each_field_has_a_description(
        self, schema: type[InitialDesignRecipeConfig]
    ) -> None:
        for name, field in schema.model_fields.items():
            assert field.description, name


class TestTheSchemasShareOneBase:
    @pytest.mark.parametrize("schema", ALL_SCHEMAS)
    def test_each_is_a_schema_of_the_initial_design(self, schema: type) -> None:
        assert issubclass(schema, InitialDesignRecipeConfig)

    def test_the_fields_are_the_same_for_every_goal(self) -> None:
        fields = [tuple(schema.model_fields) for schema in ALL_SCHEMAS]

        assert fields == [("initial_points_per_dimension", "min_initial_points")] * len(fields)

    def test_the_defaults_are_the_same_for_every_goal(self) -> None:
        defaults = [toResolvedConfig(schema()) for schema in ALL_SCHEMAS]

        assert all(default == defaults[0] for default in defaults)

    def test_the_descriptions_are_written_once(self) -> None:
        # A description that is copied into each schema can drift from the others, so a
        # subclass inherits the fields and does not declare any of its own.
        for schema in ALL_SCHEMAS:
            if schema is InitialDesignRecipeConfig:
                continue
            assert vars(schema).get("__annotations__", {}) == {}, schema

    def test_the_schemas_of_two_goals_are_different_types(self) -> None:
        # Each goal holds its own type, so that a setting of one goal is not taken for the
        # setting of another, and each can gain a setting of its own.
        assert len({*ALL_SCHEMAS}) == len(ALL_SCHEMAS)
        assert LevelSetRecipeConfig() != ExploreRecipeConfig()
