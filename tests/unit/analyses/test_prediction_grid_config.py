"""Unit tests for `PredictionGridConfig` (roadmap task P7-06, specification 3.4, 5.12).

What is tested: the defaults and the reasons written for them, that the policy values are
configuration, what the schema refuses, the nested options of the surrogate, and the round
trips through the resolver, JSON and YAML.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

import planexs.analyses  # noqa: F401
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.PredictionAxisConfig import PredictionAxisConfig
from planexs.analyses.PredictionGridConfig import PredictionGridConfig
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.surrogates.PredictionConfig import PredictionConfig

AXES = [{"parameter": "x"}]


def make(**fields: Any) -> PredictionGridConfig:
    """A configuration with one axis, unless the fields say otherwise."""
    return PredictionGridConfig(**{"axes": AXES, **fields})


class TestDefaults:
    def test_they_are_written_in_the_schema(self) -> None:
        config = make()

        assert config.n_axis_points == 25
        assert config.max_points == 10000
        assert config.fixed == {}
        assert config.outcomes is None
        assert config.prediction == PredictionConfig()

    def test_the_default_prediction_describes_the_latent_function_with_no_noise(self) -> None:
        prediction = make().prediction

        assert prediction.include_observation_noise is False
        assert prediction.through_link is False

    def test_the_type_is_pinned_to_the_registered_name(self) -> None:
        assert make().type == "prediction_grid_v1"
        with pytest.raises(ValidationError):
            PredictionGridConfig(type="prediction_grid_v2", axes=AXES)  # type: ignore[arg-type]

    def test_it_is_a_component_configuration_whose_every_field_is_described(self) -> None:
        assert issubclass(PredictionGridConfig, ComponentConfig)
        for name, field in PredictionGridConfig.model_fields.items():
            assert field.description, name
        for name, field in PredictionAxisConfig.model_fields.items():
            assert field.description, name

    @pytest.mark.parametrize(
        "name", ["n_axis_points", "fixed", "outcomes", "prediction", "max_points"]
    )
    def test_each_policy_value_says_what_its_default_is(self, name: str) -> None:
        description = PredictionGridConfig.model_fields[name].description
        assert description is not None
        assert "default" in description, name

    @pytest.mark.parametrize("name", ["n_axis_points", "max_points"])
    def test_each_number_says_it_is_a_count_or_a_starting_point(self, name: str) -> None:
        description = PredictionGridConfig.model_fields[name].description
        assert description is not None
        assert "count of points" in description, name

    def test_the_default_resolution_stays_well_inside_the_cap_for_a_plane(self) -> None:
        # The reason written in the field: a plane at the default resolution is far below the
        # cap, so that the defaults work together.
        config = make()

        assert config.n_axis_points**2 < config.max_points

    def test_axes_has_no_default(self) -> None:
        with pytest.raises(ValidationError) as caught:
            PredictionGridConfig()

        assert caught.value.errors()[0]["loc"] == ("axes",)


class TestThePolicyValuesAreConfiguration:
    def test_the_resolution_can_be_set(self) -> None:
        assert make(n_axis_points=40).n_axis_points == 40

    def test_the_cap_can_be_set(self) -> None:
        assert make(max_points=50).max_points == 50

    def test_the_options_of_the_prediction_can_be_set(self) -> None:
        config = make(prediction={"include_observation_noise": True})

        assert config.prediction.include_observation_noise is True

    def test_the_fixed_values_can_be_set_with_their_types(self) -> None:
        config = make(fixed={"a": 1, "b": 0.5, "c": "adam", "d": True})

        assert config.fixed == {"a": 1, "b": 0.5, "c": "adam", "d": True}
        assert [type(value) for value in config.fixed.values()] == [int, float, str, bool]

    def test_the_outcomes_can_be_chosen(self) -> None:
        assert make(outcomes=["b", "a"]).outcomes == ["b", "a"]

    def test_they_can_be_set_from_a_mapping_like_a_file_gives(self) -> None:
        config = validateConfig(
            PredictionGridConfig,
            {
                "type": "prediction_grid_v1",
                "axes": [{"parameter": "x", "n_points": 9}],
                "n_axis_points": 12,
                "max_points": 99,
            },
        )

        assert config.axes[0].n_points == 9
        assert (config.n_axis_points, config.max_points) == (12, 99)


class TestWhatTheSchemaRefuses:
    def test_an_unknown_field_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            make(n_points=10)

    def test_no_axis_at_all_is_an_error(self) -> None:
        with pytest.raises(ValidationError) as caught:
            PredictionGridConfig(axes=[])

        assert caught.value.errors()[0]["loc"] == ("axes",)

    def test_two_axes_over_the_same_parameter_is_an_error_that_names_it(self) -> None:
        with pytest.raises(ValidationError, match=r"\['x'\] appear more than once"):
            PredictionGridConfig(
                axes=[{"parameter": "x"}, {"parameter": "y"}, {"parameter": "x"}]
            )

    def test_a_parameter_that_is_an_axis_and_fixed_is_an_error_that_names_it(self) -> None:
        with pytest.raises(ValidationError, match=r"\['x'\] are both an axis and in 'fixed'"):
            make(fixed={"x": 0.5})

    def test_a_fixed_value_for_another_parameter_is_fine(self) -> None:
        assert make(fixed={"y": 0.5}).fixed == {"y": 0.5}

    @pytest.mark.parametrize("bad", [1, 0, -4])
    def test_a_resolution_below_two_is_an_error(self, bad: int) -> None:
        with pytest.raises(ValidationError) as caught:
            make(n_axis_points=bad)

        assert caught.value.errors()[0]["loc"] == ("n_axis_points",)

    @pytest.mark.parametrize("bad", [0, -1])
    def test_a_cap_below_one_is_an_error(self, bad: int) -> None:
        with pytest.raises(ValidationError) as caught:
            make(max_points=bad)

        assert caught.value.errors()[0]["loc"] == ("max_points",)

    @pytest.mark.parametrize("field", ["n_axis_points", "max_points"])
    @pytest.mark.parametrize("bad", [2.5, True, "64"])
    def test_a_count_that_is_not_a_whole_number_is_an_error(
        self, field: str, bad: object
    ) -> None:
        with pytest.raises(ValidationError):
            make(**{field: bad})

    def test_an_empty_list_of_outcomes_is_an_error(self) -> None:
        with pytest.raises(ValidationError) as caught:
            make(outcomes=[])

        assert caught.value.errors()[0]["loc"] == ("outcomes",)

    def test_an_outcome_name_that_is_empty_is_an_error_that_names_its_position(self) -> None:
        with pytest.raises(ValidationError, match="position 1 is empty"):
            make(outcomes=["yield", ""])

    def test_an_outcome_given_twice_is_an_error_that_names_it(self) -> None:
        with pytest.raises(ValidationError, match=r"\['yield'\] repeat"):
            make(outcomes=["yield", "cost", "yield"])

    def test_an_axis_that_gives_both_a_count_and_values_is_an_error_with_its_path(
        self,
    ) -> None:
        with pytest.raises(ConfigError) as caught:
            validateConfig(
                PredictionGridConfig,
                {
                    "type": "prediction_grid_v1",
                    "axes": [
                        {"parameter": "x"},
                        {"parameter": "y", "n_points": 3, "values": [1]},
                    ],
                },
            )

        assert caught.value.field_path == "axes[1]"

    def test_a_bad_option_of_the_prediction_has_the_path_of_the_nested_field(self) -> None:
        with pytest.raises(ConfigError) as caught:
            validateConfig(
                PredictionGridConfig,
                {
                    "type": "prediction_grid_v1",
                    "axes": AXES,
                    "prediction": {"include_observation_noise": "sometimes"},
                },
            )

        assert caught.value.field_path == "prediction.include_observation_noise"


class TestRoundTrip:
    def full(self) -> PredictionGridConfig:
        return PredictionGridConfig(
            axes=[
                {"parameter": "rate", "n_points": 7},
                {"parameter": "solver"},
                {"parameter": "depth", "values": [3, 1]},
            ],
            n_axis_points=11,
            fixed={"share": 0.5, "other": "adam"},
            outcomes=["b", "a"],
            prediction={"include_observation_noise": True},
            max_points=500,
        )

    def test_a_configuration_survives_a_dump_and_a_load(self) -> None:
        config = self.full()

        assert PredictionGridConfig.model_validate(config.model_dump()) == config
        assert PredictionGridConfig.model_validate_json(config.model_dump_json()) == config

    def test_the_order_of_the_axes_and_of_the_outcomes_is_kept(self) -> None:
        loaded = PredictionGridConfig.model_validate_json(self.full().model_dump_json())

        assert [axis.parameter for axis in loaded.axes] == ["rate", "solver", "depth"]
        assert loaded.outcomes == ["b", "a"]

    def test_the_resolved_dictionary_writes_every_default_out_and_is_json(self) -> None:
        dumped = toResolvedConfig(make())

        assert set(dumped) == {
            "type",
            "axes",
            "n_axis_points",
            "fixed",
            "outcomes",
            "prediction",
            "max_points",
        }
        assert dumped["prediction"] == {
            "include_observation_noise": False,
            "through_link": False,
        }
        assert dumped["axes"] == [{"parameter": "x", "n_points": None, "values": None}]
        assert json.loads(json.dumps(dumped)) == dumped

    def test_resolving_the_resolved_dictionary_gives_the_same_dictionary(self) -> None:
        first = resolveComponent(
            analysisRegistry(), {"type": "prediction_grid_v1", "axes": AXES}
        )
        second = resolveComponent(analysisRegistry(), toResolvedConfig(first.config))

        assert toResolvedConfig(second.config) == toResolvedConfig(first.config)
        assert second.config == first.config

    def test_a_configuration_written_as_yaml_means_the_same(self) -> None:
        yaml = pytest.importorskip("yaml")
        text = (
            "type: prediction_grid_v1\n"
            "axes:\n"
            "  - {parameter: temperature, n_points: 9}\n"
            "  - {parameter: catalyst, values: [A, C]}\n"
            "fixed: {pressure: 5.0}\n"
            "prediction: {include_observation_noise: true}\n"
        )

        from_yaml = validateConfig(PredictionGridConfig, yaml.safe_load(text))
        from_json = validateConfig(
            PredictionGridConfig, json.loads(json.dumps(yaml.safe_load(text)))
        )

        assert from_yaml == from_json
        assert from_yaml.axes[1].values == ["A", "C"]
        assert from_yaml.fixed == {"pressure": 5.0}

    def test_the_registered_entry_uses_this_schema(self) -> None:
        assert (
            analysisRegistry().lookup("prediction_grid_v1").config_schema
            is PredictionGridConfig
        )
