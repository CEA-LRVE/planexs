"""Unit tests for `ParameterImportanceConfig` (roadmap task P7-05, specification 3.4, 5.12).

What is tested: the defaults and the reasons written for them, what the schema refuses, and the
round trips. The sample count as configuration is part of the card.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from planexs.analyses.ParameterImportanceConfig import ParameterImportanceConfig
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.validateConfig import validateConfig


class TestDefaults:
    def test_they_are_written_in_the_schema(self) -> None:
        config = ParameterImportanceConfig()

        assert config.n_samples == 1024
        assert config.outcomes is None

    def test_the_default_sample_size_is_a_power_of_two(self) -> None:
        # The reason written in the field: it keeps the Sobol points balanced.
        n_samples = ParameterImportanceConfig().n_samples

        assert n_samples & (n_samples - 1) == 0

    def test_the_type_is_pinned_to_the_registered_name(self) -> None:
        assert ParameterImportanceConfig().type == "parameter_importance_v1"
        with pytest.raises(ValidationError):
            ParameterImportanceConfig(type="parameter_importance_v2")  # type: ignore[arg-type]

    def test_it_is_a_component_configuration_whose_every_field_is_described(self) -> None:
        assert issubclass(ParameterImportanceConfig, ComponentConfig)
        for name, field in ParameterImportanceConfig.model_fields.items():
            assert field.description, name

    @pytest.mark.parametrize("name", ["n_samples", "outcomes"])
    def test_each_policy_value_says_what_its_default_is(self, name: str) -> None:
        description = ParameterImportanceConfig.model_fields[name].description
        assert description is not None
        assert "default" in description, name

    def test_the_sample_size_says_it_is_a_starting_point(self) -> None:
        description = ParameterImportanceConfig.model_fields["n_samples"].description
        assert description is not None and "starting point" in description


class TestTheSampleCountIsConfiguration:
    def test_it_can_be_set(self) -> None:
        assert ParameterImportanceConfig(n_samples=4096).n_samples == 4096

    def test_it_can_be_set_from_a_mapping_like_a_file_gives(self) -> None:
        config = validateConfig(
            ParameterImportanceConfig, {"type": "parameter_importance_v1", "n_samples": 256}
        )

        assert config.n_samples == 256

    def test_two_is_the_smallest_sample_a_variance_can_be_estimated_from(self) -> None:
        assert ParameterImportanceConfig(n_samples=2).n_samples == 2


class TestWhatTheSchemaRefuses:
    def test_an_unknown_field_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            ParameterImportanceConfig(n_points=10)  # type: ignore[call-arg]

    @pytest.mark.parametrize("bad", [1, 0, -4])
    def test_a_sample_size_below_two_is_an_error(self, bad: int) -> None:
        with pytest.raises(ValidationError) as caught:
            ParameterImportanceConfig(n_samples=bad)

        assert caught.value.errors()[0]["loc"] == ("n_samples",)

    @pytest.mark.parametrize("bad", [2.5, True, "64"])
    def test_a_sample_size_that_is_not_a_whole_number_is_an_error(self, bad: object) -> None:
        with pytest.raises(ValidationError):
            ParameterImportanceConfig(n_samples=bad)

    def test_an_empty_list_of_outcomes_is_an_error(self) -> None:
        with pytest.raises(ValidationError) as caught:
            ParameterImportanceConfig(outcomes=[])

        assert caught.value.errors()[0]["loc"] == ("outcomes",)

    def test_an_outcome_name_that_is_empty_is_an_error_that_names_its_position(self) -> None:
        with pytest.raises(ValidationError, match="position 1 is empty"):
            ParameterImportanceConfig(outcomes=["yield", ""])

    def test_an_outcome_given_twice_is_an_error_that_names_it(self) -> None:
        with pytest.raises(ValidationError, match=r"\['yield'\] repeat"):
            ParameterImportanceConfig(outcomes=["yield", "cost", "yield"])

    def test_the_error_of_a_bad_value_read_from_a_mapping_has_the_field_path(self) -> None:
        with pytest.raises(ConfigError) as caught:
            validateConfig(
                ParameterImportanceConfig, {"type": "parameter_importance_v1", "n_samples": 1}
            )

        assert caught.value.field_path == "n_samples"

    def test_one_outcome_is_enough(self) -> None:
        assert ParameterImportanceConfig(outcomes=["yield"]).outcomes == ["yield"]


class TestRoundTrip:
    def test_a_configuration_survives_a_dump_and_a_load(self) -> None:
        config = ParameterImportanceConfig(n_samples=512, outcomes=["b", "a"])

        assert ParameterImportanceConfig.model_validate(config.model_dump()) == config
        assert (
            ParameterImportanceConfig.model_validate_json(config.model_dump_json()) == config
        )

    def test_the_order_of_the_outcomes_is_kept(self) -> None:
        config = ParameterImportanceConfig(outcomes=["b", "a"])

        assert ParameterImportanceConfig.model_validate_json(
            config.model_dump_json()
        ).outcomes == [
            "b",
            "a",
        ]

    def test_the_resolved_dictionary_writes_every_default_out_and_is_json(self) -> None:
        dumped = ParameterImportanceConfig().model_dump(mode="json")

        assert set(dumped) == {"type", "n_samples", "outcomes"}
        assert dumped["outcomes"] is None
        assert json.loads(json.dumps(dumped)) == dumped

    def test_a_mapping_with_only_the_type_gives_every_default(self) -> None:
        config = validateConfig(ParameterImportanceConfig, {"type": "parameter_importance_v1"})

        assert config == ParameterImportanceConfig()
