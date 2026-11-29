"""Unit tests for `BotorchRelaxedConfig` (roadmap task P5-12, specification 3.4, 5.12, 10.8).

What is tested: the defaults and where they come from, what the schema refuses, and that the
nested sampling settings are read like any other model.
"""

from __future__ import annotations

import inspect

import pytest
from pydantic import ValidationError

from planexs import AlphaAcquisitionStrategy
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.validateConfig import validateConfig
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig
from planexs.optimizers.BotorchRelaxedConfig import BotorchRelaxedConfig


class TestDefaults:
    def test_they_are_the_values_of_the_legacy_alpha_layer(self) -> None:
        # A study that sets nothing must search as it did before the values became settings.
        legacy = inspect.signature(AlphaAcquisitionStrategy).parameters
        config = BotorchRelaxedConfig()

        assert config.num_restarts == legacy["num_restarts"].default
        assert config.raw_samples == legacy["raw_samples"].default
        assert config.max_iterations == legacy["max_iterations"].default
        # The legacy layer drew its fallback pool as large as `raw_samples`.
        assert config.fallback_pool_size == legacy["raw_samples"].default
        assert config.sampling == FeasibleSamplingConfig()

    def test_the_type_is_pinned_to_the_registered_name(self) -> None:
        assert BotorchRelaxedConfig().type == "botorch_relaxed_v1"
        with pytest.raises(ValidationError):
            BotorchRelaxedConfig(type="botorch_relaxed_v2")  # type: ignore[arg-type]

    def test_it_is_a_component_configuration_whose_every_field_is_described(self) -> None:
        assert issubclass(BotorchRelaxedConfig, ComponentConfig)
        for name, field in BotorchRelaxedConfig.model_fields.items():
            assert field.description, name

    def test_each_default_is_explained_in_its_own_description(self) -> None:
        # The default is written in the field, with the reason for it, and nowhere else.
        for name in ("num_restarts", "raw_samples", "max_iterations", "fallback_pool_size"):
            description = BotorchRelaxedConfig.model_fields[name].description
            assert description is not None
            assert "default" in description, name

    def test_the_sampling_settings_are_the_ones_of_a_study(self) -> None:
        field = BotorchRelaxedConfig.model_fields["sampling"]

        assert field.annotation is FeasibleSamplingConfig
        assert BotorchRelaxedConfig().sampling is not BotorchRelaxedConfig().sampling


class TestWhatTheSchemaRefuses:
    def test_an_unknown_field_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            BotorchRelaxedConfig(restarts=3)  # type: ignore[call-arg]

    @pytest.mark.parametrize(
        "field", ["num_restarts", "raw_samples", "max_iterations", "fallback_pool_size"]
    )
    def test_a_count_below_one_is_an_error(self, field: str) -> None:
        with pytest.raises(ValidationError) as caught:
            BotorchRelaxedConfig(**{field: 0})

        assert caught.value.errors()[0]["loc"] == (field,)

    def test_a_count_that_is_not_a_whole_number_is_an_error(self) -> None:
        with pytest.raises(ValidationError):
            BotorchRelaxedConfig(num_restarts=2.5)  # type: ignore[arg-type]

    def test_fewer_raw_samples_than_restarts_is_an_error_that_names_both(self) -> None:
        # The engine refuses to pick more restarts than it has candidates, deep inside a
        # search: the schema says so when the configuration is read.
        with pytest.raises(
            ValidationError, match=r"raw_samples \(5\) must be at least"
        ) as caught:
            BotorchRelaxedConfig(num_restarts=8, raw_samples=5)

        message = str(caught.value)
        assert "num_restarts (8)" in message
        assert "Raise raw_samples or lower num_restarts" in message

    def test_as_many_raw_samples_as_restarts_is_accepted(self) -> None:
        config = BotorchRelaxedConfig(num_restarts=8, raw_samples=8)

        assert config.raw_samples == config.num_restarts == 8

    def test_the_error_of_a_configuration_read_from_a_mapping_has_the_field_path(self) -> None:
        with pytest.raises(ConfigError) as caught:
            validateConfig(
                BotorchRelaxedConfig,
                {"type": "botorch_relaxed_v1", "sampling": {"polytope_burn_in": -1}},
            )

        assert caught.value.field_path == "sampling.polytope_burn_in"


class TestRoundTrip:
    def test_a_configuration_survives_a_dump_and_a_load(self) -> None:
        config = BotorchRelaxedConfig(
            num_restarts=3,
            raw_samples=64,
            max_iterations=50,
            fallback_pool_size=16,
            sampling=FeasibleSamplingConfig(polytope_burn_in=20, polytope_thinning=2),
        )

        assert BotorchRelaxedConfig.model_validate(config.model_dump()) == config
        assert BotorchRelaxedConfig.model_validate_json(config.model_dump_json()) == config

    def test_a_mapping_with_only_the_type_gives_every_default(self) -> None:
        config = validateConfig(BotorchRelaxedConfig, {"type": "botorch_relaxed_v1"})

        assert config == BotorchRelaxedConfig()
