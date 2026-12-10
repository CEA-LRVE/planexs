"""Unit tests for `BuildSurrogateConfig` (roadmap task P6-14, specification 3.4, 10.8)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from planexs.core.ConfigError import ConfigError
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.core.validateConfig import validateConfig
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.surrogates.BuildSurrogateConfig import BuildSurrogateConfig


class TestTheDefaults:
    def test_each_group_of_settings_defaults_to_the_defaults_of_its_own_class(self) -> None:
        config = BuildSurrogateConfig()

        assert config.runtime == RuntimeConfig()
        assert config.encoder == EncoderConfig()
        assert config.parameterization_check == ParameterizationCheckConfig()

    def test_there_is_no_fixed_seed(self) -> None:
        assert BuildSurrogateConfig().seed is None

    def test_every_field_has_a_description(self) -> None:
        for name, field in BuildSurrogateConfig.model_fields.items():
            assert field.description, name

    def test_the_default_of_a_nested_group_is_not_shared_between_configurations(self) -> None:
        assert BuildSurrogateConfig().runtime is not BuildSurrogateConfig().runtime


class TestWhatItAccepts:
    def test_a_mapping_validates_like_the_object(self) -> None:
        data = {
            "runtime": {"dtype": "float32"},
            "encoder": {"grid_tolerance": 1e-6},
            "parameterization_check": {"constraint_tolerance": 1e-4},
            "seed": 9,
        }

        config = validateConfig(BuildSurrogateConfig, data, label="options")

        assert config.runtime.dtype == "float32"
        assert config.encoder.grid_tolerance == 1e-6
        assert config.parameterization_check.constraint_tolerance == 1e-4
        assert config.seed == 9

    def test_a_seed_may_be_zero_and_may_be_larger_than_64_bits(self) -> None:
        # The entropy drawn from the operating system is a 128-bit integer: a legal seed.
        assert BuildSurrogateConfig(seed=0).seed == 0
        assert BuildSurrogateConfig(seed=2**127).seed == 2**127


class TestWhatItRefuses:
    @pytest.mark.parametrize("seed", [-1, 1.5, "3", True])
    def test_a_seed_that_is_not_a_non_negative_integer(self, seed: Any) -> None:
        with pytest.raises(ValidationError):
            BuildSurrogateConfig(seed=seed)

    def test_an_unknown_field(self) -> None:
        with pytest.raises(ValidationError):
            BuildSurrogateConfig(sead=3)  # type: ignore[call-arg]

    def test_an_error_in_a_nested_group_carries_the_full_path(self) -> None:
        with pytest.raises(ConfigError) as caught:
            validateConfig(BuildSurrogateConfig, {"runtime": {"dtype": "float16"}}, label="o")

        assert caught.value.field_path == "runtime.dtype"

    def test_the_configuration_is_frozen(self) -> None:
        with pytest.raises(ValidationError):
            BuildSurrogateConfig().seed = 3  # type: ignore[misc]
