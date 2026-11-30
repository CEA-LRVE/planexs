"""Unit tests for `BotorchMixedConfig` (roadmap task P5-13, specification 3.4, 5.12, 10.8).

What is tested: the defaults and where they come from, the cap on the assignments that is the
one setting of its own, and that what the configuration shares with the relaxed optimizer is
shared: the same fields, the same defaults, the same refusals.
"""

from __future__ import annotations

import inspect

import pytest
from pydantic import ValidationError

from planexs import AlphaAcquisitionStrategy
from planexs.core.ConfigError import ConfigError
from planexs.core.validateConfig import validateConfig
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig
from planexs.optimizers.BotorchMixedConfig import BotorchMixedConfig
from planexs.optimizers.BotorchRelaxedConfig import BotorchRelaxedConfig
from planexs.optimizers.RelaxedSearchConfig import RelaxedSearchConfig

#: The settings that the two optimizers share, which `RelaxedSearchConfig` holds.
SHARED = ("num_restarts", "raw_samples", "max_iterations", "fallback_pool_size", "sampling")


class TestDefaults:
    def test_the_cap_is_the_value_of_the_legacy_alpha_layer(self) -> None:
        # A study that sets nothing must search as it did before the value became a setting.
        legacy = inspect.signature(AlphaAcquisitionStrategy).parameters

        assert (
            BotorchMixedConfig().max_categorical_combinations
            == legacy["max_categorical_combinations"].default
        )

    def test_the_other_settings_are_those_of_the_relaxed_optimizer(self) -> None:
        mixed = BotorchMixedConfig()
        relaxed = BotorchRelaxedConfig()

        for name in SHARED:
            assert getattr(mixed, name) == getattr(relaxed, name), name

    def test_the_type_is_pinned_to_the_registered_name(self) -> None:
        assert BotorchMixedConfig().type == "botorch_mixed_v1"
        with pytest.raises(ValidationError):
            BotorchMixedConfig(type="botorch_relaxed_v1")  # type: ignore[arg-type]

    def test_every_field_is_described_and_every_default_explained(self) -> None:
        for name, field in BotorchMixedConfig.model_fields.items():
            assert field.description, name
            if name != "type":
                assert "default" in field.description, name

    def test_the_fields_are_the_shared_ones_and_the_cap(self) -> None:
        assert list(BotorchMixedConfig.model_fields) == [
            "type",
            *SHARED,
            "max_categorical_combinations",
        ]

    def test_it_is_a_relaxed_search_configuration_and_so_is_the_relaxed_one(self) -> None:
        assert issubclass(BotorchMixedConfig, RelaxedSearchConfig)
        assert issubclass(BotorchRelaxedConfig, RelaxedSearchConfig)
        assert not issubclass(BotorchMixedConfig, BotorchRelaxedConfig)
        assert not issubclass(BotorchRelaxedConfig, BotorchMixedConfig)

    def test_the_cap_belongs_to_the_mixed_optimizer_only(self) -> None:
        assert "max_categorical_combinations" not in BotorchRelaxedConfig.model_fields
        with pytest.raises(ValidationError, match="Extra inputs"):
            BotorchRelaxedConfig(max_categorical_combinations=4)  # type: ignore[call-arg]


class TestWhatTheSchemaRefuses:
    def test_an_unknown_field_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            BotorchMixedConfig(subset_size=3)  # type: ignore[call-arg]

    def test_a_cap_below_one_is_an_error(self) -> None:
        with pytest.raises(ValidationError) as caught:
            BotorchMixedConfig(max_categorical_combinations=0)

        assert caught.value.errors()[0]["loc"] == ("max_categorical_combinations",)

    def test_a_cap_of_one_is_accepted(self) -> None:
        assert (
            BotorchMixedConfig(max_categorical_combinations=1).max_categorical_combinations
            == 1
        )

    def test_a_cap_that_is_not_a_whole_number_is_an_error(self) -> None:
        with pytest.raises(ValidationError):
            BotorchMixedConfig(max_categorical_combinations=2.5)  # type: ignore[arg-type]

    @pytest.mark.parametrize("field", ["num_restarts", "raw_samples", "max_iterations"])
    def test_the_shared_counts_are_refused_below_one_as_in_the_relaxed_optimizer(
        self, field: str
    ) -> None:
        with pytest.raises(ValidationError) as caught:
            BotorchMixedConfig(**{field: 0})

        assert caught.value.errors()[0]["loc"] == (field,)

    def test_fewer_raw_samples_than_restarts_is_an_error_that_names_both(self) -> None:
        with pytest.raises(
            ValidationError, match=r"raw_samples \(5\) must be at least"
        ) as caught:
            BotorchMixedConfig(num_restarts=8, raw_samples=5)

        assert "num_restarts (8)" in str(caught.value)

    def test_the_error_of_a_configuration_read_from_a_mapping_has_the_field_path(self) -> None:
        with pytest.raises(ConfigError) as caught:
            validateConfig(
                BotorchMixedConfig,
                {"type": "botorch_mixed_v1", "sampling": {"polytope_burn_in": -1}},
            )

        assert caught.value.field_path == "sampling.polytope_burn_in"


class TestRoundTrip:
    def test_a_configuration_survives_a_dump_and_a_load(self) -> None:
        config = BotorchMixedConfig(
            num_restarts=3,
            raw_samples=64,
            max_iterations=50,
            fallback_pool_size=16,
            max_categorical_combinations=6,
            sampling=FeasibleSamplingConfig(polytope_burn_in=20, polytope_thinning=2),
        )

        assert BotorchMixedConfig.model_validate(config.model_dump()) == config
        assert BotorchMixedConfig.model_validate_json(config.model_dump_json()) == config

    def test_a_mapping_with_only_the_type_gives_every_default(self) -> None:
        config = validateConfig(BotorchMixedConfig, {"type": "botorch_mixed_v1"})

        assert config == BotorchMixedConfig()
