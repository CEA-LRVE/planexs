"""Unit tests for `RandomCandidatesConfig` (roadmap task P5-14, specification 3.4, 5.12, 10.8).

What is tested: the defaults and the reasons written for them, what the schema refuses, that
the nested sampling settings are read like any other model, and the round trips.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.validateConfig import validateConfig
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig
from planexs.optimizers.BotorchRelaxedConfig import BotorchRelaxedConfig
from planexs.optimizers.RandomCandidatesConfig import RandomCandidatesConfig

COUNTS = ["n_candidates", "scoring_batch_size"]


class TestDefaults:
    def test_they_are_written_in_the_schema(self) -> None:
        config = RandomCandidatesConfig()

        assert config.n_candidates == 1024
        assert config.scoring_batch_size == 1024
        assert config.sampling == FeasibleSamplingConfig()

    def test_the_default_pool_is_twice_the_legacy_pool_of_candidates(self) -> None:
        # The reason written in the description: no gradient step refines a candidate here.
        assert RandomCandidatesConfig().n_candidates == 2 * BotorchRelaxedConfig().raw_samples

    def test_the_default_pool_is_scored_in_one_call(self) -> None:
        config = RandomCandidatesConfig()

        assert config.scoring_batch_size >= config.n_candidates

    def test_the_type_is_pinned_to_the_registered_name(self) -> None:
        assert RandomCandidatesConfig().type == "random_candidates_v1"
        with pytest.raises(ValidationError):
            RandomCandidatesConfig(type="random_candidates_v2")  # type: ignore[arg-type]

    def test_it_is_a_component_configuration_whose_every_field_is_described(self) -> None:
        assert issubclass(RandomCandidatesConfig, ComponentConfig)
        for name, field in RandomCandidatesConfig.model_fields.items():
            assert field.description, name

    def test_each_policy_value_says_what_its_default_is_and_why(self) -> None:
        # The default is written in the field, with the reason for it, and nowhere else.
        for name in COUNTS:
            description = RandomCandidatesConfig.model_fields[name].description
            assert description is not None
            assert "default" in description, name
            assert "candidates" in description, name

    def test_the_sampling_settings_are_the_ones_of_a_study(self) -> None:
        field = RandomCandidatesConfig.model_fields["sampling"]

        assert field.annotation is FeasibleSamplingConfig
        assert RandomCandidatesConfig().sampling is not RandomCandidatesConfig().sampling


class TestWhatTheSchemaRefuses:
    def test_an_unknown_field_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            RandomCandidatesConfig(num_restarts=3)  # type: ignore[call-arg]

    @pytest.mark.parametrize("field", COUNTS)
    def test_a_count_below_one_is_an_error(self, field: str) -> None:
        with pytest.raises(ValidationError) as caught:
            RandomCandidatesConfig(**{field: 0})

        assert caught.value.errors()[0]["loc"] == (field,)

    @pytest.mark.parametrize("field", COUNTS)
    def test_a_count_that_is_not_a_whole_number_is_an_error(self, field: str) -> None:
        with pytest.raises(ValidationError):
            RandomCandidatesConfig(**{field: 2.5})

    @pytest.mark.parametrize("field", COUNTS)
    def test_a_count_of_one_is_accepted(self, field: str) -> None:
        assert getattr(RandomCandidatesConfig(**{field: 1}), field) == 1

    def test_a_batch_size_larger_than_the_pool_is_accepted(self) -> None:
        config = RandomCandidatesConfig(n_candidates=8, scoring_batch_size=4096)

        assert config.scoring_batch_size == 4096

    def test_the_error_of_a_configuration_read_from_a_mapping_has_the_field_path(self) -> None:
        with pytest.raises(ConfigError) as caught:
            validateConfig(
                RandomCandidatesConfig,
                {"type": "random_candidates_v1", "sampling": {"polytope_burn_in": -1}},
            )

        assert caught.value.field_path == "sampling.polytope_burn_in"

    def test_the_error_for_a_bad_count_has_the_field_path(self) -> None:
        with pytest.raises(ConfigError) as caught:
            validateConfig(
                RandomCandidatesConfig, {"type": "random_candidates_v1", "n_candidates": 0}
            )

        assert caught.value.field_path == "n_candidates"


class TestRoundTrip:
    def test_a_configuration_survives_a_dump_and_a_load(self) -> None:
        config = RandomCandidatesConfig(
            n_candidates=64,
            scoring_batch_size=16,
            sampling=FeasibleSamplingConfig(polytope_burn_in=20, polytope_thinning=2),
        )

        assert RandomCandidatesConfig.model_validate(config.model_dump()) == config
        assert RandomCandidatesConfig.model_validate_json(config.model_dump_json()) == config

    def test_a_mapping_with_only_the_type_gives_every_default(self) -> None:
        config = validateConfig(RandomCandidatesConfig, {"type": "random_candidates_v1"})

        assert config == RandomCandidatesConfig()

    def test_the_resolved_dictionary_writes_every_default_out(self) -> None:
        dumped = RandomCandidatesConfig().model_dump()

        assert set(dumped) == {"type", "n_candidates", "scoring_batch_size", "sampling"}
        assert dumped["sampling"] == FeasibleSamplingConfig().model_dump()
