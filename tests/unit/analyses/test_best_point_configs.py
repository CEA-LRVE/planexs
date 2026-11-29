"""The configuration of the best-point analyses (roadmap task P7-02, spec 3.4, 5.12, 10.8)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

import planexs.analyses  # noqa: F401
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.BestObservedConfig import BestObservedConfig
from planexs.analyses.BestPosteriorMeanConfig import BestPosteriorMeanConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig

BOTH = [BestObservedConfig, BestPosteriorMeanConfig]


class TestTheDefaults:
    """The defaults live in the schemas, once, and are the documented ones."""

    def test_best_observed_respects_the_outcome_constraints_by_default(self) -> None:
        config = BestObservedConfig()
        assert config.type == "best_observed_v1"
        assert config.respect_outcome_constraints is True

    def test_best_posterior_mean_ranks_the_observed_points_by_default(self) -> None:
        config = BestPosteriorMeanConfig()
        assert config.type == "best_posterior_mean_v1"
        assert config.respect_outcome_constraints is True
        assert config.candidates == "observed"
        assert config.n_candidates == 1024

    def test_the_default_sample_size_is_a_power_of_two(self) -> None:
        # The reason for the default (see the field): a scrambled Sobol sequence is balanced.
        n = BestPosteriorMeanConfig().n_candidates
        assert n & (n - 1) == 0

    def test_the_sampling_settings_default_to_those_of_the_sampler_itself(self) -> None:
        assert BestPosteriorMeanConfig().sampling == FeasibleSamplingConfig()

    @pytest.mark.parametrize("schema", BOTH)
    def test_the_type_is_pinned_to_the_registered_name(self, schema: Any) -> None:
        with pytest.raises(ValidationError, match="type"):
            schema(type="something_else_v1")

    @pytest.mark.parametrize("schema", BOTH)
    def test_every_field_has_a_description_that_says_something(self, schema: Any) -> None:
        for name, field in schema.model_fields.items():
            assert field.description is not None, name
            assert len(field.description) > 80, name


class TestValidation:
    """A bad value is refused with the field it is in."""

    @pytest.mark.parametrize("schema", BOTH)
    @pytest.mark.parametrize("bad", ["yes", 1, 0, None])
    def test_the_constraint_flag_is_a_real_boolean(self, schema: Any, bad: object) -> None:
        with pytest.raises(ValidationError, match="respect_outcome_constraints"):
            schema(respect_outcome_constraints=bad)

    @pytest.mark.parametrize("schema", BOTH)
    def test_the_constraint_flag_can_be_turned_off(self, schema: Any) -> None:
        assert schema(respect_outcome_constraints=False).respect_outcome_constraints is False

    @pytest.mark.parametrize("schema", BOTH)
    def test_an_unknown_field_is_refused(self, schema: Any) -> None:
        with pytest.raises(ValidationError, match="surprise"):
            schema(surprise=1)

    @pytest.mark.parametrize("bad", ["sample", "all", "", 1, None])
    def test_the_candidates_rule_is_one_of_the_two(self, bad: object) -> None:
        with pytest.raises(ValidationError, match="candidates"):
            BestPosteriorMeanConfig(candidates=bad)

    @pytest.mark.parametrize("rule", ["observed", "observed_and_sample"])
    def test_both_candidate_rules_are_accepted(self, rule: str) -> None:
        assert BestPosteriorMeanConfig(candidates=rule).candidates == rule

    @pytest.mark.parametrize("bad", [0, -5, 1.5, True, "8", None])
    def test_the_sample_size_is_a_positive_whole_number(self, bad: object) -> None:
        with pytest.raises(ValidationError, match="n_candidates"):
            BestPosteriorMeanConfig(n_candidates=bad)

    def test_a_sample_of_one_is_allowed(self) -> None:
        assert BestPosteriorMeanConfig(n_candidates=1).n_candidates == 1

    def test_a_bad_sampling_setting_is_refused_with_its_path(self) -> None:
        with pytest.raises(ValidationError, match=r"sampling\.max_rounds"):
            BestPosteriorMeanConfig(sampling={"max_rounds": 0})

    def test_an_unknown_sampling_setting_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="sampling"):
            BestPosteriorMeanConfig(sampling={"nonsense": 1})

    def test_the_sampling_settings_are_those_given(self) -> None:
        config = BestPosteriorMeanConfig(sampling={"max_rounds": 3, "min_draw": 7})
        assert (config.sampling.max_rounds, config.sampling.min_draw) == (3, 7)


class TestResolvedConfiguration:
    """A study stores the configuration in full (specification 3.4, 5.11)."""

    @pytest.mark.parametrize("name", ["best_observed_v1", "best_posterior_mean_v1"])
    def test_the_entry_resolves_from_its_name_alone(self, name: str) -> None:
        resolved = resolveComponent(analysisRegistry(), {"type": name})
        assert resolved.entry.name == name
        assert resolved.entry.config_schema in BOTH

    def test_the_resolved_dictionary_writes_out_every_default(self) -> None:
        data = toResolvedConfig(BestPosteriorMeanConfig())
        assert data["type"] == "best_posterior_mean_v1"
        assert data["respect_outcome_constraints"] is True
        assert data["candidates"] == "observed"
        assert data["n_candidates"] == 1024
        assert data["sampling"] == toResolvedConfig(FeasibleSamplingConfig())
        assert set(data["sampling"]) >= {"max_rounds", "min_draw", "feasibility_tolerance"}

    def test_the_best_observed_dictionary_is_complete(self) -> None:
        assert toResolvedConfig(BestObservedConfig()) == {
            "type": "best_observed_v1",
            "respect_outcome_constraints": True,
        }

    @pytest.mark.parametrize("schema", BOTH)
    def test_the_dictionary_survives_json_and_resolves_to_itself(self, schema: Any) -> None:
        config = schema(respect_outcome_constraints=False)
        data = toResolvedConfig(config)
        loaded = json.loads(json.dumps(data))
        assert loaded == data
        again = validateConfig(schema, loaded)
        assert again == config
        assert toResolvedConfig(again) == data

    def test_a_non_default_configuration_round_trips(self) -> None:
        config = BestPosteriorMeanConfig(
            candidates="observed_and_sample",
            n_candidates=300,
            sampling={"max_rounds": 4},
            respect_outcome_constraints=False,
        )
        data = json.loads(json.dumps(toResolvedConfig(config)))
        assert validateConfig(BestPosteriorMeanConfig, data) == config

    def test_a_mistake_in_a_loaded_configuration_names_the_registry_and_the_field(
        self,
    ) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveComponent(
                analysisRegistry(), {"type": "best_posterior_mean_v1", "n_candidates": 0}
            )
        assert "n_candidates" in str(caught.value)
