"""Unit tests for `MaxTrialsConfig` (roadmap task P7-08, specification 3.4, 5.12).

What is tested: the schema and the reasons written for it, what it refuses, and the round
trips. The budget is a policy value, so it is configuration and it has a description.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.stopping.MaxTrialsConfig import MaxTrialsConfig
from planexs.stopping.stoppingRegistry import stoppingRegistry


class TestTheSchema:
    def test_it_is_a_component_configuration_whose_every_field_is_described(self) -> None:
        assert issubclass(MaxTrialsConfig, ComponentConfig)
        for name, field in MaxTrialsConfig.model_fields.items():
            assert field.description, name

    def test_the_type_is_pinned_to_the_registered_name(self) -> None:
        assert MaxTrialsConfig(n_trials=1).type == "max_trials_v1"
        with pytest.raises(ValidationError):
            MaxTrialsConfig(type="max_trials_v2", n_trials=1)  # type: ignore[arg-type]

    def test_the_budget_has_no_default_and_the_description_says_why(self) -> None:
        field = MaxTrialsConfig.model_fields["n_trials"]

        assert field.is_required()
        assert field.description is not None
        assert "It has no default" in field.description

    def test_the_description_says_what_counts(self) -> None:
        description = MaxTrialsConfig.model_fields["n_trials"].description

        assert description is not None
        assert "completed trials" in description
        assert "failed, abandoned or pending" in description


class TestWhatIsAccepted:
    @pytest.mark.parametrize("n_trials", [1, 2, 60, 10**6])
    def test_a_whole_number_of_one_or_more(self, n_trials: int) -> None:
        assert validateConfig(MaxTrialsConfig, {"n_trials": n_trials}).n_trials == n_trials


class TestWhatIsRefused:
    def test_a_budget_that_is_not_given(self) -> None:
        with pytest.raises(ConfigError, match="n_trials") as caught:
            validateConfig(MaxTrialsConfig, {})

        assert caught.value.field_path == "n_trials"

    @pytest.mark.parametrize(
        "value",
        [0, -1, -60, True, False, 2.5, 60.0, "60", None, [60]],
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
    def test_a_budget_that_is_not_a_whole_number_of_one_or_more(self, value: object) -> None:
        with pytest.raises(ConfigError, match="n_trials") as caught:
            validateConfig(MaxTrialsConfig, {"n_trials": value})

        assert caught.value.field_path == "n_trials"

    def test_an_unknown_field_is_named(self) -> None:
        with pytest.raises(ConfigError, match="n_trial"):
            validateConfig(MaxTrialsConfig, {"n_trials": 5, "n_trial": 6})

    def test_a_configuration_for_another_criterion(self) -> None:
        with pytest.raises(ConfigError, match="type"):
            validateConfig(MaxTrialsConfig, {"type": "no_improvement_v1", "n_trials": 5})


class TestItIsConfiguration:
    def test_values_can_be_set_from_a_mapping_like_a_file_gives(self) -> None:
        resolved = resolveComponent(
            stoppingRegistry(), {"type": "max_trials_v1", "n_trials": 7}
        )

        assert isinstance(resolved.config, MaxTrialsConfig)
        assert resolved.config.n_trials == 7

    def test_a_mapping_without_the_budget_is_refused_by_the_registry_too(self) -> None:
        with pytest.raises(ConfigError, match="n_trials"):
            resolveComponent(stoppingRegistry(), {"type": "max_trials_v1"})

    def test_it_round_trips_through_json_with_every_default_written_out(self) -> None:
        config = MaxTrialsConfig(n_trials=60)

        written = json.loads(config.model_dump_json())

        assert written == {"type": "max_trials_v1", "n_trials": 60}
        assert validateConfig(MaxTrialsConfig, written) == config

    def test_the_resolved_configuration_resolves_to_the_same_one_again(self) -> None:
        first = resolveComponent(stoppingRegistry(), {"type": "max_trials_v1", "n_trials": 60})

        stored = toResolvedConfig(first.config)
        again = resolveComponent(stoppingRegistry(), stored)

        assert stored == {"type": "max_trials_v1", "n_trials": 60}
        assert again.config == first.config
