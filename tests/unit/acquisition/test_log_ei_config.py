"""Unit tests for the configuration schema of `log_ei_v1` (roadmap task P5-02, specification
3.4, 5.12, 10.8)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

import planexs.acquisition  # noqa: F401  (registers the acquisition)
from planexs.acquisition.acquisitionRegistry import acquisitionRegistry
from planexs.acquisition.LogEIConfig import LogEIConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig


def resolve(mapping: dict[str, Any]) -> LogEIConfig:
    """The configuration that the registry resolves a mapping to."""
    config = resolveComponent(acquisitionRegistry(), mapping).config
    assert isinstance(config, LogEIConfig)
    return config


class TestDefaults:
    def test_the_type_is_the_registered_name(self) -> None:
        assert LogEIConfig().type == "log_ei_v1"

    def test_the_incumbent_is_the_best_observed_value_by_default(self) -> None:
        assert LogEIConfig().incumbent == "best_observed"

    def test_a_mapping_with_only_a_type_gets_every_default(self) -> None:
        assert resolve({"type": "log_ei_v1"}).incumbent == "best_observed"


class TestTheIncumbentRule:
    @pytest.mark.parametrize("rule", ["best_observed", "best_posterior_mean"])
    def test_both_rules_are_accepted(self, rule: str) -> None:
        assert resolve({"type": "log_ei_v1", "incumbent": rule}).incumbent == rule

    @pytest.mark.parametrize("rule", ["best", "mean", "BEST_OBSERVED", "", None, 3])
    def test_any_other_value_is_rejected_with_the_field_path(self, rule: object) -> None:
        with pytest.raises(ConfigError) as caught:
            resolve({"type": "log_ei_v1", "incumbent": rule})

        assert caught.value.field_path == "incumbent"
        assert "incumbent" in caught.value.message

    def test_the_message_for_a_wrong_rule_lists_the_rules(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolve({"type": "log_ei_v1", "incumbent": "typo"})

        assert "best_observed" in caught.value.message
        assert "best_posterior_mean" in caught.value.message


class TestStrictness:
    def test_an_unknown_field_is_rejected(self) -> None:
        with pytest.raises(ConfigError, match="Unknown field") as caught:
            resolve({"type": "log_ei_v1", "beta": 2.0})

        assert caught.value.field_path == "beta"

    def test_the_type_is_pinned_to_the_registered_name(self) -> None:
        with pytest.raises(ValidationError):
            LogEIConfig(type="log_ei_v2")  # type: ignore[arg-type]

    def test_the_type_of_the_entry_is_pinned_too(self) -> None:
        assert acquisitionRegistry().lookup("log_ei_v1").config_schema is LogEIConfig


class TestResolvedConfiguration:
    def test_the_resolved_form_holds_every_default_written_out(self) -> None:
        resolved = toResolvedConfig(resolve({"type": "log_ei_v1"}))

        assert resolved == {"type": "log_ei_v1", "incumbent": "best_observed"}

    def test_the_resolved_form_survives_json(self) -> None:
        config = resolve({"type": "log_ei_v1", "incumbent": "best_posterior_mean"})
        resolved = toResolvedConfig(config)

        assert json.loads(json.dumps(resolved)) == resolved

    def test_resolving_the_resolved_form_gives_an_equal_configuration(self) -> None:
        config = resolve({"type": "log_ei_v1", "incumbent": "best_posterior_mean"})

        rebuilt = validateConfig(LogEIConfig, toResolvedConfig(config))

        assert rebuilt == config
        assert toResolvedConfig(rebuilt) == toResolvedConfig(config)


class TestDocumentation:
    def test_every_field_is_described(self) -> None:
        for name, field in LogEIConfig.model_fields.items():
            assert field.description, f"the field {name!r} has no description"

    def test_the_description_of_the_incumbent_names_both_rules_and_the_default(self) -> None:
        description = LogEIConfig.model_fields["incumbent"].description or ""

        assert "'best_observed'" in description
        assert "'best_posterior_mean'" in description
        assert "default" in description
