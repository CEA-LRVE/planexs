"""Unit tests for `LevelSetResolvedConfig` (roadmap task P7-10, specification 3.4, 5.12).

What is tested: the schema and the reasons written for it, which fields have a default and
which do not (the threshold has none, and the description says why), what it accepts and
refuses, the nested estimate (its default, its own settings, the path of a mistake inside
it), and the round trips. The threshold, the estimate and the low-data rule are policy
values, so they are configuration and each has a description.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

import planexs.stopping  # noqa: F401
from planexs.analyses.LevelSetEstimateConfig import LevelSetEstimateConfig
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.stopping.LevelSetResolvedConfig import LevelSetResolvedConfig
from planexs.stopping.stoppingRegistry import stoppingRegistry


def resolve(**fields: Any) -> LevelSetResolvedConfig:
    """The configuration of the registered criterion, resolved the way a study resolves it."""
    data: dict[str, Any] = {"type": "level_set_resolved_v1", **fields}
    config = resolveComponent(stoppingRegistry(), data).config
    assert isinstance(config, LevelSetResolvedConfig)
    return config


class TestTheSchema:
    def test_it_is_a_component_configuration_whose_every_field_is_described(self) -> None:
        assert issubclass(LevelSetResolvedConfig, ComponentConfig)
        for name, field in LevelSetResolvedConfig.model_fields.items():
            assert field.description, name

    def test_the_type_is_pinned_to_the_registered_name(self) -> None:
        assert LevelSetResolvedConfig(uncertain_fraction_threshold=0.1).type == (
            "level_set_resolved_v1"
        )
        with pytest.raises(ValidationError):
            LevelSetResolvedConfig(
                type="level_set_resolved_v2",  # type: ignore[arg-type]
                uncertain_fraction_threshold=0.1,
            )

    def test_the_threshold_has_no_default_and_the_description_says_why(self) -> None:
        field = LevelSetResolvedConfig.model_fields["uncertain_fraction_threshold"]

        assert field.is_required()
        assert field.description is not None
        assert "It has no default" in field.description
        assert "number of parameters" in field.description

    def test_the_description_of_the_threshold_says_strictly_below_and_what_counts_as_uncertain(
        self,
    ) -> None:
        description = LevelSetResolvedConfig.model_fields[
            "uncertain_fraction_threshold"
        ].description

        assert description is not None
        assert "strictly below" in description
        assert "exactly equal to it continues" in description
        assert "band_width" in description

    def test_the_low_data_rule_defaults_to_the_safe_side_and_the_description_says_so(
        self,
    ) -> None:
        field = LevelSetResolvedConfig.model_fields["stop_on_low_data_fit"]

        assert field.default is False
        assert field.description is not None
        assert "safe side" in field.description
        assert "low_data_threshold" in field.description

    def test_the_estimate_is_a_component_of_the_analysis_kind_with_a_documented_default(
        self,
    ) -> None:
        field = LevelSetResolvedConfig.model_fields["estimate"]

        assert field.description is not None
        assert "'level_set_estimate_v1'" in field.description
        assert "Study.analyze" in field.description


class TestTheThreshold:
    @pytest.mark.parametrize("value", [0.5, 0.02, 1.0, 1, 1e-9])
    def test_a_share_above_zero_and_at_most_one_is_accepted(self, value: float) -> None:
        assert (
            resolve(uncertain_fraction_threshold=value).uncertain_fraction_threshold == value
        )

    def test_an_integer_one_is_read_as_the_float_one(self) -> None:
        threshold = resolve(uncertain_fraction_threshold=1).uncertain_fraction_threshold

        assert isinstance(threshold, float)

    @pytest.mark.parametrize(
        "value",
        [0, 0.0, -0.1, 1.0000001, 2, math.nan, math.inf, -math.inf, True, "0.1", None, [0.1]],
    )
    def test_anything_else_is_refused_with_the_path_of_the_field(self, value: Any) -> None:
        with pytest.raises(ConfigError) as raised:
            resolve(uncertain_fraction_threshold=value)

        assert raised.value.field_path == "uncertain_fraction_threshold"

    def test_a_missing_threshold_is_refused_at_the_field(self) -> None:
        with pytest.raises(ConfigError) as raised:
            resolve()

        assert raised.value.field_path == "uncertain_fraction_threshold"


class TestTheEstimate:
    def test_it_defaults_to_the_level_set_estimate_with_its_own_defaults(self) -> None:
        config = resolve(uncertain_fraction_threshold=0.1)

        assert isinstance(config.estimate, LevelSetEstimateConfig)
        assert config.estimate == LevelSetEstimateConfig()

    def test_its_own_settings_are_those_of_the_analysis(self) -> None:
        config = resolve(
            uncertain_fraction_threshold=0.1,
            estimate={"type": "level_set_estimate_v1", "band_width": 1.0},
        )

        assert isinstance(config.estimate, LevelSetEstimateConfig)
        assert config.estimate.band_width == 1.0

    def test_a_mistake_inside_it_carries_the_whole_path(self) -> None:
        with pytest.raises(ConfigError) as raised:
            resolve(
                uncertain_fraction_threshold=0.1,
                estimate={"type": "level_set_estimate_v1", "band_width": -1.0},
            )

        assert raised.value.field_path == "estimate.band_width"

    def test_an_unknown_analysis_is_refused_and_the_names_that_exist_are_listed(self) -> None:
        with pytest.raises(ConfigError) as raised:
            resolve(
                uncertain_fraction_threshold=0.1, estimate={"type": "level_set_estimat_v1"}
            )

        assert raised.value.field_path == "estimate.type"
        assert "level_set_estimate_v1" in str(raised.value)

    def test_a_criterion_is_not_an_analysis(self) -> None:
        with pytest.raises(ConfigError) as raised:
            resolve(
                uncertain_fraction_threshold=0.1,
                estimate={"type": "max_trials_v1", "n_trials": 3},
            )

        assert raised.value.field_path == "estimate.type"

    def test_two_configurations_do_not_share_the_default_estimate(self) -> None:
        first = resolve(uncertain_fraction_threshold=0.1)
        second = resolve(uncertain_fraction_threshold=0.1)

        assert first.estimate is not second.estimate


class TestTheOtherField:
    @pytest.mark.parametrize("value", ["yes", 1, 0, None])
    def test_the_low_data_rule_is_a_real_boolean(self, value: Any) -> None:
        with pytest.raises(ConfigError) as raised:
            resolve(uncertain_fraction_threshold=0.1, stop_on_low_data_fit=value)

        assert raised.value.field_path == "stop_on_low_data_fit"

    def test_an_unknown_field_is_refused_and_named(self) -> None:
        with pytest.raises(ConfigError) as raised:
            resolve(uncertain_fraction_threshold=0.1, band_width=1.0)

        assert raised.value.field_path == "band_width"


class TestTheRoundTrips:
    def test_the_resolved_form_writes_every_default_including_the_nested_ones(self) -> None:
        resolved = toResolvedConfig(resolve(uncertain_fraction_threshold=0.05))

        assert resolved["type"] == "level_set_resolved_v1"
        assert resolved["uncertain_fraction_threshold"] == 0.05
        assert resolved["stop_on_low_data_fit"] is False
        assert resolved["estimate"] == toResolvedConfig(LevelSetEstimateConfig())
        assert resolved["estimate"]["type"] == "level_set_estimate_v1"
        assert len(resolved["estimate"]) > 1  # the analysis' defaults are written out

    def test_it_validates_back_to_an_equal_configuration(self) -> None:
        once = resolve(
            uncertain_fraction_threshold=0.05,
            estimate={"type": "level_set_estimate_v1", "band_width": 1.0},
            stop_on_low_data_fit=True,
        )

        again = resolve(**{k: v for k, v in toResolvedConfig(once).items() if k != "type"})

        assert again == once

    def test_it_is_json_compatible(self) -> None:
        resolved = toResolvedConfig(resolve(uncertain_fraction_threshold=0.05))

        assert json.loads(json.dumps(resolved)) == resolved

    def test_json_and_yaml_mean_the_same(self) -> None:
        data = {"type": "level_set_resolved_v1", "uncertain_fraction_threshold": 0.05}

        from_json = validateConfig(LevelSetResolvedConfig, json.loads(json.dumps(data)))
        from_yaml = validateConfig(
            LevelSetResolvedConfig, yaml.safe_load(yaml.safe_dump(data))
        )

        assert (
            from_json == from_yaml == LevelSetResolvedConfig(uncertain_fraction_threshold=0.05)
        )
