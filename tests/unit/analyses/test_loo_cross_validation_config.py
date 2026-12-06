"""Unit tests for `LooCrossValidationConfig` (roadmap task P7-07, specification 3.4, 5.12).

What is tested: the defaults and the reasons written for them, what the schema refuses, and the
round trips. The coverage levels as configuration are part of the card.
"""

from __future__ import annotations

import json

import pytest
from loo_fakes import buildLoo, makeProblem
from pydantic import ValidationError

from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.LooCrossValidationConfig import LooCrossValidationConfig
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.validateConfig import validateConfig


class TestDefaults:
    def test_they_are_written_in_the_schema(self) -> None:
        config = LooCrossValidationConfig()

        assert config.coverage_levels == [0.5, 0.9, 0.95]
        assert config.data_match_tolerance == 1e-5

    def test_each_instance_has_levels_of_its_own(self) -> None:
        first = LooCrossValidationConfig()
        first.coverage_levels.append(0.99)

        assert LooCrossValidationConfig().coverage_levels == [0.5, 0.9, 0.95]

    def test_the_type_is_pinned_to_the_registered_name(self) -> None:
        assert LooCrossValidationConfig().type == "loo_cross_validation_v1"
        with pytest.raises(ValidationError):
            LooCrossValidationConfig(type="loo_cross_validation_v2")  # type: ignore[arg-type]

    def test_it_is_a_component_configuration_whose_every_field_is_described(self) -> None:
        assert issubclass(LooCrossValidationConfig, ComponentConfig)
        for name, field in LooCrossValidationConfig.model_fields.items():
            assert field.description, name

    @pytest.mark.parametrize("name", ["coverage_levels", "data_match_tolerance"])
    def test_each_policy_value_says_what_its_default_is_and_why(self, name: str) -> None:
        description = LooCrossValidationConfig.model_fields[name].description

        assert description is not None
        assert "The default is" in description, name


class TestWhatIsRefused:
    @pytest.mark.parametrize(
        "levels",
        [[], [0.0], [1.0], [-0.5], [1.5], [0.5, float("nan")], [float("inf")], [0.9, 0.9]],
        ids=["none", "zero", "one", "negative", "above one", "nan", "infinite", "twice"],
    )
    def test_bad_coverage_levels(self, levels: list[float]) -> None:
        with pytest.raises(ConfigError, match="coverage_levels"):
            validateConfig(LooCrossValidationConfig, {"coverage_levels": levels})

    def test_a_repeated_level_is_named(self) -> None:
        with pytest.raises(ConfigError, match=r"\[0\.9\] repeat"):
            validateConfig(LooCrossValidationConfig, {"coverage_levels": [0.9, 0.5, 0.9]})

    @pytest.mark.parametrize("tolerance", [-1e-9, float("nan"), float("inf")])
    def test_a_bad_tolerance(self, tolerance: float) -> None:
        with pytest.raises(ConfigError, match="data_match_tolerance"):
            validateConfig(LooCrossValidationConfig, {"data_match_tolerance": tolerance})

    def test_an_unknown_field(self) -> None:
        with pytest.raises(ConfigError, match="levels"):
            validateConfig(LooCrossValidationConfig, {"levels": [0.5]})


class TestItIsConfiguration:
    def test_values_can_be_set_from_a_mapping_like_a_file_gives(self) -> None:
        resolved = resolveComponent(
            analysisRegistry(),
            {
                "type": "loo_cross_validation_v1",
                "coverage_levels": [0.8],
                "data_match_tolerance": 0.0,
            },
        )

        assert resolved.config.coverage_levels == [0.8]
        assert resolved.config.data_match_tolerance == 0.0

    def test_the_analysis_has_the_configuration_it_was_built_from(self) -> None:
        analysis = buildLoo(makeProblem(), coverage_levels=[0.25, 0.75])

        assert analysis.config.coverage_levels == [0.25, 0.75]

    def test_it_round_trips_through_json_with_every_default_written_out(self) -> None:
        config = LooCrossValidationConfig(coverage_levels=[0.1, 0.99])

        written = json.loads(config.model_dump_json())

        assert written == {
            "type": "loo_cross_validation_v1",
            "coverage_levels": [0.1, 0.99],
            "data_match_tolerance": 1e-5,
        }
        assert validateConfig(LooCrossValidationConfig, written) == config
