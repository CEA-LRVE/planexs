"""Unit tests for `LevelSetEstimateConfig` (roadmap task P7-04, specification 3.4, 5.12, 10.8).

What is tested: the defaults and the reasons written for them, what the schema refuses, how a
grid is held, the nested sampling settings, and the round trips. The candidate-set size and the
band width being configuration is the third done-when box of the card.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from planexs.acquisition.StraddleConfig import StraddleConfig
from planexs.analyses.LevelSetEstimateConfig import LevelSetEstimateConfig
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.validateConfig import validateConfig
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig

COUNTS = ["n_candidates", "n_boundary_points"]


class TestDefaults:
    def test_they_are_written_in_the_schema(self) -> None:
        config = LevelSetEstimateConfig()

        assert config.band_width == 1.96
        assert config.n_candidates == 1024
        assert config.n_boundary_points == 32
        assert config.grid is None
        assert config.sampling == FeasibleSamplingConfig()

    def test_the_default_band_is_the_one_the_straddle_acquisition_searches_with(self) -> None:
        # The reason written in the field: the band that the search is drawn to is the one that
        # the estimate reports. A change of one default without the other breaks that.
        assert LevelSetEstimateConfig().band_width == StraddleConfig().beta

    def test_the_default_boundary_is_about_three_percent_of_the_default_candidates(
        self,
    ) -> None:
        config = LevelSetEstimateConfig()

        assert config.n_boundary_points / config.n_candidates == pytest.approx(0.03, abs=0.005)

    def test_the_type_is_pinned_to_the_registered_name(self) -> None:
        assert LevelSetEstimateConfig().type == "level_set_estimate_v1"
        with pytest.raises(ValidationError):
            LevelSetEstimateConfig(type="level_set_estimate_v2")  # type: ignore[arg-type]

    def test_it_is_a_component_configuration_whose_every_field_is_described(self) -> None:
        assert issubclass(LevelSetEstimateConfig, ComponentConfig)
        for name, field in LevelSetEstimateConfig.model_fields.items():
            assert field.description, name

    @pytest.mark.parametrize("name", ["band_width", "n_candidates", "n_boundary_points"])
    def test_each_policy_value_says_what_its_default_is_and_why(self, name: str) -> None:
        # The default is written in the field, with the reason for it, and nowhere else.
        description = LevelSetEstimateConfig.model_fields[name].description
        assert description is not None
        assert "default" in description, name
        assert "starting point" in description, name

    def test_the_sampling_settings_are_the_ones_of_a_study_and_not_shared(self) -> None:
        assert (
            LevelSetEstimateConfig.model_fields["sampling"].annotation
            is FeasibleSamplingConfig
        )
        assert LevelSetEstimateConfig().sampling is not LevelSetEstimateConfig().sampling


class TestTheValuesAreConfiguration:
    """The third done-when box: the candidate-set size and the band width are configuration."""

    def test_the_band_width_can_be_set(self) -> None:
        assert LevelSetEstimateConfig(band_width=3.0).band_width == 3.0

    def test_the_candidate_set_size_can_be_set(self) -> None:
        assert LevelSetEstimateConfig(n_candidates=64).n_candidates == 64

    def test_both_can_be_set_from_a_mapping_like_a_file_gives(self) -> None:
        config = validateConfig(
            LevelSetEstimateConfig,
            {"type": "level_set_estimate_v1", "band_width": 2.5, "n_candidates": 200},
        )

        assert (config.band_width, config.n_candidates) == (2.5, 200)

    def test_a_band_width_of_zero_is_allowed_and_means_no_band(self) -> None:
        assert LevelSetEstimateConfig(band_width=0.0).band_width == 0.0

    def test_an_integer_band_width_is_accepted_as_a_number(self) -> None:
        assert LevelSetEstimateConfig(band_width=2).band_width == 2.0


class TestWhatTheSchemaRefuses:
    def test_an_unknown_field_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            LevelSetEstimateConfig(beta=2.0)  # type: ignore[call-arg]

    @pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf"), float("-inf")])
    def test_a_band_width_that_is_negative_or_not_finite_is_an_error(self, bad: float) -> None:
        with pytest.raises(ValidationError) as caught:
            LevelSetEstimateConfig(band_width=bad)

        assert caught.value.errors()[0]["loc"] == ("band_width",)

    @pytest.mark.parametrize("field", COUNTS)
    def test_a_count_below_one_is_an_error(self, field: str) -> None:
        with pytest.raises(ValidationError) as caught:
            LevelSetEstimateConfig(**{field: 0})

        assert caught.value.errors()[0]["loc"] == (field,)

    @pytest.mark.parametrize("field", COUNTS)
    @pytest.mark.parametrize("bad", [2.5, True, "3"])
    def test_a_count_that_is_not_a_whole_number_is_an_error(
        self, field: str, bad: object
    ) -> None:
        with pytest.raises(ValidationError):
            LevelSetEstimateConfig(**{field: bad})

    @pytest.mark.parametrize("field", COUNTS)
    def test_a_count_of_one_is_accepted(self, field: str) -> None:
        assert getattr(LevelSetEstimateConfig(**{field: 1}), field) == 1

    def test_an_empty_grid_is_an_error(self) -> None:
        with pytest.raises(ValidationError) as caught:
            LevelSetEstimateConfig(grid=[])

        assert caught.value.errors()[0]["loc"] == ("grid",)

    def test_a_grid_point_with_no_parameter_is_an_error_that_names_its_position(self) -> None:
        with pytest.raises(ValidationError, match="position 1"):
            LevelSetEstimateConfig(grid=[{"x": 0.5}, {}])

    def test_the_error_of_a_bad_value_read_from_a_mapping_has_the_field_path(self) -> None:
        with pytest.raises(ConfigError) as caught:
            validateConfig(
                LevelSetEstimateConfig, {"type": "level_set_estimate_v1", "band_width": -1}
            )

        assert caught.value.field_path == "band_width"

    def test_the_error_of_a_bad_sampling_setting_has_the_nested_path(self) -> None:
        with pytest.raises(ConfigError) as caught:
            validateConfig(
                LevelSetEstimateConfig,
                {"type": "level_set_estimate_v1", "sampling": {"polytope_burn_in": -1}},
            )

        assert caught.value.field_path == "sampling.polytope_burn_in"


class TestTheGrid:
    def test_a_grid_keeps_the_points_and_their_order(self) -> None:
        grid = [{"x": 0.9}, {"x": 0.1}, {"x": 0.5}]

        assert LevelSetEstimateConfig(grid=grid).grid == grid

    def test_a_value_keeps_the_type_it_was_written_with(self) -> None:
        config = LevelSetEstimateConfig(grid=[{"r": 1.0, "i": 1, "f": True, "c": "a"}])

        assert config.grid is not None
        point = config.grid[0]
        assert [type(point[name]) for name in ("r", "i", "f", "c")] == [float, int, bool, str]

    def test_a_grid_with_repeated_points_is_kept_as_it_is(self) -> None:
        grid = [{"x": 0.5}, {"x": 0.5}]

        assert LevelSetEstimateConfig(grid=grid).grid == grid

    def test_a_grid_is_a_copy_the_caller_cannot_change_the_config_through(self) -> None:
        grid = [{"x": 0.5}]
        config = LevelSetEstimateConfig(grid=grid)

        grid[0]["x"] = 0.9

        assert config.grid == [{"x": 0.5}]


class TestRoundTrip:
    def test_a_configuration_survives_a_dump_and_a_load(self) -> None:
        config = LevelSetEstimateConfig(
            band_width=2.5,
            n_candidates=64,
            n_boundary_points=8,
            grid=[{"x": 0.25, "k": "a"}, {"x": 0.75, "k": "b"}],
            sampling=FeasibleSamplingConfig(polytope_burn_in=20),
        )

        assert LevelSetEstimateConfig.model_validate(config.model_dump()) == config
        assert LevelSetEstimateConfig.model_validate_json(config.model_dump_json()) == config

    def test_the_resolved_dictionary_writes_every_default_out_and_is_json(self) -> None:
        dumped = LevelSetEstimateConfig().model_dump(mode="json")

        assert set(dumped) == {
            "type",
            "band_width",
            "n_candidates",
            "sampling",
            "grid",
            "n_boundary_points",
        }
        assert dumped["grid"] is None
        assert json.loads(json.dumps(dumped)) == dumped

    def test_a_mapping_with_only_the_type_gives_every_default(self) -> None:
        config = validateConfig(LevelSetEstimateConfig, {"type": "level_set_estimate_v1"})

        assert config == LevelSetEstimateConfig()
