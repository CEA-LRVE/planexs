"""Unit tests for `resolveSurrogateConfig` (roadmap task P6-14, specification 5.12)."""

from __future__ import annotations

import copy

import pytest

import planexs.surrogates  # noqa: F401
from planexs.core.ConfigError import ConfigError
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.surrogates.resolveSurrogateConfig import resolveSurrogateConfig
from planexs.surrogates.SingleTaskGPConfig import SingleTaskGPConfig


class TestResolvingAMapping:
    def test_it_gives_the_validated_configuration_of_the_registered_schema(self) -> None:
        resolved = resolveSurrogateConfig({"type": "single_task_gp_v1", "min_observations": 3})

        assert isinstance(resolved, SingleTaskGPConfig)
        assert resolved.min_observations == 3

    def test_every_default_and_nested_component_is_filled_in(self) -> None:
        resolved = toResolvedConfig(resolveSurrogateConfig({"type": "single_task_gp_v1"}))

        assert resolved["kernel"]["type"] == "botorch_default_v1"
        assert resolved["fitter"]["type"] == "map_v1"

    def test_an_unknown_type_lists_the_registered_names(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveSurrogateConfig({"type": "no_such_gp_v1"})

        assert "single_task_gp_v1" in str(caught.value)
        assert "variational_gp_classifier_v1" in str(caught.value)

    def test_a_missing_type_is_refused(self) -> None:
        with pytest.raises(ConfigError):
            resolveSurrogateConfig({"min_observations": 3})

    def test_an_unknown_field_carries_its_path(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveSurrogateConfig(
                {"type": "single_task_gp_v1", "kernel": {"type": "rbf_v1", "x": 1}}
            )

        assert caught.value.field_path == "kernel.x"

    def test_something_that_is_not_a_mapping_or_a_configuration_is_refused(self) -> None:
        with pytest.raises(ConfigError):
            resolveSurrogateConfig("single_task_gp_v1")  # type: ignore[arg-type]

    def test_the_mapping_is_not_modified(self) -> None:
        data = {"type": "single_task_gp_v1", "kernel": {"type": "rbf_v1"}}
        before = copy.deepcopy(data)

        resolveSurrogateConfig(data)

        assert data == before


class TestResolvingAConfigurationObject:
    def test_two_spellings_of_one_configuration_resolve_to_equal_results(self) -> None:
        from_mapping = resolveSurrogateConfig({"type": "single_task_gp_v1"})
        from_object = resolveSurrogateConfig(SingleTaskGPConfig())

        assert toResolvedConfig(from_mapping) == toResolvedConfig(from_object)

    def test_the_object_that_comes_back_is_a_new_one(self) -> None:
        original = SingleTaskGPConfig()

        resolved = resolveSurrogateConfig(original)

        assert resolved is not original
        assert resolved == original

    def test_a_field_changed_after_construction_is_checked(self) -> None:
        original = SingleTaskGPConfig()
        original.min_observations = 0  # pydantic does not validate assignment by default

        with pytest.raises(ConfigError) as caught:
            resolveSurrogateConfig(original)

        assert caught.value.field_path == "min_observations"
