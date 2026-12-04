"""Unit tests for `nestedComponents`: the components a configuration holds, at any depth."""

from __future__ import annotations

from typing import Annotated

import pytest
from nested_config_schemas import (
    ComposedConfig,
    GpConfig,
    ImportanceConfig,
    LevelEstimateConfig,
    MaternConfig,
    MaxTrialsConfig,
    RandomConfig,
    SobolConfig,
    StudyConfig,
)
from pydantic import BaseModel, ConfigDict, Field

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ComponentOf import ComponentOf
from planexs.core.nestedComponents import nestedComponents

pytestmark = pytest.mark.usefixtures("nestedKinds")


def pairs(config: BaseModel) -> list[tuple[str, str]]:
    """The kind and the registered name of each nested component, in the order found."""
    return [(kind, found.type) for kind, found in nestedComponents(config)]


class TestWhatIsFound:
    def test_a_configuration_with_no_component_field_has_nothing_nested(self) -> None:
        assert list(nestedComponents(MaternConfig())) == []

    def test_a_component_field_gives_the_kind_of_the_field_and_the_object_it_holds(
        self,
    ) -> None:
        config = GpConfig.model_validate({"kernel": {"type": "rbf_v1"}})

        found = list(nestedComponents(config))

        assert [(kind, item.type) for kind, item in found] == [("kernel", "rbf_v1")]
        assert found[0][1] is config.kernel

    def test_components_nested_in_components_are_found_to_any_depth(self) -> None:
        config = ComposedConfig()

        assert pairs(config) == [
            ("design", "sobol_v1"),
            ("surrogate", "single_task_gp_v1"),
            ("kernel", "matern_v1"),
        ]

    def test_a_parent_comes_before_its_children_and_fields_keep_their_order(self) -> None:
        config = ComposedConfig.model_validate(
            {
                "design": {"type": "random_v1"},
                "surrogate": {"type": "single_task_gp_v1", "kernel": {"type": "rbf_v1"}},
                "analyses": [{"type": "importance_v1"}],
            }
        )

        assert [kind for kind, _ in nestedComponents(config)] == [
            "design",
            "surrogate",
            "kernel",
            "analysis",
        ]

    def test_a_list_of_components_gives_each_element(self) -> None:
        config = ComposedConfig.model_validate(
            {
                "analyses": [
                    {"type": "level_estimate_v1", "level": 0.2},
                    {"type": "importance_v1"},
                    {"type": "level_estimate_v1", "level": 0.9},
                ]
            }
        )

        analyses = [item for kind, item in nestedComponents(config) if kind == "analysis"]

        assert [type(item) for item in analyses] == [
            LevelEstimateConfig,
            ImportanceConfig,
            LevelEstimateConfig,
        ]
        assert [getattr(item, "level", None) for item in analyses] == [0.2, None, 0.9]

    def test_a_mapping_or_a_tuple_of_components_gives_each_value(self) -> None:
        class Bank(ComponentConfig):
            by_name: dict[str, Annotated[ComponentConfig, ComponentOf("kernel")]] = Field(
                description="Kernels by the name the caller gives them."
            )
            in_order: tuple[Annotated[ComponentConfig, ComponentOf("kernel")], ...] = Field(
                description="Kernels as a tuple."
            )

        bank = Bank.model_validate(
            {
                "type": "bank",
                "by_name": {"first": {"type": "rbf_v1"}, "second": {"type": "matern_v1"}},
                "in_order": [{"type": "matern_v1"}],
            }
        )

        assert pairs(bank) == [
            ("kernel", "rbf_v1"),
            ("kernel", "matern_v1"),
            ("kernel", "matern_v1"),
        ]

    def test_an_optional_component_is_found_when_set_and_absent_when_none(self) -> None:
        unset = ComposedConfig()
        configured = ComposedConfig.model_validate({"fallback": {"type": "random_v1"}})

        assert ("design", "random_v1") not in pairs(unset)
        assert pairs(configured)[-1] == ("design", "random_v1")

    def test_two_fields_of_one_kind_both_report_it(self) -> None:
        # `design` and `fallback` are different fields that hold the same kind of component.
        config = ComposedConfig.model_validate(
            {"design": {"type": "sobol_v1"}, "fallback": {"type": "random_v1"}}
        )

        designs = [
            (kind, type(item))
            for kind, item in nestedComponents(config)
            if isinstance(item, (SobolConfig, RandomConfig))
        ]

        assert designs == [("design", SobolConfig), ("design", RandomConfig)]


class TestModelsThatAreNotComponents:
    def test_a_study_level_model_is_walked_like_a_component(self) -> None:
        study = StudyConfig.model_validate(
            {
                "policy": {"type": "composed_v1"},
                "stopping": [{"type": "max_trials_v1", "n_trials": 7}],
            }
        )

        assert pairs(study) == [
            ("policy", "composed_v1"),
            ("design", "sobol_v1"),
            ("surrogate", "single_task_gp_v1"),
            ("kernel", "matern_v1"),
            ("stopping", "max_trials_v1"),
        ]

    def test_a_plain_model_inside_a_component_is_walked_as_well(self) -> None:
        class Inner(BaseModel):
            model_config = ConfigDict(extra="forbid")

            kernel: Annotated[ComponentConfig, ComponentOf("kernel")] = Field(
                description="A kernel, held by a model that is not a component."
            )

        class Outer(ComponentConfig):
            inner: Inner = Field(description="A plain model that holds a component.")

        outer = Outer.model_validate(
            {"type": "outer", "inner": {"kernel": {"type": "rbf_v1"}}}
        )

        assert pairs(outer) == [("kernel", "rbf_v1")]

    def test_a_field_without_the_marker_is_not_a_component_even_if_it_holds_one(self) -> None:
        class Loose(ComponentConfig):
            kernel: ComponentConfig = Field(description="Declared with no ComponentOf.")

        loose = Loose.model_construct(type="loose", kernel=MaternConfig())

        assert list(nestedComponents(loose)) == []

    def test_other_values_are_ignored(self) -> None:
        # `bounds` is a tuple of numbers and `type` a string: nothing in them is a component.
        assert pairs(MaxTrialsConfig()) == []
        assert pairs(ComposedConfig()) == pairs(ComposedConfig(bounds=(2.0, 3.0)))

    def test_the_walk_is_repeatable(self) -> None:
        config = ComposedConfig()

        assert pairs(config) == pairs(config)
