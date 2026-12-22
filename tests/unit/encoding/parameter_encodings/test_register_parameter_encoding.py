"""Unit tests for `registerParameterEncoding` (roadmap task P10-01, specification 5.12, 6,
10.6). Every test that registers uses `isolatedParameterEncodingKind`.
"""

from __future__ import annotations

from typing import Literal

import pytest
from parameter_encoding_fakes import ANGLE, AngleConfig, AngleRule, defineAngleRule
from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.encoding.parameter_encodings.parameterEncodingRegistry import (
    parameterEncodingRegistry,
)
from planexs.encoding.parameter_encodings.registerParameterEncoding import (
    registerParameterEncoding,
)


class OtherNameConfig(ComponentConfig):
    """A schema whose `type` is pinned to another name."""

    type: Literal["another_v1"] = Field(default="another_v1", description="The name.")


class TestRegistering:
    def test_the_entry_holds_everything_the_decorator_was_given(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        rule = defineAngleRule(
            needs=frozenset({"noise:known"}), supports=frozenset({"outputs:multi"})
        )

        entry = parameterEncodingRegistry().lookup(ANGLE)

        assert entry.name == ANGLE
        assert entry.description == "A fake angle on a circle, for tests."
        assert entry.needs == {"noise:known"}
        assert entry.supports == {"outputs:multi"}
        assert entry.config_schema is AngleConfig
        assert entry.builder == rule.fromConfig

    def test_the_class_is_returned_unchanged(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        rule = defineAngleRule()

        assert rule.__name__ == "RegisteredAngleRule"
        assert issubclass(rule, AngleRule)

    def test_a_class_that_is_not_a_rule_is_refused(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        decorate = registerParameterEncoding(ANGLE, config=AngleConfig, description="No.")

        with pytest.raises(RegistryError, match="not a subclass of"):
            decorate(int)  # type: ignore[type-var]

        assert ANGLE not in parameterEncodingRegistry()

    def test_a_schema_pinned_to_another_name_is_refused(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        decorate = registerParameterEncoding(ANGLE, config=OtherNameConfig, description="No.")

        with pytest.raises(RegistryError, match="pinned to the registered"):
            decorate(AngleRule)

        assert ANGLE not in parameterEncodingRegistry()

    def test_one_parameter_type_has_one_encoding(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        first = defineAngleRule()

        with pytest.raises(RegistryError, match="already registered"):
            defineAngleRule()

        assert parameterEncodingRegistry().lookup(ANGLE).builder == first.fromConfig

    def test_a_tag_that_is_not_in_the_vocabulary_is_refused(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        with pytest.raises(RegistryError, match="posterior:missing"):
            defineAngleRule(needs=frozenset({"posterior:missing"}))

        assert ANGLE not in parameterEncodingRegistry()


class TestConfiguration:
    def test_the_defaults_are_materialized(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        defineAngleRule()

        resolved = resolveComponent(parameterEncodingRegistry(), {"type": ANGLE})

        assert toResolvedConfig(resolved.config) == {"type": ANGLE, "n_steps": 8}

    def test_an_unknown_setting_is_refused(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        defineAngleRule()

        with pytest.raises(ConfigError, match="n_step"):
            resolveComponent(parameterEncodingRegistry(), {"type": ANGLE, "n_step": 4})
