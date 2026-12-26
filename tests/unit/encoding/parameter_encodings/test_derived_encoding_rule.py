"""Unit tests for `DerivedEncodingRule`, the rule of the `derived` parameter type (roadmap
task P10-04).

The encoder's own tests say what an encoded search space does with its derived parameters.
These say what the rule answers when it is asked alone, through the registry, as any code
could ask it.
"""

from __future__ import annotations

from typing import Any, Literal

import pytest
import torch

from planexs import Derived, Real
from planexs.core.resolveComponent import resolveComponent
from planexs.domain.parameters.Parameter import Parameter
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.parameter_encodings.AbstractParameterEncodingRule import (
    AbstractParameterEncodingRule,
)
from planexs.encoding.parameter_encodings.DerivedEncodingRule import DerivedEncodingRule
from planexs.encoding.parameter_encodings.parameterEncodingRegistry import (
    parameterEncodingRegistry,
)


def ruleOf(
    parameter: Parameter, dtype: torch.dtype = torch.float64
) -> AbstractParameterEncodingRule[Any]:
    """Makes the rule of a parameter the way the encoder does, from the registry entry."""
    resolved = resolveComponent(parameterEncodingRegistry(), {"type": "derived"})
    return resolved.entry.builder(resolved.config, parameter, EncoderConfig(), dtype)


def numbers(**values: float) -> dict[str, torch.Tensor]:
    """Named scalar tensors, as the encoder gives them to a computed parameter."""
    return {name: torch.tensor(value, dtype=torch.float64) for name, value in values.items()}


class TestRegistration:
    def test_the_rule_is_registered_under_the_type_name_of_a_derived_parameter(self) -> None:
        entry = parameterEncodingRegistry().lookup("derived")

        assert entry.builder == DerivedEncodingRule.fromConfig
        assert Derived("d", "a + 1", "float").toDict()["type"] == entry.name


class TestTheValue:
    def test_the_inputs_are_the_names_that_the_expression_reads(self) -> None:
        rule = ruleOf(Derived("d", "a * b + sqrt(a)", "float"))

        assert rule.input_names == frozenset({"a", "b"})

    def test_it_computes_the_expression(self) -> None:
        rule = ruleOf(Derived("d", "a * b + 1", "float"))

        number = rule.computeNumber(numbers(a=2.0, b=3.0, unused=9.0))

        assert number.shape == ()
        assert float(number) == 7.0

    @pytest.mark.parametrize(
        ("value_type", "number", "value"),
        [
            ("float", 2.5, 2.5),
            ("int", 2.6, 3),
            ("int", -0.4, 0),
            ("bool", -5.0, True),
            ("bool", 0.0, False),
        ],
    )
    def test_the_number_is_read_as_the_declared_type(
        self, value_type: Literal["float", "int", "bool"], number: float, value: object
    ) -> None:
        rule = ruleOf(Derived("d", "a + 1", value_type))

        read = rule.readNumber(number)

        assert read == value
        assert type(read) is type(value)


class TestNoColumn:
    def test_it_is_not_searched(self) -> None:
        rule = ruleOf(Derived("d", "a + 1", "float"))

        assert (rule.n_columns, rule.is_discrete_ordinal, rule.n_categories) == (0, False, 0)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["32", "64"])
    def test_the_methods_about_columns_give_empty_tensors(self, dtype: torch.dtype) -> None:
        rule = ruleOf(Derived("d", "a + 1", "float"), dtype)
        empty = torch.zeros(0, dtype=dtype)

        for tensor, shape in (
            (rule.encodeValue(1.0), (0,)),
            (rule.neutralValue(), (0,)),
            (rule.snap(empty), (0,)),
            (rule.sample(torch.rand(5)), (5, 0)),
            (rule.roundingNeighbors(empty), (1, 0)),
        ):
            assert (tuple(tensor.shape), tensor.dtype) == (shape, dtype)

    def test_there_is_no_value_to_read_from_no_column(self) -> None:
        rule = ruleOf(Derived("d", "a + 1", "float"))

        with pytest.raises(TypeError, match="'d' has no column"):
            rule.decode(torch.zeros(0, dtype=torch.float64))


class TestRefusals:
    def test_a_derived_parameter_of_strings_is_refused(self) -> None:
        with pytest.raises(ValueError, match="numeric derived"):
            ruleOf(Derived("d", "a * 2", "str"))

    def test_an_invalid_expression_is_refused(self) -> None:
        with pytest.raises(ValueError, match="power"):
            ruleOf(Derived("d", "a ^ 2", "float"))

    def test_a_parameter_that_is_not_derived_is_refused(self) -> None:
        with pytest.raises(TypeError, match="encodes a Derived"):
            ruleOf(Real("x", 0.0, 1.0))
