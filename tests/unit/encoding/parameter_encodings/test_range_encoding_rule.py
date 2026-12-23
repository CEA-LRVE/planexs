"""Unit tests for `RangeEncodingRule`, the rule of the `range` parameter type.

The encoder's own tests say what an encoded search space does with its ranges. These say what
the rule answers when it is asked alone, through the registry, as any code could ask it.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

from planexs import Categorical, Integer, Range, Real
from planexs.core.resolveComponent import resolveComponent
from planexs.domain.parameters.Parameter import Parameter
from planexs.domain.parameters.ParameterValueError import ParameterValueError
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.parameter_encodings.AbstractParameterEncodingRule import (
    AbstractParameterEncodingRule,
)
from planexs.encoding.parameter_encodings.parameterEncodingRegistry import (
    parameterEncodingRegistry,
)
from planexs.encoding.parameter_encodings.RangeEncodingRule import RangeEncodingRule


def ruleOf(
    parameter: Parameter,
    options: EncoderConfig | None = None,
    dtype: torch.dtype = torch.float64,
) -> AbstractParameterEncodingRule[Any]:
    """Makes the rule of a parameter the way the encoder does, from the registry entry."""
    resolved = resolveComponent(parameterEncodingRegistry(), {"type": "range"})
    return resolved.entry.builder(
        resolved.config, parameter, EncoderConfig() if options is None else options, dtype
    )


def column(*values: float) -> torch.Tensor:
    """A point of one column."""
    return torch.tensor(values, dtype=torch.double)


class TestRegistration:
    def test_the_rule_is_registered_under_the_type_name_of_a_range(self) -> None:
        entry = parameterEncodingRegistry().lookup("range")

        assert entry.builder == RangeEncodingRule.fromConfig
        assert Real("x", 0.0, 1.0).toDict()["type"] == entry.name


class TestLayout:
    def test_it_is_one_column_and_a_continuous_range_is_not_ordinal(self) -> None:
        rule = ruleOf(Real("x", -2.0, 3.0))

        assert (rule.n_columns, rule.is_discrete_ordinal) == (1, False)

    @pytest.mark.parametrize(
        "parameter",
        [Integer("n", 1, 8), Real("t", 0.0, 1.0, step_size=0.25)],
        ids=["integer", "step"],
    )
    def test_a_range_with_a_grid_is_ordinal(self, parameter: Parameter) -> None:
        assert ruleOf(parameter).is_discrete_ordinal

    def test_the_layout_record_holds_the_bounds_the_scale_and_the_grid(self) -> None:
        rule = ruleOf(Range("n", (1.5, 90.5), "int", scaling="log"))

        record = rule.describeLayout(4)

        assert (record.name, record.kind, record.column, record.n_columns) == (
            "n",
            "range",
            4,
            1,
        )
        assert (record.lower, record.upper, record.step) == (2.0, 90.0, 1.0)
        assert record.log_scale and record.is_int and record.is_discrete_ordinal

    def test_an_integer_range_without_two_integers_is_refused(self) -> None:
        with pytest.raises(ValueError, match="two distinct integers"):
            ruleOf(Range("r", (0.2, 0.8), parameter_type="int"))

    def test_a_parameter_that_is_not_a_range_is_refused(self) -> None:
        with pytest.raises(TypeError, match=r"encodes a Range.*'kind' is a 'Categorical'"):
            ruleOf(Categorical("kind", ["a", "b"]))


class TestValues:
    def test_a_value_is_placed_between_the_bounds(self) -> None:
        assert ruleOf(Real("x", 10.0, 20.0)).encodeValue(12.5).tolist() == [0.25]

    def test_a_log_range_places_a_value_by_its_logarithm(self) -> None:
        encoded = ruleOf(Real("lr", 1e-4, 1e-2, scaling="log")).encodeValue(1e-3)

        assert encoded.tolist() == pytest.approx([0.5])

    def test_a_value_outside_the_bounds_is_put_on_the_nearest_one(self) -> None:
        rule = ruleOf(Real("x", 10.0, 20.0))

        assert rule.encodeValue(99.0).tolist() == [1.0]
        assert rule.encodeValue(-99.0).tolist() == [0.0]

    @pytest.mark.parametrize("value", ["warm", None], ids=["string", "none"])
    def test_a_value_that_is_not_a_number_is_refused_by_name(self, value: Any) -> None:
        with pytest.raises(ParameterValueError, match="range 'x' is not a number"):
            ruleOf(Real("x", 0.0, 1.0)).encodeValue(value)

    def test_the_neutral_value_is_the_middle_of_the_column(self) -> None:
        assert ruleOf(Integer("n", 1, 8)).neutralValue().tolist() == [0.5]

    def test_decoding_gives_an_integer_for_an_integer_range(self) -> None:
        value = ruleOf(Integer("n", 2, 9)).decode(column(0.49))

        assert (value, type(value)) == (5, int)

    def test_decoding_a_step_gives_the_grid_value_and_not_its_rounding_error(self) -> None:
        value = ruleOf(Real("t", 0.0, 1.0, step_size=0.1)).decode(column(0.3))

        assert value == 0.3

    def test_decoding_a_continuous_range_keeps_the_value_inside_the_bounds(self) -> None:
        rule = ruleOf(Real("x", 1e-5, 1e-1, scaling="log"))

        assert rule.decode(column(0.0)) == 1e-5
        assert rule.decode(column(7.0)) == 1e-1


class TestSnap:
    def test_a_continuous_range_is_only_clipped(self) -> None:
        rule = ruleOf(Real("x", 0.0, 1.0))

        assert rule.snap(torch.tensor([[-1.0], [0.3], [2.0]])).tolist() == [
            [0.0],
            [pytest.approx(0.3)],
            [1.0],
        ]

    def test_a_grid_rounds_to_the_nearest_point_and_leaves_its_input_alone(self) -> None:
        rule = ruleOf(Integer("n", 0, 4))
        relaxed = torch.tensor([[0.3], [0.9]], dtype=torch.double)

        snapped = rule.snap(relaxed)

        assert snapped.tolist() == [[0.25], [1.0]]
        assert relaxed.tolist() == [[0.3], [0.9]]

    def test_the_grid_tolerance_keeps_the_last_point_of_a_grid(self) -> None:
        parameter = Real("t", 0.0, 0.3, step_size=0.1)

        kept = ruleOf(parameter).decode(column(1.0))
        lost = ruleOf(parameter, EncoderConfig(grid_tolerance=0.0)).decode(column(1.0))

        assert (kept, lost) == (0.3, 0.2)


class TestSampling:
    @pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["f64", "f32"])
    def test_a_draw_is_its_own_encoding_in_the_dtype_of_the_rule(
        self, dtype: torch.dtype
    ) -> None:
        points = ruleOf(Integer("n", 0, 4), dtype=dtype).sample(torch.tensor([0.0, 0.3]))

        assert points.dtype is dtype
        assert points.shape == (2, 1)
        assert points[:, 0].tolist() == [0.0, pytest.approx(0.3)]


class TestRoundingNeighbors:
    def test_a_point_between_two_grid_points_has_both_in_increasing_order(self) -> None:
        neighbors = ruleOf(Integer("n", 0, 4)).roundingNeighbors(column(0.3))

        assert neighbors.tolist() == [[0.25], [0.5]]

    def test_a_point_on_the_grid_has_itself_alone(self) -> None:
        neighbors = ruleOf(Integer("n", 0, 4)).roundingNeighbors(column(0.75))

        assert neighbors.tolist() == [[0.75]]

    def test_a_range_without_a_grid_gives_the_clipped_point(self) -> None:
        neighbors = ruleOf(Real("x", 0.0, 1.0)).roundingNeighbors(column(1.4))

        assert neighbors.tolist() == [[1.0]]


class TestNaturalValues:
    def test_they_follow_the_bounds_without_rounding_and_carry_a_gradient(self) -> None:
        rule = ruleOf(Integer("n", 2, 12))
        points = torch.tensor([[0.0], [0.33]], dtype=torch.double, requires_grad=True)

        values = rule.toNatural(points)
        values.sum().backward()

        assert values.tolist() == pytest.approx([2.0, 5.3])
        assert points.grad is not None
        assert points.grad.tolist() == [[10.0], [10.0]]

    def test_a_log_range_is_exponential_in_the_column(self) -> None:
        rule = ruleOf(Real("lr", 1e-4, 1e-2, scaling="log"))

        assert rule.toNatural(column(0.5)).item() == pytest.approx(1e-3)
