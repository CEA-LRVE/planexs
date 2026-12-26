"""Unit tests for the encodings of the `linear` and `nonlinear` constraint types (roadmap
task P10-05).

What they make of a search space is tested through `EncodedConstraints`
(`test_encoded_constraints.py`); here it is what a rule says of one constraint.
"""

from __future__ import annotations

import pytest
import torch

from planexs import Fixed, LinearConstraint, NonlinearConstraint, Real, SearchSpace
from planexs.encoding.constraint_encodings.LinearConstraintEncodingConfig import (
    LinearConstraintEncodingConfig,
)
from planexs.encoding.constraint_encodings.LinearConstraintEncodingRule import (
    LinearConstraintEncodingRule,
)
from planexs.encoding.constraint_encodings.NonlinearConstraintEncodingConfig import (
    NonlinearConstraintEncodingConfig,
)
from planexs.encoding.constraint_encodings.NonlinearConstraintEncodingRule import (
    NonlinearConstraintEncodingRule,
)
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder

ENCODER = SearchSpaceEncoder(
    SearchSpace([Real("x", 1.0, 11.0), Real("y", 0.0, 2.0), Fixed("k", 3.0)])
)


def linear(comparator: str) -> LinearConstraintEncodingRule:
    """The rule of `2x + y <comparator> 7`."""
    constraint = LinearConstraint({"x": 2.0, "y": 1.0}, 7.0, comparator)  # type: ignore[arg-type]
    return LinearConstraintEncodingRule(LinearConstraintEncodingConfig(), constraint, ENCODER)


def nonlinear(expression: str, bound: float) -> NonlinearConstraintEncodingRule:
    """The rule of `expression <= bound`."""
    return NonlinearConstraintEncodingRule(
        NonlinearConstraintEncodingConfig(),
        NonlinearConstraint(expression, "<=", bound),
        ENCODER,
    )


class TestTheLinearRow:
    # x = 1 + 10 u0 and y = 2 u1, so 2x + y = 2 + 20 u0 + 2 u1, and the bound moves to 5.

    def test_a_lower_bound_is_an_inequality_row(self) -> None:
        rule = linear(">=")

        [(indices, coefficients, rhs)] = rule.inequality_rows
        assert (indices.tolist(), coefficients.tolist(), rhs) == ([0, 1], [20.0, 2.0], 5.0)
        assert rule.equality_rows == []

    def test_an_upper_bound_is_the_row_negated(self) -> None:
        [(_, coefficients, rhs)] = linear("<=").inequality_rows

        assert (coefficients.tolist(), rhs) == ([-20.0, -2.0], -5.0)

    def test_an_equality_is_an_equality_row(self) -> None:
        rule = linear("=")

        [(indices, coefficients, rhs)] = rule.equality_rows
        assert (indices.tolist(), coefficients.tolist(), rhs) == ([0, 1], [20.0, 2.0], 5.0)
        assert rule.inequality_rows == []

    def test_it_has_no_callable(self) -> None:
        assert linear("<=").nonlinear_functions == []

    def test_a_list_that_is_read_does_not_change_the_rule(self) -> None:
        rule = linear("<=")

        rule.inequality_rows.clear()

        assert len(rule.inequality_rows) == 1

    def test_it_refuses_a_constraint_of_another_type(self) -> None:
        with pytest.raises(TypeError, match="encodes a LinearConstraint"):
            LinearConstraintEncodingRule(
                LinearConstraintEncodingConfig(),
                NonlinearConstraint("x", "<=", 1.0),
                ENCODER,
            )


class TestTheNonlinearCallable:
    def test_it_reads_natural_values_and_constants(self) -> None:
        rule = nonlinear("k * x", 15.0)
        point = torch.tensor([0.2, 0.0], dtype=torch.float64)  # x = 3

        [function] = rule.nonlinear_functions

        assert float(function(point)) == pytest.approx(15.0 - 9.0)
        assert rule.inequality_rows == [] and rule.equality_rows == []

    def test_its_violation_is_relative_to_the_bound(self) -> None:
        points = torch.tensor([[0.2, 0.0], [0.9, 0.0]], dtype=torch.float64)  # x = 3, 10

        assert nonlinear("x", 4.0).violation(points).tolist() == pytest.approx([0.0, 1.5])

    def test_the_scale_of_a_small_bound_is_one(self) -> None:
        points = torch.tensor([[0.2, 0.0]], dtype=torch.float64)  # x = 3

        assert nonlinear("x", 0.5).violation(points).tolist() == pytest.approx([2.5])

    def test_it_refuses_a_constraint_of_another_type(self) -> None:
        with pytest.raises(TypeError, match="encodes a NonlinearConstraint"):
            NonlinearConstraintEncodingRule(
                NonlinearConstraintEncodingConfig(),
                LinearConstraint({"x": 1.0}, 1.0, "<="),
                ENCODER,
            )
