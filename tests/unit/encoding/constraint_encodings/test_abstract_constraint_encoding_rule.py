"""Unit tests for what the contract of the `constraint_encoding` kind gives a rule by
default: an empty encoded form and a violation that measures the form (roadmap task P10-05).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch
from constraint_encoding_fakes import (
    Floor,
    FloorEncodingConfig,
    FloorRule,
    SilentFloorRule,
)
from torch import Tensor

from planexs import Real, SearchSpace
from planexs.encoding.constraint_encodings.AbstractConstraintEncodingRule import LinearRow
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder


def build(rule: type[FloorRule]) -> FloorRule:
    """A rule over two unit reals `a` and `b`, about the constraint `a >= 0.5`."""
    encoder = SearchSpaceEncoder(SearchSpace([Real("a", 0.0, 1.0), Real("b", 0.0, 1.0)]))
    return rule(FloorEncodingConfig(), Floor("a", 0.5), encoder)


def row(coefficients: list[float], rhs: float) -> LinearRow:
    """A linear row over the two columns."""
    return (torch.tensor([0, 1]), torch.tensor(coefficients, dtype=torch.float64), rhs)


def points(*rows: list[float]) -> Tensor:
    """Encoded points."""
    return torch.tensor(rows, dtype=torch.float64)


class Stated(FloorRule):
    """A rule that states the rows and callables that a test gives it."""

    inequalities: tuple[LinearRow, ...] = ()
    equalities: tuple[LinearRow, ...] = ()
    functions: tuple[Callable[[Tensor], Tensor], ...] = ()

    @property
    def inequality_rows(self) -> list[LinearRow]:
        return list(self.inequalities)

    @property
    def equality_rows(self) -> list[LinearRow]:
        return list(self.equalities)

    @property
    def nonlinear_functions(self) -> list[Callable[[Tensor], Tensor]]:
        return list(self.functions)


class TestWhatARuleSaysByDefault:
    def test_it_keeps_what_it_is_made_from(self) -> None:
        rule = build(SilentFloorRule)

        assert rule.config == FloorEncodingConfig()
        assert rule.constraint == Floor("a", 0.5)
        assert rule.encoder.range_names == ["a", "b"]

    def test_it_has_no_row_and_no_callable(self) -> None:
        rule = build(SilentFloorRule)

        assert rule.inequality_rows == []
        assert rule.equality_rows == []
        assert rule.nonlinear_functions == []

    def test_a_rule_with_nothing_to_measure_does_not_pass_every_point(self) -> None:
        with pytest.raises(NotImplementedError, match="override violation"):
            build(SilentFloorRule).violation(points([0.1, 0.1]))


class TestTheViolationOfAnInequalityRow:
    def test_it_is_the_shortfall_over_the_scale_of_the_coefficients(self) -> None:
        class Rule(Stated):
            inequalities = (row([3.0, 1.0], 2.0),)  # 3a + b >= 2, scale 4

        violation = build(Rule).violation(points([1.0, 0.0], [0.0, 0.0], [0.4, 0.4]))

        assert violation.tolist() == pytest.approx([0.0, 0.5, 0.1])

    def test_the_scale_is_the_bound_when_it_is_the_largest(self) -> None:
        class Rule(Stated):
            inequalities = (row([1.0, 1.0], 8.0),)

        assert build(Rule).violation(points([0.0, 0.0])).tolist() == [1.0]

    def test_the_scale_is_at_least_one(self) -> None:
        class Rule(Stated):
            inequalities = (row([0.1, 0.1], 0.1),)

        assert build(Rule).violation(points([0.0, 0.0])).tolist() == pytest.approx([0.1])


class TestTheViolationOfTheRestOfTheForm:
    def test_an_equality_row_is_violated_on_both_sides(self) -> None:
        class Rule(Stated):
            equalities = (row([1.0, 1.0], 1.0),)  # a + b == 1, scale 2

        violation = build(Rule).violation(points([0.5, 0.5], [0.0, 0.0], [1.0, 1.0]))

        assert violation.tolist() == pytest.approx([0.0, 0.5, 0.5])

    def test_a_callable_is_violated_by_how_far_below_zero_it_is(self) -> None:
        class Rule(Stated):
            functions = (lambda x: x[..., 0] - 0.5,)

        violation = build(Rule).violation(points([0.75, 0.0], [0.25, 0.0]))

        assert violation.tolist() == pytest.approx([0.0, 0.25])

    def test_an_undefined_callable_is_infinitely_violated(self) -> None:
        class Rule(Stated):
            functions = (lambda x: torch.sqrt(x[..., 0] - 0.5),)

        violation = build(Rule).violation(points([0.25, 0.0]))

        assert math.isinf(float(violation[0]))

    def test_the_worst_of_the_whole_form_counts(self) -> None:
        class Rule(Stated):
            inequalities = (row([1.0, 0.0], 0.1), row([0.0, 1.0], 0.9))
            equalities = (row([1.0, 1.0], 0.2),)
            functions = (lambda x: x[..., 0] - 0.3,)

        # At the origin: the rows are short by 0.1 and 0.9, the equality by 0.2 / 2, the
        # callable by 0.3.
        assert build(Rule).violation(points([0.0, 0.0])).tolist() == pytest.approx([0.9])

    def test_the_batch_shape_and_the_precision_are_those_of_the_points(self) -> None:
        class Rule(Stated):
            functions = (lambda x: x[..., 0],)

        x = torch.zeros(3, 4, 2, dtype=torch.float64)

        violation = build(Rule).violation(x)

        assert violation.shape == (3, 4)
        assert violation.dtype == torch.float64
