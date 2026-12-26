"""`EncodedConstraints` over constraint types that it has never heard of (roadmap task
P10-05, specification 5.5): it asks each registered rule, and names no constraint class.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest
import torch
from constraint_encoding_fakes import (
    FLOOR,
    CallableFloorRule,
    Floor,
    FloorConfig,
    RejectionFloorRule,
    RowFloorRule,
    SilentFloorRule,
    registerFloor,
)
from torch import Tensor

from planexs import LinearConstraint, NonlinearConstraint, Real, SearchSpace
from planexs.core.KindTable import KindTable
from planexs.domain.constraints.Constraint import Constraint
from planexs.domain.constraints.constraintRegistry import constraintRegistry
from planexs.domain.constraints.registerConstraint import registerConstraint
from planexs.encoding.constraint_encodings.constraintEncodingRegistry import (
    constraintEncodingRegistry,
)
from planexs.encoding.EncodedConstraints import EncodedConstraints
from planexs.encoding.sampleFeasibleEncoded import sampleFeasibleEncoded
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder


def build(*constraints: object) -> tuple[SearchSpaceEncoder, EncodedConstraints]:
    """The constraints on two reals `a` and `b` in `[0, 10]`."""
    space = SearchSpace(
        [Real("a", 0.0, 10.0), Real("b", 0.0, 10.0)],
        constraints=list(constraints),  # type: ignore[arg-type]
    )
    encoder = SearchSpaceEncoder(space)
    return encoder, EncodedConstraints(space, encoder)


RULES = [RowFloorRule, CallableFloorRule, RejectionFloorRule]


class TestAPluginConstraintType:
    @pytest.mark.parametrize("rule", RULES)
    def test_it_is_enforced_whatever_form_its_rule_gives(
        self, rule: type, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        registerFloor(rule)
        encoder, constraints = build(Floor("b", 7.0))
        x = torch.tensor([[0.1, 0.8], [0.9, 0.6]], dtype=torch.float64)

        points = sampleFeasibleEncoded(encoder, constraints, 32, seed=0)

        assert constraints.has_constraints
        assert constraints.isFeasible(x).tolist() == [True, False]
        assert points.shape == (32, 2)
        assert bool((encoder.rawRangeValues(points)[:, 1] >= 7.0 - 1e-6).all())

    def test_its_row_is_handed_to_the_optimizers(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        registerFloor(RowFloorRule)

        _, constraints = build(Floor("b", 7.0))

        assert constraints.inequality is not None
        [(indices, coefficients, rhs)] = constraints.inequality
        assert (indices.tolist(), coefficients.tolist()) == ([1], [1.0])
        assert rhs == pytest.approx(0.7)
        assert constraints.equality is None and constraints.nonlinear is None

    def test_its_callable_is_handed_to_the_optimizers_as_intra_point(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        registerFloor(CallableFloorRule)

        _, constraints = build(Floor("b", 7.0))

        assert constraints.nonlinear is not None
        [(function, intra_point)] = constraints.nonlinear
        assert intra_point is True
        assert float(function(torch.tensor([0.0, 0.9]))) == pytest.approx(0.2)
        assert constraints.inequality is None and constraints.equality is None

    def test_a_rule_with_no_form_still_counts_as_a_constraint(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        registerFloor(RejectionFloorRule)

        _, constraints = build(Floor("b", 7.0))

        assert constraints.inequality is None and constraints.equality is None
        assert constraints.nonlinear is None
        assert constraints.has_constraints

    def test_a_rule_that_states_nothing_passes_no_point(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        registerFloor(SilentFloorRule)
        _, constraints = build(Floor("b", 7.0))

        with pytest.raises(NotImplementedError, match="override violation"):
            constraints.isFeasible(torch.zeros(1, 2, dtype=torch.float64))


class TestSeveralConstraints:
    def test_the_rows_and_callables_keep_the_order_of_the_declarations(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        registerFloor(RowFloorRule)

        _, constraints = build(
            NonlinearConstraint("a", "<=", 9.0),
            Floor("b", 7.0),
            LinearConstraint({"a": 1.0}, 2.0, ">="),
            LinearConstraint({"a": 1.0, "b": 1.0}, 15.0, "="),
            NonlinearConstraint("b", "<=", 8.0),
        )

        assert constraints.inequality is not None and constraints.equality is not None
        assert [row[2] for row in constraints.inequality] == pytest.approx([0.7, 2.0])
        assert len(constraints.equality) == 1
        assert constraints.nonlinear is not None
        point = torch.zeros(2, dtype=torch.float64)
        assert [float(f(point)) for f, _ in constraints.nonlinear] == [9.0, 8.0]

    def test_the_violation_is_the_worst_of_the_rules(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        registerFloor(RejectionFloorRule)
        _, constraints = build(
            Floor("b", 7.0), NonlinearConstraint("a", "<=", 1.0), Floor("a", 3.0)
        )
        origin = torch.zeros(1, 2, dtype=torch.float64)
        high_a = torch.tensor([[1.0, 0.7]], dtype=torch.float64)

        assert constraints.violation(origin).tolist() == pytest.approx([0.7])
        assert constraints.violation(high_a).tolist() == pytest.approx([9.0])

    def test_a_violation_below_zero_is_read_as_none(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        class SignedFloorRule(RejectionFloorRule):
            def violation(self, x: Tensor) -> Tensor:
                return self.unit_floor - x[..., self.column]

        registerFloor(SignedFloorRule)
        _, constraints = build(Floor("b", 7.0))
        x = torch.tensor([[0.0, 1.0]], dtype=torch.float64)

        assert constraints.violation(x).tolist() == [0.0]


class TestATypeWithoutARule:
    def test_it_is_refused_naming_the_type_and_where_it_is_defined(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        registerConstraint(FLOOR, config=FloorConfig, description="No rule.")(Floor)

        with pytest.raises(TypeError) as caught:
            build(Floor("b", 7.0))

        message = str(caught.value)
        assert "constraint kind 'Floor'" in message
        assert "'toy_floor_v1'" in message
        assert "'constraint_encoding'" in message
        assert "'constraint_encoding_fakes'" in message  # the module that defines the type
        assert "registerConstraintEncoding" in message

    def test_a_subclass_under_a_name_of_its_own_needs_its_own_rule(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        class Renamed(LinearConstraint):
            def toDict(self) -> dict[str, object]:
                return {**super().toDict(), "type": "toy_renamed_v1"}

        with pytest.raises(TypeError, match="'toy_renamed_v1'"):
            build(Renamed({"a": 1.0}, 1.0, "<="))

    def test_the_built_in_types_are_looked_up_like_any_other(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        # A table that holds the domain types and no encoding: nothing is built in the class.
        table = isolatedConstraintEncodingKind
        emptied = KindTable(table.vocabulary)
        emptied.define(constraintRegistry().kind)
        emptied.define(constraintEncodingRegistry().kind)
        space = SearchSpace(
            [Real("a", 0.0, 1.0)], constraints=[LinearConstraint({"a": 1.0}, 1.0, "<=")]
        )
        encoder = SearchSpaceEncoder(space)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("planexs.core.KindTable._DEFAULT_TABLE", emptied)
            with pytest.raises(TypeError, match="'linear'"):
                EncodedConstraints(space, encoder)


def constraintClassNames() -> frozenset[str]:
    """The names of the concrete constraint classes that planexs defines."""
    found: set[str] = set()
    pending: list[type[Constraint]] = list(Constraint.__subclasses__())
    while pending:
        subclass = pending.pop()
        pending.extend(subclass.__subclasses__())
        if subclass.__module__.startswith("planexs."):
            found.add(subclass.__name__)
    return frozenset(found)


def namedClasses(source: str, names: frozenset[str]) -> set[str]:
    """Which of `names` appear in a source text as whole words."""
    return {name for name in names if re.search(rf"\b{name}\b", source)}


class TestEncodedConstraintsNamesNoConstraintClass:
    def test_the_checker_finds_a_name(self) -> None:
        names = constraintClassNames()

        assert names == {"LinearConstraint", "NonlinearConstraint"}
        assert namedClasses("isinstance(c, LinearConstraint)", names) == {"LinearConstraint"}
        assert namedClasses("LinearConstraintEncodingRule", names) == set()

    def test_its_source_names_none(self) -> None:
        source = Path(inspect.getfile(EncodedConstraints)).read_text(encoding="utf-8")

        assert namedClasses(source, constraintClassNames()) == set()
