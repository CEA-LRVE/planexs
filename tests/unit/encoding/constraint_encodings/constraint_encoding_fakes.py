"""Toy constraint types for the tests of the `constraint_encoding` kind.

A constraint type is made of two registrations: the domain constraint, in the `constraint`
kind, and its encoding rule, in the `constraint_encoding` kind. The toys here are the smallest
that show what `EncodedConstraints` does with a rule it has never heard of: a floor on one
parameter, stated by a linear row, by a callable or by rejection alone. Kept in a module of its
own and not in `conftest.py`, so that the test files can import what is not a fixture.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal

import torch
from pydantic import Field
from torch import Tensor

from planexs.core.ComponentConfig import ComponentConfig
from planexs.domain.constraints.Constraint import Constraint
from planexs.domain.constraints.registerConstraint import registerConstraint
from planexs.encoding.constraint_encodings.AbstractConstraintEncodingRule import (
    AbstractConstraintEncodingRule,
    LinearRow,
)
from planexs.encoding.constraint_encodings.registerConstraintEncoding import (
    registerConstraintEncoding,
)

#: The name that the toy type and its rule are registered under.
FLOOR = "toy_floor_v1"


class FloorConfig(ComponentConfig):
    """The stored form of a `Floor`."""

    type: Literal["toy_floor_v1"] = Field(default=FLOOR, description="The name.")
    name: str = Field(description="The parameter.")
    floor: float = Field(description="The value that the parameter must reach.")


class Floor(Constraint):
    """`name >= floor`, on natural values."""

    name: str
    floor: float

    def __init__(self, name: str, floor: float) -> None:
        super().__init__(name=name, floor=floor)

    def referencedNames(self) -> frozenset[str]:
        return frozenset({self.name})

    def violation(self, parameters: Mapping[str, object]) -> float:
        value = parameters[self.name]
        assert isinstance(value, (int, float))
        return max(0.0, self.floor - value)

    def toDict(self) -> dict[str, Any]:
        return {"type": FLOOR, "name": self.name, "floor": self.floor}


class FloorEncodingConfig(ComponentConfig):
    """The toy rule has no setting."""

    type: Literal["toy_floor_v1"] = Field(default=FLOOR, description="The name.")


class FloorRule(AbstractConstraintEncodingRule[FloorEncodingConfig]):
    """What the toy rules share: the parameter's column and the floor in its unit values."""

    optimizer_needs = frozenset({"constraints:linear"})

    @property
    def column(self) -> int:
        """The column of the parameter."""
        encoding = self.encoder.getEncoding(self._floor.name)
        assert encoding is not None
        return encoding.column

    @property
    def unit_floor(self) -> float:
        """The floor, as a value of the unit column of a linearly scaled range."""
        encoding = self.encoder.getEncoding(self._floor.name)
        assert encoding is not None
        return (self._floor.floor - encoding.lower) / (encoding.upper - encoding.lower)

    @property
    def _floor(self) -> Floor:
        assert isinstance(self.constraint, Floor)
        return self.constraint


class RowFloorRule(FloorRule):
    """The floor as one linear row, measured as the contract gives it."""

    @property
    def inequality_rows(self) -> list[LinearRow]:
        return [
            (
                torch.tensor([self.column], dtype=torch.long),
                torch.ones(1, dtype=self.encoder.dtype),
                self.unit_floor,
            )
        ]


class CallableFloorRule(FloorRule):
    """The floor as one callable, measured as the contract gives it."""

    optimizer_needs = frozenset({"constraints:nonlinear"})

    @property
    def nonlinear_functions(self) -> list[Callable[[Tensor], Tensor]]:
        column, floor = self.column, self.unit_floor
        return [lambda x: x[..., column] - floor]


class RejectionFloorRule(FloorRule):
    """The floor with no encoded form: the rule only says how far a point is from it."""

    def violation(self, x: Tensor) -> Tensor:
        return (self.unit_floor - x[..., self.column]).clamp_min(0.0)


class SilentFloorRule(FloorRule):
    """A rule that states nothing at all: no form, and no measure of its own."""


def registerFloor(rule: type[FloorRule] = RowFloorRule) -> None:
    """Registers the toy type and `rule` as its encoding. Call it inside a test that uses
    `isolatedConstraintEncodingKind`: a registered name is permanent.
    """
    registerConstraint(FLOOR, config=FloorConfig, description="A floor, for tests.")(Floor)
    registerConstraintEncoding(
        FLOOR, config=FloorEncodingConfig, description="A floor, for tests."
    )(rule)
