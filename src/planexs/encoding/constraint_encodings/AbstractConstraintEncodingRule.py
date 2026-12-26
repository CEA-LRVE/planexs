"""The contract of the `constraint_encoding` kind of components."""

from __future__ import annotations

from abc import ABC
from collections.abc import Callable
from typing import ClassVar, Generic, TypeVar

import torch
from torch import Tensor

from planexs.core.ComponentConfig import ComponentConfig
from planexs.domain.constraints.Constraint import Constraint
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder

ConfigT = TypeVar("ConfigT", bound=ComponentConfig)

#: One linear row on the encoded columns, as BoTorch's optimizers and samplers take it:
#: `(indices, coefficients, rhs)`, about `sum(coefficients * x[..., indices])`. The indices are
#: of `torch.long` and the coefficients have the dtype of the encoder.
LinearRow = tuple[Tensor, Tensor, float]


class AbstractConstraintEncodingRule(ABC, Generic[ConfigT]):
    """What one constraint is on the encoded columns (specification 5.5, 6).

    Each constraint type owns its encoding rules: a concrete subclass of this class,
    registered with `registerConstraintEncoding` under the type's name (the `type` that the
    constraint's `toDict` writes), together with the configuration schema that holds its
    settings. A rule object is made for one constraint of one search space. It states the
    constraint in three ways:

    - its **encoded form**, which is what an optimizer is handed: linear rows
      (`inequality_rows`, `equality_rows`) where the constraint is linear in the encoded
      columns, and differentiable callables (`nonlinear_functions`) where it is not. The
      feasible sampler draws inside the linear rows and rejects with the rest;
    - its **violation measure** on encoded points (`violation`), which decides whether a point
      is feasible;
    - the **capability tags** that it needs an optimizer to support (`optimizer_needs`), such
      as `constraints:linear`. They are a class attribute, because the compatibility check
      asks before any search space is encoded. They are not the `needs` of the registry
      entry: the tags of the `constraints` group are registered by the optimizers layer, which
      is above this one and is not loaded when a rule is registered.

    A constraint that is linear in the encoding needs only its rows, and one that is not needs
    only its callables: the default `violation` measures whichever it has. A constraint with
    neither is enforced by rejection alone (the sampler, and the check that every optimizer
    makes on what it returns), and overrides `violation`. An optimizer that follows gradients
    cannot steer by such a constraint, and reaches its fallback where it breaks it.

    Every rule guarantees, and a plugin's must too: it is deterministic, it does not change a
    tensor that it is given, its encoded form does not change once it is made, and the form
    and the violation agree (a point that satisfies every row and every callable has no
    violation).

    Args:
        config: The validated configuration of the rule, an instance of the schema it is
            registered with.
        constraint: The constraint to encode, of the type the rule is registered under.
        encoder: The encoder of the search space, which defines the columns.

    Attributes:
        config: The configuration the rule was made with (read-only).
        constraint: The constraint the rule encodes (read-only).
        encoder: The encoder that defines the columns (read-only).
        optimizer_needs: The capability tags that a constraint of this type needs an optimizer
            to support. Every concrete rule declares it: registration refuses one that does
            not. An empty set says that any optimizer will do.
    """

    optimizer_needs: ClassVar[frozenset[str]]

    def __init__(
        self, config: ConfigT, constraint: Constraint, encoder: SearchSpaceEncoder
    ) -> None:
        """Keeps what the rule is made from. A subclass computes its encoded form here, so
        that a constraint that cannot be encoded is refused when the rule is built.
        """
        self._config = config
        self._constraint = constraint
        self._encoder = encoder

    @property
    def config(self) -> ConfigT:
        """The configuration of the rule (a stored value: cheap, snake_case)."""
        return self._config

    @property
    def constraint(self) -> Constraint:
        """The constraint the rule encodes (a stored value: cheap, snake_case)."""
        return self._constraint

    @property
    def encoder(self) -> SearchSpaceEncoder:
        """The encoder that defines the columns (a stored value: cheap, snake_case)."""
        return self._encoder

    @property
    def inequality_rows(self) -> list[LinearRow]:
        """The linear inequalities, each meaning `sum(coefficients * x[..., indices]) >=
        rhs`. None, the default, for a constraint that has no such row (cheap, snake_case).
        """
        return []

    @property
    def equality_rows(self) -> list[LinearRow]:
        """The linear equalities, each meaning `sum(coefficients * x[..., indices]) == rhs`.
        None, the default, for a constraint that has no such row (cheap, snake_case).
        """
        return []

    @property
    def nonlinear_functions(self) -> list[Callable[[Tensor], Tensor]]:
        """The differentiable callables, in BoTorch's convention: each takes encoded points of
        shape `(..., d)`, returns a tensor of shape `(...)`, and is `>= 0` where the
        constraint holds. Each is about one point at a time (an intra-point constraint). None,
        the default, for a constraint that is stated by rows or by rejection alone (cheap,
        snake_case).
        """
        return []

    def violation(self, x: Tensor) -> Tensor:
        """How far each encoded point is from satisfying the constraint.

        The default measures the encoded form. A linear row is violated by the distance of its
        sum from the allowed side, divided by `max(1, |rhs|, sum(|coefficients|))`, so that
        the number is relative to the scale of the row. A callable is violated by how far
        below zero it is, with no scaling: override this method, or scale what it returns, if
        the constraint has a scale of its own. A callable that is undefined (NaN) counts as
        infinitely violated.

        Args:
            x: A tensor of shape `(..., d)`.

        Returns:
            A tensor of shape `(...)`: `0` where the constraint holds, a positive number
            where it does not.

        Raises:
            NotImplementedError: if the rule has no encoded form to measure.
        """
        inequality = self.inequality_rows
        equality = self.equality_rows
        functions = self.nonlinear_functions
        if not (inequality or equality or functions):
            raise NotImplementedError(
                f"The encoding rule {type(self).__name__} has no linear row and no callable "
                "to measure: override violation, or give the constraint an encoded form."
            )
        worst = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
        for indices, coefficients, rhs in inequality:
            value = (x[..., indices] * coefficients).sum(dim=-1)
            worst = torch.maximum(worst, (rhs - value) / _rowScale(coefficients, rhs))
        for indices, coefficients, rhs in equality:
            value = (x[..., indices] * coefficients).sum(dim=-1)
            worst = torch.maximum(worst, (value - rhs).abs() / _rowScale(coefficients, rhs))
        for function in functions:
            worst = torch.maximum(worst, torch.nan_to_num(-function(x), nan=float("inf")))
        return worst


def _rowScale(coefficients: Tensor, rhs: float) -> float:
    """The scale that the violation of a linear row is relative to.

    Args:
        coefficients: The coefficients of the row.
        rhs: The right-hand side of the row.

    Returns:
        `max(1, |rhs|, sum(|coefficients|))`.
    """
    return max(1.0, abs(rhs), float(coefficients.abs().sum()))
