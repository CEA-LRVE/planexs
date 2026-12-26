"""The encoding of the `linear` constraint type: one coefficient row on the encoded columns."""

from __future__ import annotations

import torch

from planexs.domain.constraints.Constraint import Constraint
from planexs.domain.constraints.LinearConstraint import LinearConstraint
from planexs.encoding.constraint_encodings.AbstractConstraintEncodingRule import (
    AbstractConstraintEncodingRule,
    LinearRow,
)
from planexs.encoding.constraint_encodings.LinearConstraintEncodingConfig import (
    LinearConstraintEncodingConfig,
)
from planexs.encoding.constraint_encodings.registerConstraintEncoding import (
    registerConstraintEncoding,
)
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder


@registerConstraintEncoding(
    "linear",
    config=LinearConstraintEncodingConfig,
    description="A linear (in)equality as one coefficient row on the encoded columns.",
)
class LinearConstraintEncodingRule(
    AbstractConstraintEncodingRule[LinearConstraintEncodingConfig]
):
    """A linear constraint `sum(c_i * value_i) <cmp> b` on natural values, rewritten on the
    unit columns `u_i`.

    With `value_i = lower_i + u_i * span_i` it reads
    `sum(c_i * span_i * u_i) <cmp> b - sum(c_i * lower_i)`. That substitution is only linear
    for a linearly scaled range, so a constraint on a log-scaled parameter, or on one whose
    layout is not a range, is refused. `"="` gives an equality row; `">="` gives an inequality
    row, and `"<="` the same row with both sides negated.

    `optimizer_needs` is `constraints:linear`. An equality also needs `constraints:equality`,
    which is not listed here: it depends on the comparator of the constraint and not on its
    type, and the facts of a problem already say it (`ProblemFacts.has_equality_constraints`).

    Args:
        config: The configuration of the rule.
        constraint: The linear constraint to encode.
        encoder: The encoder defining the columns.

    Raises:
        TypeError: if the constraint is not a `LinearConstraint`.
        ValueError: if it references a parameter that is not a linearly scaled range.
    """

    optimizer_needs = frozenset({"constraints:linear"})

    def __init__(
        self,
        config: LinearConstraintEncodingConfig,
        constraint: Constraint,
        encoder: SearchSpaceEncoder,
    ) -> None:
        """Computes the row of the constraint."""
        super().__init__(config, constraint, encoder)
        if not isinstance(constraint, LinearConstraint):
            raise TypeError(
                "The 'linear' constraint encoding encodes a LinearConstraint, and got a "
                f"{type(constraint).__name__!r}."
            )
        indices, coefficients, rhs = _encodeLinear(constraint, encoder)
        self._equality_rows: list[LinearRow] = []
        self._inequality_rows: list[LinearRow] = []
        if constraint.comparator == "=":
            self._equality_rows.append((indices, coefficients, rhs))
        elif constraint.comparator == ">=":
            self._inequality_rows.append((indices, coefficients, rhs))
        else:
            self._inequality_rows.append((indices, -coefficients, -rhs))

    @property
    def inequality_rows(self) -> list[LinearRow]:
        """The row of a `"<="` or `">="` constraint (stored value, snake_case)."""
        return list(self._inequality_rows)

    @property
    def equality_rows(self) -> list[LinearRow]:
        """The row of a `"="` constraint (stored value, snake_case)."""
        return list(self._equality_rows)


def _encodeLinear(constraint: LinearConstraint, encoder: SearchSpaceEncoder) -> LinearRow:
    """Rewrites one linear constraint from natural values onto the unit-cube columns.

    With `value_i = lower_i + u_i * span_i`, the sum over `coefficient_i * value_i`
    becomes a sum over `coefficient_i * span_i * u_i`, and the bound moves by
    `sum(coefficient_i * lower_i)`.

    Args:
        constraint: The constraint to rewrite.
        encoder: The encoder defining the columns.

    Returns:
        `(indices, coefficients, rhs)`, with the sense of the constraint's comparator not yet
        applied. The indices are of `torch.long`, whatever the precision; the coefficients
        have the dtype of `encoder`.

    Raises:
        ValueError: if it references a parameter that is not a linearly scaled range.
    """
    indices: list[int] = []
    coefficients: list[float] = []
    rhs = constraint.bound
    for name, coefficient in constraint.coefficients.items():
        encoding = encoder.getEncoding(name)
        if encoding is None or encoding.kind != "range":
            raise ValueError(
                f"LinearConstraint references {name!r}, which is not a searched Range "
                "parameter: linear constraints can only involve Range parameters."
            )
        if encoding.log_scale:
            raise ValueError(
                f"LinearConstraint references the log-scaled parameter {name!r}: a linear "
                "constraint on a log-scaled parameter is not linear in the model's encoding, "
                "which the custom acquisition layer cannot enforce yet."
            )
        span = encoding.upper - encoding.lower
        indices.append(encoding.column)
        coefficients.append(coefficient * span)
        rhs -= coefficient * encoding.lower
    return (
        torch.tensor(indices, dtype=torch.long),
        torch.tensor(coefficients, dtype=encoder.dtype),
        rhs,
    )
