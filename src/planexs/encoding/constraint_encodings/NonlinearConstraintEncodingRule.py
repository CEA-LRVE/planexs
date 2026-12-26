"""The encoding of the `nonlinear` constraint type: a differentiable callable on encoded
points.
"""

from __future__ import annotations

from collections.abc import Callable

from torch import Tensor

from planexs.domain.constraints.Constraint import Constraint
from planexs.domain.constraints.NonlinearConstraint import NonlinearConstraint
from planexs.encoding.constraint_encodings.AbstractConstraintEncodingRule import (
    AbstractConstraintEncodingRule,
)
from planexs.encoding.constraint_encodings.NonlinearConstraintEncodingConfig import (
    NonlinearConstraintEncodingConfig,
)
from planexs.encoding.constraint_encodings.registerConstraintEncoding import (
    registerConstraintEncoding,
)
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.encoding.toBotorchNonlinearConstraints import toBotorchNonlinearConstraints


@registerConstraintEncoding(
    "nonlinear",
    config=NonlinearConstraintEncodingConfig,
    description="An expression constraint as a differentiable callable on encoded points.",
)
class NonlinearConstraintEncodingRule(
    AbstractConstraintEncodingRule[NonlinearConstraintEncodingConfig]
):
    """A nonlinear constraint as one callable of the encoded points.

    The expression is compiled by `toBotorchNonlinearConstraints` on the natural values of the
    parameters that are laid out as ranges, with the numeric constants of the space as
    constants, and the callable reads those values from the encoded point. The violation is
    how far the expression is on the wrong side of its bound, divided by `max(1, |bound|)`.

    Args:
        config: The configuration of the rule.
        constraint: The nonlinear constraint to encode.
        encoder: The encoder defining the columns.

    Raises:
        TypeError: if the constraint is not a `NonlinearConstraint`.
        ValueError: if the expression references a name that is neither a parameter laid out
            as a range nor a numeric constant.
    """

    optimizer_needs = frozenset({"constraints:nonlinear"})

    def __init__(
        self,
        config: NonlinearConstraintEncodingConfig,
        constraint: Constraint,
        encoder: SearchSpaceEncoder,
    ) -> None:
        """Compiles the expression of the constraint."""
        super().__init__(config, constraint, encoder)
        if not isinstance(constraint, NonlinearConstraint):
            raise TypeError(
                "The 'nonlinear' constraint encoding encodes a NonlinearConstraint, and got "
                f"a {type(constraint).__name__!r}."
            )
        [(function, _)] = toBotorchNonlinearConstraints(
            [constraint], encoder.range_names, encoder.numeric_fixed_values
        )
        self._function = _onEncoded(function, encoder)
        self._scale = max(1.0, abs(constraint.bound))

    @property
    def nonlinear_functions(self) -> list[Callable[[Tensor], Tensor]]:
        """The one callable of the constraint (stored value, snake_case)."""
        return [self._function]

    def violation(self, x: Tensor) -> Tensor:
        """How far each encoded point is from satisfying the constraint, relative to the
        scale of its bound.

        Args:
            x: A tensor of shape `(..., d)`.

        Returns:
            A tensor of shape `(...)`: `0` where the constraint holds, `inf` where the
            expression is undefined.
        """
        return super().violation(x) / self._scale


def _onEncoded(
    function: Callable[[Tensor], Tensor], encoder: SearchSpaceEncoder
) -> Callable[[Tensor], Tensor]:
    """Adapts a function of natural range values into a function of encoded points.

    Args:
        function: A function taking a tensor of natural values, one column per range.
        encoder: The encoder that maps encoded points to those natural values.

    Returns:
        A function taking encoded points.
    """

    def onEncoded(x: Tensor) -> Tensor:
        """Evaluates `function` at the natural values of the encoded points `x`."""
        return function(encoder.rawRangeValues(x))

    return onEncoded
