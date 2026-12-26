"""A search space's constraints, expressed on the encoded (unit-cube) tensor."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from planexs.core.resolveComponent import resolveComponent
from planexs.domain.constraints.Constraint import Constraint
from planexs.domain.SearchSpace import SearchSpace
from planexs.encoding.constraint_encodings.AbstractConstraintEncodingRule import (
    AbstractConstraintEncodingRule,
    LinearRow,
)
from planexs.encoding.constraint_encodings.constraintEncodingRegistry import (
    constraintEncodingRegistry,
)
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder


class EncodedConstraints:
    """The constraints of a `SearchSpace`, rewritten to act on `SearchSpaceEncoder`'s
    unit-cube columns, in the exact formats `optimize_acqf` takes, plus a feasibility check on
    encoded points.

    What a constraint becomes is not decided here: each constraint type has an encoding rule,
    registered under its type name in the `constraint_encoding` kind (specification 5.5, see
    `AbstractConstraintEncodingRule`). This class makes the rule of every constraint of the
    space, in the order in which they are declared, and gathers what the rules say: their
    linear rows, their callables and their violations. A type that a plugin registers is
    encoded like a built-in one.

    The coefficient tensors take the dtype of the encoder (`SearchSpaceEncoder.dtype`, which
    the runtime settings decide), so that they match the columns they multiply: BoTorch's
    samplers and optimizers refuse a float32 point next to a float64 coefficient.

    Attributes:
        inequality: BoTorch `inequality_constraints` (`sum(coeff * x[idx]) >=
            rhs`), or `None`.
        equality: BoTorch `equality_constraints`, or `None`.
        nonlinear: BoTorch `nonlinear_inequality_constraints` acting on encoded
            points, or `None`.

    The tolerance with which `isFeasible` accepts a point is a field of
    `FeasibleSamplingConfig` (`feasibility_tolerance`), not a value written here
    (specification 3.4).

    Args:
        search_space: The space whose constraints to encode.
        encoder: The encoder defining the columns.
        config: The sampling settings, of which the constraints use the feasibility
            tolerance. `None` means `FeasibleSamplingConfig()`, the defaults of the schema.

    Raises:
        TypeError: if no encoding rule is registered under the type name of a constraint.
        ValueError: if the rule of a constraint cannot encode it on these columns: a linear
            constraint on a parameter that is not a linearly scaled range, for example.
    """

    def __init__(
        self,
        search_space: SearchSpace,
        encoder: SearchSpaceEncoder,
        config: FeasibleSamplingConfig | None = None,
    ) -> None:
        """Rewrites every constraint of `search_space` on the encoded columns.

        Arguments and errors are described in the class docstring.
        """
        self._config = FeasibleSamplingConfig() if config is None else config
        self._rules = [
            _makeRule(constraint, encoder) for constraint in search_space.constraints
        ]
        self.inequality: list[LinearRow] | None = [
            row for rule in self._rules for row in rule.inequality_rows
        ] or None
        self.equality: list[LinearRow] | None = [
            row for rule in self._rules for row in rule.equality_rows
        ] or None
        # `True` marks each callable as intra-point, the convention of BoTorch.
        self.nonlinear: list[tuple[Callable[[Tensor], Tensor], bool]] | None = [
            (function, True) for rule in self._rules for function in rule.nonlinear_functions
        ] or None

    @property
    def config(self) -> FeasibleSamplingConfig:
        """The sampling settings these constraints were built with (stored value,
        snake_case).
        """
        return self._config

    @property
    def has_constraints(self) -> bool:
        """Whether any constraint exists (cheap, snake_case). A constraint that its rule
        states by rejection alone counts, although it has no row and no callable.
        """
        return bool(self._rules)

    def violation(self, x: Tensor) -> Tensor:
        """How far each encoded point is from satisfying every constraint.

        Args:
            x: A tensor of shape `(..., d)`.

        Returns:
            A tensor of shape `(...)`: `0` where all constraints hold, else the
            largest violation, each measured by its own rule (relative to the constraint's
            scale for the built-in ones, so a single tolerance suits all of them). A point
            where a nonlinear expression is undefined (NaN) counts as infinitely violating.
        """
        worst = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
        for rule in self._rules:
            worst = torch.maximum(worst, rule.violation(x))
        return worst

    def isFeasible(self, x: Tensor, tolerance: float | None = None) -> Tensor:
        """Whether each encoded point satisfies every constraint, up to
        `tolerance` (relative to each constraint's scale).

        Args:
            x: A tensor of shape `(..., d)`.
            tolerance: Largest accepted `violation`. `None` means the
                `feasibility_tolerance` of the constraints' `FeasibleSamplingConfig`; a
                number overrides it for this call.

        Returns:
            A boolean tensor of shape `(...)`.
        """
        limit = self._config.feasibility_tolerance if tolerance is None else tolerance
        return self.violation(x) <= limit


def _makeRule(
    constraint: Constraint, encoder: SearchSpaceEncoder
) -> AbstractConstraintEncodingRule[Any]:
    """Makes the encoding rule that is registered under a constraint's type name.

    Args:
        constraint: The constraint to encode.
        encoder: The encoder defining the columns.

    Returns:
        The rule.

    Raises:
        TypeError: if no rule is registered under the constraint's type name.
    """
    type_name = constraint.toDict().get("type")
    if type_name not in constraintEncodingRegistry():
        raise TypeError(
            f"No encoding is defined for constraint kind {type(constraint).__name__!r}: no "
            f"rule is registered as {type_name!r} in the 'constraint_encoding' kind. The "
            f"module {type(constraint).__module__!r}, which defines the constraint type, or "
            "its plugin has to register one with registerConstraintEncoding."
        )
    resolved = resolveComponent(constraintEncodingRegistry(), {"type": type_name})
    rule: AbstractConstraintEncodingRule[Any] = resolved.entry.builder(
        resolved.config, constraint, encoder
    )
    return rule
