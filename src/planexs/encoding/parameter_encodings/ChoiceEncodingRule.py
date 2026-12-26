"""The encoding rule of the `choice` parameter type."""

from __future__ import annotations

import math
from typing import assert_never

import torch
from torch import Tensor

from planexs.domain.parameters.Choice import Choice
from planexs.domain.parameters.Parameter import Parameter
from planexs.domain.parameters.ParameterValueError import ParameterValueError
from planexs.encoding.EncoderConfig import ChoiceOrderingRule, EncoderConfig
from planexs.encoding.parameter_encodings.AbstractParameterEncodingRule import (
    AbstractParameterEncodingRule,
)
from planexs.encoding.parameter_encodings.ChoiceEncodingConfig import ChoiceEncodingConfig
from planexs.encoding.parameter_encodings.registerParameterEncoding import (
    registerParameterEncoding,
)
from planexs.encoding.ParameterEncoding import LevelValue, ParameterEncoding


@registerParameterEncoding(
    "choice",
    config=ChoiceEncodingConfig,
    description="A rank column for an ordered choice, else a 0/1 column or a one-hot block.",
)
class ChoiceEncodingRule(AbstractParameterEncodingRule[ChoiceEncodingConfig]):
    """How a `Choice` is laid out in the unit cube.

    - An ordered choice is one column holding the rank of the value scaled to `[0, 1]`:
      a continuous relaxation that `snap` rounds onto the levels. Numeric values are ranked
      by size, others in the order given.
    - An unordered choice has no relaxation. With two values it is one 0/1 column, and with
      more a one-hot block with one column per value, which `snap` resolves to its largest
      entry. An optimizer tries its values one by one (`n_categories`).
    - A choice of one value (`Fixed`) is not searched: it has no column.

    Whether a choice whose `is_ordered` is unset is ordered is decided by
    `EncoderConfig.unset_choice_ordering`.

    Args:
        config: The configuration of the rule.
        parameter: The choice to encode.
        options: The policy values of the encoder.
        dtype: The floating-point type of the tensors the rule creates.

    Raises:
        TypeError: if the parameter is not a `Choice`.
    """

    def __init__(
        self,
        config: ChoiceEncodingConfig,
        parameter: Parameter,
        options: EncoderConfig,
        dtype: torch.dtype,
    ) -> None:
        """Decides whether the choice is ordered, and ranks its values if so."""
        super().__init__(config, parameter, options, dtype)
        if not isinstance(parameter, Choice):
            raise TypeError(
                f"The 'choice' encoding rule encodes a Choice, and parameter "
                f"{parameter.name!r} is a {type(parameter).__name__!r}."
            )
        values: list[LevelValue] = list(parameter.values)
        numeric = all(_isNumeric(value) for value in values)
        ordered = parameter.is_ordered
        if ordered is None:
            ordered = _unsetMeansOrdered(options.unset_choice_ordering, numeric, len(values))
        self._levels = tuple(sorted(values)) if ordered and numeric else tuple(values)
        self._is_ordered = ordered and len(values) > 1

    @property
    def n_columns(self) -> int:
        """0 for one value, 1 for an ordered choice or two values, else one per value
        (cheap, snake_case).
        """
        if len(self._levels) == 1:
            return 0
        if self._is_ordered or len(self._levels) == 2:
            return 1
        return len(self._levels)

    @property
    def is_discrete_ordinal(self) -> bool:
        """Whether the choice is ordered, and has more than one value (cheap,
        snake_case).
        """
        return self._is_ordered

    @property
    def n_categories(self) -> int:
        """The number of values of an unordered choice that is searched, else 0 (cheap,
        snake_case).
        """
        if self._is_ordered or len(self._levels) == 1:
            return 0
        return len(self._levels)

    def describeLayout(self, column: int) -> ParameterEncoding:
        """The layout record of the choice, with its levels.

        Args:
            column: The index of the choice's first column.

        Returns:
            A record of kind `"ordered"`, with the levels in rank order, or `"categorical"`,
            with the levels in the order given.
        """
        return ParameterEncoding(
            name=self.parameter.name,
            kind="ordered" if self._is_ordered else "categorical",
            column=column,
            n_columns=self.n_columns,
            levels=self._levels,
            ordinal=self.is_discrete_ordinal,
        )

    def encodeValue(self, value: LevelValue) -> Tensor:
        """Encodes one of the values of the choice.

        Args:
            value: A value of the choice.

        Returns:
            A tensor of shape `(n_columns,)`.

        Raises:
            ParameterValueError: if the value is not one of the levels.
        """
        try:
            index = self._levels.index(value)
        except ValueError:
            name = self.parameter.name
            raise ParameterValueError(
                f"Value {value!r} is not one of the levels {list(self._levels)!r} of "
                f"parameter {name!r}.",
                component=f"parameter {name!r}",
                field_path=name,
                suggestion=f"give one of {list(self._levels)!r}",
            ) from None
        if self.n_columns == 0:
            return torch.zeros(0, dtype=self.dtype)
        if self._is_ordered:
            return torch.tensor([index / (len(self._levels) - 1)], dtype=self.dtype)
        return self.encodeCategory(index)

    def encodeCategory(self, index: int) -> Tensor:
        """The columns of one value of an unordered choice.

        Args:
            index: The position of the value among the levels, in `[0, n_categories)`.

        Returns:
            A tensor of shape `(n_columns,)`: 0 or 1 for two values, one-hot for more.
        """
        if self.n_columns == 1:
            return torch.tensor([float(index)], dtype=self.dtype)
        row = torch.zeros(self.n_columns, dtype=self.dtype)
        row[index] = 1.0
        return row

    def neutralValue(self) -> Tensor:
        """The encoding of an inactive choice: no value is preferred.

        Returns:
            Equal weights for a one-hot block, else the midpoint of the column.
        """
        if self.n_columns > 1:
            return torch.full((self.n_columns,), 1.0 / self.n_columns, dtype=self.dtype)
        midpoint = 0.5  # structural: unit-cube midpoint
        return torch.full((self.n_columns,), midpoint, dtype=self.dtype)

    def snap(self, x: Tensor) -> Tensor:
        """Rounds an ordered column to the nearest level, and resolves the columns of an
        unordered choice to a single value.

        Args:
            x: A tensor of shape `(..., n_columns)`.

        Returns:
            A new tensor of the same shape and type.
        """
        if self._is_ordered:
            last = len(self._levels) - 1
            return torch.round(x.clamp(0.0, 1.0) * last) / last
        if self.n_columns == 0:
            return x.clone()
        if self.n_columns == 1:
            is_second_level = x >= 0.5  # structural: unit-cube midpoint
            return is_second_level.to(x.dtype)
        winner = x.argmax(dim=-1, keepdim=True)
        return torch.zeros_like(x).scatter_(-1, winner, 1.0)

    def readValue(self, x: Tensor) -> LevelValue:
        """Reads the level that a snapped point stands for.

        Args:
            x: A tensor of shape `(n_columns,)` that `snap` returned.

        Returns:
            One of the values of the choice.
        """
        if self.n_columns == 0:
            return self._levels[0]
        if self._is_ordered:
            return self._levels[round(float(x[0]) * (len(self._levels) - 1))]
        if self.n_columns == 1:
            is_second_level = float(x[0]) >= 0.5  # structural: unit-cube midpoint
            return self._levels[int(is_second_level)]
        return self._levels[int(x.argmax())]

    def sample(self, latent: Tensor) -> Tensor:
        """Turns uniform draws into columns: an ordered column is the draw itself, not
        snapped, and an unordered choice takes each of its values equally often.

        Args:
            latent: A tensor of shape `(n,)` of values in `[0, 1)`.

        Returns:
            A tensor of shape `(n, n_columns)`.
        """
        uniform = latent.to(self.dtype)
        if self._is_ordered:
            return uniform.unsqueeze(-1)
        n_levels = len(self._levels)
        if n_levels == 1:
            return uniform.new_zeros(len(uniform), 0)
        index = (uniform * n_levels).floor().clamp(max=n_levels - 1).long()
        if self.n_columns == 1:
            return index.to(self.dtype).unsqueeze(-1)
        return torch.nn.functional.one_hot(index, n_levels).to(self.dtype)

    def roundingNeighbors(self, x: Tensor) -> Tensor:
        """The levels below and above a relaxed point of an ordered choice.

        Args:
            x: A tensor of shape `(n_columns,)`.

        Returns:
            A tensor of shape `(m, n_columns)`: the two neighbouring levels in increasing
            order, one when the point is already on a level, or the snapped point alone for
            a choice that is not ordered.
        """
        if not self._is_ordered:
            return self.snap(x).unsqueeze(0)
        last = len(self._levels) - 1
        position = float(x[0].clamp(0.0, 1.0)) * last
        units = sorted({math.floor(position) / last, math.ceil(position) / last})
        return x.new_tensor(units).unsqueeze(-1)


def _isNumeric(value: object) -> bool:
    """Whether `value` is an `int` or a `float` (a `bool` does not count)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _unsetMeansOrdered(rule: ChoiceOrderingRule, numeric: bool, n_values: int) -> bool:
    """Applies a named ordering rule to a choice whose `is_ordered` is unset.

    Args:
        rule: The rule, a name of `ChoiceOrderingRule`.
        numeric: Whether every value of the choice is a number (a boolean is not one).
        n_values: The number of values of the choice.

    Returns:
        Whether the choice is encoded as ordered.
    """
    if rule == "never":
        return False
    if rule == "numeric":
        return numeric
    if rule == "numeric_over_two_values":
        return numeric and n_values > 2
    assert_never(rule)
