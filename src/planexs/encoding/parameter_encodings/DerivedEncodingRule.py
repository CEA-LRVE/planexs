"""The encoding rule of the `derived` parameter type."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor

from planexs.domain.constraints.validateExpression import validateExpression
from planexs.domain.parameters.Derived import Derived
from planexs.domain.parameters.Parameter import Parameter
from planexs.encoding.compileExpression import compileExpression
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.parameter_encodings.AbstractParameterEncodingRule import (
    AbstractParameterEncodingRule,
)
from planexs.encoding.parameter_encodings.DerivedEncodingConfig import DerivedEncodingConfig
from planexs.encoding.parameter_encodings.registerParameterEncoding import (
    registerParameterEncoding,
)
from planexs.encoding.ParameterEncoding import LevelValue


@registerParameterEncoding(
    "derived",
    config=DerivedEncodingConfig,
    description="No column: the value is computed from other values by the expression.",
)
class DerivedEncodingRule(AbstractParameterEncodingRule[DerivedEncodingConfig]):
    """How a `Derived` parameter takes part in the encoding: it has no column.

    It is not searched. Its value is computed from the values of the parameters that its
    expression names (`computeNumber`), and read as the type the parameter declares
    (`readNumber`): a `float` as it is, an `int` rounded, a `bool` as whether it is not
    zero. An expression may use another derived parameter, and gets the number that one
    computed, before it was rounded.

    The methods about columns take and return empty tensors, and there is no value to read
    from them (`readValue`).

    Args:
        config: The configuration of the rule.
        parameter: The derived parameter.
        options: The policy values of the encoder.
        dtype: The floating-point type of the tensors the rule creates.

    Raises:
        TypeError: if the parameter is not a `Derived`.
        ValueError: if it is of type `"str"` (the custom layer can only compute numeric
            ones), or its expression is not valid.
    """

    def __init__(
        self,
        config: DerivedEncodingConfig,
        parameter: Parameter,
        options: EncoderConfig,
        dtype: torch.dtype,
    ) -> None:
        """Compiles the expression of the parameter."""
        super().__init__(config, parameter, options, dtype)
        if not isinstance(parameter, Derived):
            raise TypeError(
                f"The 'derived' encoding rule encodes a Derived, and parameter "
                f"{parameter.name!r} is a {type(parameter).__name__!r}."
            )
        if parameter.parameter_type == "str":
            raise ValueError(
                f"Derived parameter {parameter.name!r} has parameter_type='str': "
                "the custom acquisition layer can only compute numeric derived "
                "parameters."
            )
        self._value_type = parameter.parameter_type
        self._input_names = validateExpression(parameter.expression)
        # Which of these names exist is the encoder's to check: it knows the search space.
        self._function = compileExpression(parameter.expression, self._input_names)

    @property
    def n_columns(self) -> int:
        """A derived parameter is not searched: it has no column (cheap, snake_case)."""
        return 0

    @property
    def is_discrete_ordinal(self) -> bool:
        """There is no column to round (cheap, snake_case)."""
        return False

    @property
    def input_names(self) -> frozenset[str]:
        """The names that the expression reads (cheap, snake_case)."""
        return self._input_names

    def computeNumber(self, inputs: Mapping[str, Tensor]) -> Tensor:
        """Evaluates the expression.

        Args:
            inputs: Parameter name to its value as a scalar tensor, holding every name that
                the expression reads.

        Returns:
            A scalar tensor.
        """
        return self._function(inputs)

    def readNumber(self, number: float) -> LevelValue:
        """Casts a computed number to the type that the parameter declares.

        Args:
            number: The computed number.

        Returns:
            The value as a `float`, a rounded `int`, or a `bool` (non-zero is `True`).
        """
        if self._value_type == "int":
            return round(number)
        if self._value_type == "bool":
            return number != 0.0
        return number

    def encodeValue(self, value: LevelValue) -> Tensor:
        """Encodes a value into no column at all: it is computed, not searched.

        Args:
            value: A value of the parameter. It is not read.

        Returns:
            An empty tensor.
        """
        return torch.zeros(0, dtype=self.dtype)

    def neutralValue(self) -> Tensor:
        """The encoding of an inactive derived parameter: no column.

        Returns:
            An empty tensor.
        """
        return torch.zeros(0, dtype=self.dtype)

    def snap(self, x: Tensor) -> Tensor:
        """There is nothing to round.

        Args:
            x: A tensor of shape `(..., 0)`.

        Returns:
            A copy of it.
        """
        return x.clone()

    def readValue(self, x: Tensor) -> LevelValue:
        """Refuses: no column holds the value of a derived parameter.

        Args:
            x: A tensor of shape `(0,)`.

        Returns:
            Nothing: it always raises.

        Raises:
            TypeError: always. Use `computeNumber` and `readNumber`.
        """
        raise TypeError(
            f"The derived parameter {self.parameter.name!r} has no column to read a value "
            "from: compute it from the other values with computeNumber and readNumber."
        )

    def sample(self, latent: Tensor) -> Tensor:
        """Draws points of no column.

        Args:
            latent: A tensor of shape `(n,)`.

        Returns:
            A tensor of shape `(n, 0)`.
        """
        return torch.zeros(len(latent), 0, dtype=self.dtype)

    def roundingNeighbors(self, x: Tensor) -> Tensor:
        """The one point there is.

        Args:
            x: A tensor of shape `(0,)`.

        Returns:
            A tensor of shape `(1, 0)`.
        """
        return self.snap(x).unsqueeze(0)
