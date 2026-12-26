"""The contract of the `parameter_encoding` kind of components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Generic, Self, TypeVar

import torch
from torch import Tensor

from planexs.core.ComponentConfig import ComponentConfig
from planexs.domain.parameters.Parameter import Parameter
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.ParameterEncoding import LevelValue, ParameterEncoding

ConfigT = TypeVar("ConfigT", bound=ComponentConfig)


class AbstractParameterEncodingRule(ABC, Generic[ConfigT]):
    """How the values of one parameter are laid out in the unit cube (specification 5.5, 6).

    Each parameter type owns its encoding rules: a concrete subclass of this class, registered
    with `registerParameterEncoding` under the type's name (the `type` that the parameter's
    `toDict` writes), together with the configuration schema that holds its settings. A rule
    object is made for one parameter. It sees only that parameter's own columns, and the
    encoder places them among the others: every encoded tensor that a rule takes or returns
    has `n_columns` as its last dimension.

    A subclass provides the column layout (`n_columns`, `is_discrete_ordinal`) and the other
    abstract methods. `decode` is not overridden: it snaps before it reads, so a relaxed point
    is always read as a legal one. A subclass that prepares data from the parameter does so in
    `__init__`, after calling this one.

    Code that reads the values of a parameter rather than its columns (constraints on natural
    values, the axes of a grid) looks at the layout record that `describeLayout` returns. A
    rule that says nothing has a record of kind `"custom"`, and its parameter takes no part in
    them. A rule whose one column is a number on an interval overrides `describeLayout` to say
    `"range"`, and `toNatural` with it.

    A rule whose columns cannot be relaxed, such as that of an unordered choice, says how many
    alternatives it has (`n_categories`) and gives the columns of each (`encodeCategory`).
    An optimizer then searches the other columns once for each alternative, instead of
    treating these as continuous and rounding them.

    The rule of a computed parameter (`Parameter.is_computed`) has no column: its value is
    not read from the encoding but computed from the values of other parameters. It says
    which (`input_names`), computes a number from them (`computeNumber`) and reads that
    number as a value of the parameter (`readNumber`). The encoder asks it for these, and
    not for `readValue`.

    What every rule guarantees, and a plugin's must too:

    - The layout does not change once the rule is made, and no method changes the rule or a
      tensor that it is given.
    - It is deterministic and draws no random number.
    - Every encoded value lies in `[0, 1]`.
    - Encoding a legal value and decoding the result returns that value, and decoding any
      point of its unit cube returns a legal value. This is not asked of the rule of a
      computed parameter, whose value no point of its own holds.

    `n_columns` may be 0, for a parameter that is not searched: a constant (a choice of one
    value), whose encoded tensors are empty and decode to that value, or a computed
    parameter.

    Args:
        config: The validated configuration of the rule, an instance of the schema it is
            registered with.
        parameter: The parameter to encode, of the type the rule is registered under.
        options: The policy values of the encoder.
        dtype: The floating-point type of the tensors the rule creates.

    Attributes:
        config: The configuration the rule was made with (read-only).
        parameter: The parameter the rule encodes (read-only).
        options: The policy values of the encoder (read-only).
        dtype: The floating-point type of the tensors the rule creates (read-only).
    """

    def __init__(
        self,
        config: ConfigT,
        parameter: Parameter,
        options: EncoderConfig,
        dtype: torch.dtype,
    ) -> None:
        """Keeps what the rule is made from."""
        self._config = config
        self._parameter = parameter
        self._options = options
        self._dtype = dtype

    @classmethod
    def fromConfig(
        cls,
        config: ConfigT,
        parameter: Parameter,
        options: EncoderConfig,
        dtype: torch.dtype,
    ) -> Self:
        """The builder of a registered rule: what the registry entry stores as its builder.

        Args:
            config: The configuration, an instance of the schema that the rule is registered
                with.
            parameter: The parameter to encode.
            options: The policy values of the encoder.
            dtype: The floating-point type of the tensors the rule creates.

        Returns:
            The rule, an instance of the class this is called on.
        """
        return cls(config, parameter, options, dtype)

    @property
    def config(self) -> ConfigT:
        """The configuration of the rule (a stored value: cheap, snake_case)."""
        return self._config

    @property
    def parameter(self) -> Parameter:
        """The parameter the rule encodes (a stored value: cheap, snake_case)."""
        return self._parameter

    @property
    def options(self) -> EncoderConfig:
        """The policy values of the encoder (a stored value: cheap, snake_case)."""
        return self._options

    @property
    def dtype(self) -> torch.dtype:
        """The floating-point type of the tensors (a stored value: cheap, snake_case)."""
        return self._dtype

    @property
    @abstractmethod
    def n_columns(self) -> int:
        """The number of encoded columns of the parameter, 0 or more (cheap, snake_case)."""

    @property
    @abstractmethod
    def is_discrete_ordinal(self) -> bool:
        """Whether the columns are a continuous relaxation of ordered discrete values (a
        grid, an ordered choice), so that a relaxed point can be rounded down or up. The
        encoder counts such a parameter against `EncoderConfig.max_ordinal_columns` (cheap,
        snake_case).
        """

    @property
    def n_categories(self) -> int:
        """The number of alternatives that an optimizer has to try one by one, because the
        columns cannot be searched as continuous ones. 0, the default, for a parameter whose
        columns can (cheap, snake_case).
        """
        return 0

    def encodeCategory(self, index: int) -> Tensor:
        """The columns of one alternative of a rule whose `n_categories` is not 0.

        Args:
            index: The alternative, in `[0, n_categories)`.

        Returns:
            A tensor of shape `(n_columns,)`, which `snap` leaves as it is.

        Raises:
            NotImplementedError: unless the rule provides it.
        """
        raise NotImplementedError(
            f"The encoding rule {type(self).__name__} of parameter {self.parameter.name!r} "
            "does not give the columns of its alternatives: override encodeCategory if "
            "n_categories is not 0."
        )

    @property
    def input_names(self) -> frozenset[str]:
        """The names of the parameters that the value of a computed parameter is computed
        from. `computeNumber` is called once all of them have a number, so every name that it
        reads has to be listed. Empty, the default, for a value computed from nothing. Only
        the rule of a computed parameter is asked (cheap, snake_case).
        """
        return frozenset()

    def computeNumber(self, inputs: Mapping[str, Tensor]) -> Tensor:
        """Computes the number that a computed parameter evaluates to.

        Args:
            inputs: Parameter name to its value as a scalar tensor, for every active
                parameter whose value is a number or a boolean. It holds each of
                `input_names`, and it is not to be changed. A computed parameter that was
                computed before this one is in it with the number it gave, not the value
                that `readNumber` made of it.

        Returns:
            A scalar tensor.

        Raises:
            NotImplementedError: unless the rule provides it.
        """
        raise NotImplementedError(
            f"The encoding rule {type(self).__name__} of parameter {self.parameter.name!r} "
            "does not compute its value: override computeNumber if the parameter's "
            "is_computed is True."
        )

    def readNumber(self, number: float) -> LevelValue:
        """Reads the number that `computeNumber` gave as a value of the parameter.

        Args:
            number: The computed number.

        Returns:
            The number itself, unless the rule of a parameter of another type says
            otherwise.
        """
        return number

    def describeLayout(self, column: int) -> ParameterEncoding:
        """The layout record of the parameter, which the encoder publishes in `encodings`.

        Args:
            column: The index of the parameter's first column.

        Returns:
            A record of kind `"custom"`: the name, the columns and `is_discrete_ordinal`. An
            override keeps `column`, and `n_columns` of the rule. The encoder writes the
            record's `ordinal` from the rule's `is_discrete_ordinal`, whatever an override
            puts there.
        """
        return ParameterEncoding(
            name=self.parameter.name,
            kind="custom",
            column=column,
            n_columns=self.n_columns,
            ordinal=self.is_discrete_ordinal,
        )

    def toNatural(self, x: Tensor) -> Tensor:
        """The natural values at encoded points, not rounded, differentiable in `x`.

        Constraints on natural values read it. Only a rule whose layout record is of kind
        `"range"` is asked for it, and it has to agree with that record: with `u = x[..., 0]`,
        the value is `lower + u * (upper - lower)`, or the same on the logarithms of the
        bounds, exponentiated, when `log_scale` is set.

        Args:
            x: A tensor of shape `(..., n_columns)`.

        Returns:
            A tensor of shape `(...)`.

        Raises:
            NotImplementedError: unless the rule provides it.
        """
        raise NotImplementedError(
            f"The encoding rule {type(self).__name__} of parameter {self.parameter.name!r} "
            "does not give natural values: override toNatural if its layout is a range."
        )

    @abstractmethod
    def encodeValue(self, value: LevelValue) -> Tensor:
        """Encodes one value of the parameter.

        Args:
            value: A value of the parameter.

        Returns:
            A tensor of shape `(n_columns,)`.

        Raises:
            ParameterValueError: if the value cannot be encoded.
        """

    @abstractmethod
    def neutralValue(self) -> Tensor:
        """The encoding of a conditional parameter that is inactive, and so has no value.

        Returns:
            A tensor of shape `(n_columns,)`.
        """

    @abstractmethod
    def snap(self, x: Tensor) -> Tensor:
        """Rounds relaxed columns onto the encoding of a legal value.

        Args:
            x: A tensor of shape `(..., n_columns)`. A value outside `[0, 1]` is allowed and
                is brought back to a legal one.

        Returns:
            A new tensor of the same shape and type.
        """

    @abstractmethod
    def readValue(self, x: Tensor) -> LevelValue:
        """Reads the value that a snapped point stands for. Call `decode`, which snaps.

        Args:
            x: A tensor of shape `(n_columns,)` that `snap` returned.

        Returns:
            A legal value of the parameter.
        """

    def decode(self, x: Tensor) -> LevelValue:
        """Decodes one encoded point, relaxed or not, into a legal value.

        Args:
            x: A tensor of shape `(n_columns,)`.

        Returns:
            The value of the snapped point.
        """
        return self.readValue(self.snap(x))

    @abstractmethod
    def sample(self, latent: Tensor) -> Tensor:
        """Turns uniform draws into encoded points that cover the parameter's values.

        A parameter takes one latent coordinate, whatever its number of columns. The points
        are not snapped where the parameter is relaxed (a grid): the caller calls `snap` if
        it wants legal ones.

        Args:
            latent: A tensor of shape `(n,)` of values in `[0, 1)`.

        Returns:
            A tensor of shape `(n, n_columns)`.
        """

    @abstractmethod
    def roundingNeighbors(self, x: Tensor) -> Tensor:
        """The legal encodings around one relaxed point, among which a caller can pick one
        that satisfies the constraints when the nearest one does not.

        Args:
            x: A tensor of shape `(n_columns,)`.

        Returns:
            A tensor of shape `(m, n_columns)` with `m >= 1` distinct snapped points: rounded
            down and up for a discrete ordinal parameter (one point when `x` is already on a
            level), the snapped point alone otherwise.
        """
