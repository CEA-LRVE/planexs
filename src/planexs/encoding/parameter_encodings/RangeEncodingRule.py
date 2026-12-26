"""The encoding rule of the `range` parameter type."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from planexs.domain.parameters.Parameter import Parameter
from planexs.domain.parameters.ParameterValueError import ParameterValueError
from planexs.domain.parameters.Range import Range
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.parameter_encodings.AbstractParameterEncodingRule import (
    AbstractParameterEncodingRule,
)
from planexs.encoding.parameter_encodings.RangeEncodingConfig import RangeEncodingConfig
from planexs.encoding.parameter_encodings.registerParameterEncoding import (
    registerParameterEncoding,
)
from planexs.encoding.ParameterEncoding import LevelValue, ParameterEncoding


@registerParameterEncoding(
    "range",
    config=RangeEncodingConfig,
    description="One column over a range's bounds, linear or log scaled, maybe on a grid.",
)
class RangeEncodingRule(AbstractParameterEncodingRule[RangeEncodingConfig]):
    """How a `Range` is laid out: one column, linear or log scaled onto `[0, 1]`.

    An `int` range or one with a `step_size` is a grid: the column is a continuous relaxation
    that `snap` rounds onto the grid. The grid arithmetic allows for the rounding error of
    floating-point numbers with `EncoderConfig.grid_tolerance`.

    Args:
        config: The configuration of the rule.
        parameter: The range to encode.
        options: The policy values of the encoder.
        dtype: The floating-point type of the tensors the rule creates.

    Raises:
        TypeError: if the parameter is not a `Range`.
        ValueError: if an integer range does not contain two distinct integers.
    """

    def __init__(
        self,
        config: RangeEncodingConfig,
        parameter: Parameter,
        options: EncoderConfig,
        dtype: torch.dtype,
    ) -> None:
        """Reads the bounds, the scale and the grid of the range."""
        super().__init__(config, parameter, options, dtype)
        if not isinstance(parameter, Range):
            raise TypeError(
                f"The 'range' encoding rule encodes a Range, and parameter "
                f"{parameter.name!r} is a {type(parameter).__name__!r}."
            )
        lower, upper = parameter.bounds
        is_int = parameter.parameter_type == "int"
        step = parameter.step_size if parameter.step_size else (1.0 if is_int else None)
        if is_int:
            lower, upper = float(math.ceil(lower)), float(math.floor(upper))
            if lower >= upper:
                raise ValueError(
                    f"Integer range {parameter.name!r} with bounds {parameter.bounds!r} does "
                    "not contain two distinct integers."
                )
        self._lower = float(lower)
        self._upper = float(upper)
        self._log_scale = parameter.scaling == "log"
        self._step = step
        self._is_int = is_int

    @property
    def n_columns(self) -> int:
        """A range is one column (cheap, snake_case)."""
        return 1

    @property
    def is_discrete_ordinal(self) -> bool:
        """Whether the range has a grid (cheap, snake_case)."""
        return self._step is not None

    def describeLayout(self, column: int) -> ParameterEncoding:
        """The layout record of the range, with its bounds, scale and grid.

        Args:
            column: The index of the column the range occupies.

        Returns:
            A record of kind `"range"`. The bounds of an `int` range are the integers inside
            its own.
        """
        return ParameterEncoding(
            name=self.parameter.name,
            kind="range",
            column=column,
            n_columns=1,
            lower=self._lower,
            upper=self._upper,
            log_scale=self._log_scale,
            step=self._step,
            is_int=self._is_int,
            ordinal=self.is_discrete_ordinal,
        )

    def encodeValue(self, value: LevelValue) -> Tensor:
        """Maps a natural value onto the column.

        A value outside the bounds is put on the nearest bound, and a value off the grid keeps
        its place: whether a value is legal is for `Parameter.validateValue` to say.

        Args:
            value: A number.

        Returns:
            A tensor of shape `(1,)`.

        Raises:
            ParameterValueError: if the value is not a number.
        """
        try:
            number = float(value)
        except (TypeError, ValueError):
            name = self.parameter.name
            raise ParameterValueError(
                f"The value {value!r} of the range {name!r} is not a number.",
                component=f"parameter {name!r}",
                field_path=name,
                suggestion="give a number",
            ) from None
        return self._rawToUnit(torch.tensor(number, dtype=self.dtype)).reshape(1)

    def neutralValue(self) -> Tensor:
        """The middle of the column.

        Returns:
            A tensor of shape `(1,)`.
        """
        return torch.full((1,), 0.5, dtype=self.dtype)  # structural: unit-cube midpoint

    def snap(self, x: Tensor) -> Tensor:
        """Clips the column to `[0, 1]`, and rounds it to the nearest grid point if the range
        has a grid.

        Args:
            x: A tensor of shape `(..., 1)`.

        Returns:
            A new tensor of the same shape.
        """
        if self._step is None:
            return x.clamp(0.0, 1.0)
        raw = self._unitToRaw(x[..., 0].clamp(0.0, 1.0))
        return self._rawToUnit(self._snapRaw(raw)).unsqueeze(-1)

    def readValue(self, x: Tensor) -> LevelValue:
        """Reads the natural value of a snapped point.

        Args:
            x: A tensor of shape `(1,)` that `snap` returned.

        Returns:
            An `int` for an `int` range, a `float` within the bounds otherwise.
        """
        raw = float(self._snapRaw(self._unitToRaw(x[0])))
        if self._is_int:
            return round(raw)
        if self._step is not None:
            raw = float(f"{raw:.12g}")
        return min(max(raw, self._lower), self._upper)

    def sample(self, latent: Tensor) -> Tensor:
        """A draw is its own encoding: the points are uniform on the column, not snapped.

        Args:
            latent: A tensor of shape `(n,)` of values in `[0, 1)`.

        Returns:
            A tensor of shape `(n, 1)`.
        """
        return latent.to(self.dtype).unsqueeze(-1)

    def roundingNeighbors(self, x: Tensor) -> Tensor:
        """The grid points below and above a relaxed point.

        Args:
            x: A tensor of shape `(1,)`.

        Returns:
            A tensor of shape `(m, 1)`: the two neighbouring grid points in increasing order,
            one when the point is already on the grid, or the clipped point alone for a range
            without a grid.
        """
        if self._step is None:
            return self.snap(x).unsqueeze(0)
        max_index = self._lastGridIndex()
        raw = float(self._unitToRaw(x[0].clamp(0.0, 1.0)))
        position = (raw - self._lower) / self._step
        indices = {
            min(max(math.floor(position), 0), max_index),
            min(max(math.ceil(position), 0), max_index),
        }
        units = sorted(
            float(self._rawToUnit(torch.tensor(self._lower + i * self._step, dtype=x.dtype)))
            for i in indices
        )
        return x.new_tensor(units).unsqueeze(-1)

    def toNatural(self, x: Tensor) -> Tensor:
        """The natural values at encoded points, not rounded, differentiable in `x`.

        Args:
            x: A tensor of shape `(..., 1)`.

        Returns:
            A tensor of shape `(...)`.
        """
        return self._unitToRaw(x[..., 0])

    def _rawToUnit(self, raw: Tensor) -> Tensor:
        """Maps natural values onto `[0, 1]`, on a log scale if the range uses one.

        Args:
            raw: Natural values.

        Returns:
            Values in `[0, 1]`.
        """
        if self._log_scale:
            low, high = math.log(self._lower), math.log(self._upper)
            return ((torch.log(raw) - low) / (high - low)).clamp(0.0, 1.0)
        return ((raw - self._lower) / (self._upper - self._lower)).clamp(0.0, 1.0)

    def _unitToRaw(self, unit: Tensor) -> Tensor:
        """Maps values in `[0, 1]` back to natural values, differentiably and without
        rounding.

        Args:
            unit: Values in `[0, 1]`.

        Returns:
            Natural values.
        """
        if self._log_scale:
            low, high = math.log(self._lower), math.log(self._upper)
            return torch.exp(low + unit * (high - low))
        return self._lower + unit * (self._upper - self._lower)

    def _lastGridIndex(self) -> int:
        """The index of the last grid point of a range that has a grid.

        `grid_tolerance` allows for the rounding error of the division, which can otherwise
        lose the last point (a span of 0.3 in steps of 0.1).

        Returns:
            The largest `k` such that `lower + k * step` is within the upper bound.
        """
        assert self._step is not None
        span = (self._upper - self._lower) / self._step
        return math.floor(span + self.options.grid_tolerance)

    def _snapRaw(self, raw: Tensor) -> Tensor:
        """Rounds natural values onto the grid (clipping if there is none).

        Args:
            raw: Natural values.

        Returns:
            Legal natural values.
        """
        if self._step is None:
            return raw.clamp(self._lower, self._upper)
        index = torch.round((raw - self._lower) / self._step).clamp(0, self._lastGridIndex())
        return self._lower + index * self._step
