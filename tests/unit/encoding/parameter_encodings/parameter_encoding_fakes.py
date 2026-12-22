"""Fake encoding rules that stand for a plugin's, so that the contract of the kind is tested on
its own, before any built-in rule is ported.

`AngleRule` is an angle in degrees on a grid around a circle: two columns (the cosine and the
sine, moved into `[0, 1]`), snapped to the nearest step. It has what a single column cannot
show: several columns, snapping that is not a rounding of each column, and two rounding
neighbours. `ConstantRule` has no column at all.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
from pydantic import Field
from torch import Tensor

from planexs import Real
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.resolveComponent import resolveComponent
from planexs.domain.parameters.ParameterValueError import ParameterValueError
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.parameter_encodings.AbstractParameterEncodingRule import (
    AbstractParameterEncodingRule,
)
from planexs.encoding.parameter_encodings.parameterEncodingRegistry import (
    parameterEncodingRegistry,
)
from planexs.encoding.parameter_encodings.registerParameterEncoding import (
    registerParameterEncoding,
)
from planexs.encoding.ParameterEncoding import LevelValue

#: The name the fake angle rule is registered under, as a parameter type name would be.
ANGLE = "fake_angle_v1"

#: The name of the fake rule with no column.
CONSTANT = "fake_constant_v1"


class AngleConfig(ComponentConfig):
    """The settings of the fake angle rule."""

    type: Literal["fake_angle_v1"] = Field(default=ANGLE, description="The registered name.")
    n_steps: int = Field(default=8, ge=1, description="Grid steps around the circle, a count.")


class ConstantConfig(ComponentConfig):
    """The fake constant rule has no setting."""

    type: Literal["fake_constant_v1"] = Field(
        default=CONSTANT, description="The registered name."
    )


class AngleRule(AbstractParameterEncodingRule[AngleConfig]):
    """Angles `k * 360 / n_steps` in degrees, on the circle."""

    @property
    def n_columns(self) -> int:
        return 2

    @property
    def is_discrete_ordinal(self) -> bool:
        return True

    @property
    def step(self) -> float:
        return 360.0 / self.config.n_steps

    def _columns(self, degrees: Tensor) -> Tensor:
        radians = torch.deg2rad(degrees)
        return (torch.stack([torch.cos(radians), torch.sin(radians)], dim=-1) + 1.0) / 2.0

    def _degrees(self, x: Tensor) -> Tensor:
        return torch.rad2deg(torch.atan2(2.0 * x[..., 1] - 1.0, 2.0 * x[..., 0] - 1.0)) % 360.0

    def encodeValue(self, value: LevelValue) -> Tensor:
        steps = float(value) / self.step
        if not (0.0 <= float(value) < 360.0 and steps.is_integer()):
            raise ParameterValueError(f"{value!r} is not on the grid of the angle.")
        return self._columns(torch.tensor(float(value), dtype=self.dtype))

    def neutralValue(self) -> Tensor:
        return torch.full((2,), 0.5, dtype=self.dtype)

    def snap(self, x: Tensor) -> Tensor:
        return self._columns(torch.round(self._degrees(x) / self.step) * self.step)

    def readValue(self, x: Tensor) -> LevelValue:
        return (round(float(self._degrees(x)) / self.step) % self.config.n_steps) * self.step

    def sample(self, latent: Tensor) -> Tensor:
        return self._columns(latent.to(self.dtype) * 360.0)

    def roundingNeighbors(self, x: Tensor) -> Tensor:
        position = float(self._degrees(x)) / self.step
        tolerance = self.options.grid_tolerance
        indices = {
            math.floor(position + tolerance) % self.config.n_steps,
            math.ceil(position - tolerance) % self.config.n_steps,
        }
        degrees = torch.tensor([i * self.step for i in sorted(indices)], dtype=self.dtype)
        return self._columns(degrees)


class ConstantRule(AbstractParameterEncodingRule[ConstantConfig]):
    """A parameter with one value: nothing to search, no column."""

    @property
    def n_columns(self) -> int:
        return 0

    @property
    def is_discrete_ordinal(self) -> bool:
        return False

    def encodeValue(self, value: LevelValue) -> Tensor:
        return torch.empty(0, dtype=self.dtype)

    def neutralValue(self) -> Tensor:
        return torch.empty(0, dtype=self.dtype)

    def snap(self, x: Tensor) -> Tensor:
        return x.clone()

    def readValue(self, x: Tensor) -> LevelValue:
        return "only"

    def sample(self, latent: Tensor) -> Tensor:
        return torch.empty(latent.shape[0], 0, dtype=self.dtype)

    def roundingNeighbors(self, x: Tensor) -> Tensor:
        return x.clone().unsqueeze(0)


def defineAngleRule(
    *,
    needs: frozenset[str] = frozenset(),
    supports: frozenset[str] = frozenset(),
) -> type[AngleRule]:
    """Registers a subclass of `AngleRule` in the registry that is current, and returns it.

    Call it in a test that uses the `isolatedParameterEncodingKind` fixture.
    """

    @registerParameterEncoding(
        ANGLE,
        config=AngleConfig,
        description="A fake angle on a circle, for tests.",
        needs=needs,
        supports=supports,
    )
    class RegisteredAngleRule(AngleRule):
        pass

    return RegisteredAngleRule


def defineConstantRule() -> None:
    """Registers a subclass of `ConstantRule` in the registry that is current."""

    @registerParameterEncoding(
        CONSTANT, config=ConstantConfig, description="A fake constant, for tests."
    )
    class RegisteredConstantRule(ConstantRule):
        pass


def buildRule(
    data: dict[str, Any],
    options: EncoderConfig | None = None,
    dtype: torch.dtype = torch.float64,
) -> AbstractParameterEncodingRule[Any]:
    """Makes a rule the way the encoder will: from its configuration through the registry."""
    resolved = resolveComponent(parameterEncodingRegistry(), data)
    return resolved.entry.builder(
        resolved.config,
        Real("angle", 0.0, 360.0),
        EncoderConfig() if options is None else options,
        dtype,
    )
