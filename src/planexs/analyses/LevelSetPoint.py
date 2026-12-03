"""One candidate point of a level-set estimate, with its posterior band and its label."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from planexs.encoding.ParameterEncoding import LevelValue


class LevelSetPoint(BaseModel):
    """A candidate point, what the surrogate predicts there, and which side of the level it
    is on (specification 5.10; FR20).

    It is a part of `LevelSetEstimateResult`, so it is frozen like the result it is in: no
    field can be assigned, and the parameterization it holds is a read-only copy. Its numbers
    describe the latent function of the surrogate with no observation noise, in the space that
    the result names (`space`): the mean and the standard deviation of the posterior of the
    function at the point, and the band that they give, from `lower` to `upper`.

    **The label** says where the whole band lies against the level that the posterior is
    compared with (`latent_level` of the result): `"above"` if the lower end of the band is
    above it, `"below"` if the upper end is below it, and `"uncertain"` if the band holds it.
    The result checks the label against the band when it is built, so a label that does not
    follow from the band cannot be stored.

    A point is compared by value, hashed by its contents and written as JSON by `toDict` of
    the result that holds it.

    Attributes:
        parameters: The parameterization of the point, on natural values.
        mean: The posterior mean of the latent function at the point.
        std: The posterior standard deviation of the latent function at the point, which is
            never negative.
        lower: The lower end of the band, `mean - band_width * std`.
        upper: The upper end of the band, `mean + band_width * std`.
        label: `"above"`, `"below"` or `"uncertain"`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    parameters: Mapping[str, LevelValue]
    mean: float
    std: float = Field(ge=0.0)
    lower: float
    upper: float
    label: Literal["above", "below", "uncertain"]

    @field_validator("parameters", mode="after")
    @classmethod
    def _freezeParameters(cls, value: Mapping[str, LevelValue]) -> Mapping[str, LevelValue]:
        """Stores a validated parameterization as a read-only copy of itself."""
        return MappingProxyType(dict(value))

    @field_serializer("parameters")
    def _dumpParameters(self, value: Mapping[str, LevelValue]) -> dict[str, LevelValue]:
        """Writes the read-only parameterization back as plain JSON-compatible data."""
        return dict(value)

    @model_validator(mode="after")
    def _requireOrderedBand(self) -> Self:
        """Checks that the band holds the mean, as a band around it does.

        Returns:
            The point itself.

        Raises:
            ValueError: naming the numbers, if `lower` is above `mean` or `upper` is below it.
        """
        if not self.lower <= self.mean <= self.upper:
            raise ValueError(
                f"The band of a point is around its mean, so lower <= mean <= upper must "
                f"hold, but lower is {self.lower!r}, mean {self.mean!r} and upper "
                f"{self.upper!r}"
            )
        return self

    def __hash__(self) -> int:
        """Hashes the contents: equal points hold equal items, and the read-only mapping a
        point holds cannot be hashed itself.
        """
        return hash(
            (
                tuple(sorted(self.parameters.items())),
                self.mean,
                self.std,
                self.lower,
                self.upper,
                self.label,
            )
        )
