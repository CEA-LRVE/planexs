"""One point of a Pareto front, with the trials that stand for it and its outcome values."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from planexs.encoding.ParameterEncoding import LevelValue


class ParetoPoint(BaseModel):
    """A point on the Pareto front of a study, and the values it was judged by
    (specification 5.10; FR2).

    A point is a parameterization that no other point beats in every objective at once. It is
    a part of `ParetoFrontResult`, so it is frozen like the result it is in: no field can be
    assigned, and the mappings it holds are read-only copies.

    **Trials.** `trial_ids` lists the completed trials that stand for the point, in ascending
    order. A front of observed values has one trial for each point: a trial that measured
    exactly what an earlier one measured is a point of its own, and the two do not dominate
    each other. A front of posterior means has one point for each distinct parameterization,
    because a model predicts one value at a point, and every trial that evaluated it is
    listed.

    **Values.** `values` is the value of every outcome that the analysis read at the point:
    what was measured for a front of observed values, or the posterior mean, in the units of
    the outcomes, for a front of posterior means. The latter comes with `std`, the posterior
    standard deviation of the latent function at the point; a measured value has none.

    A point is compared by value, hashed by its contents and written as JSON by `toDict` of the
    result that holds it.

    Attributes:
        trial_ids: The identifiers, in ascending order and with no repeats, of the completed
            trials this point stands for. There is at least one.
        parameters: The parameterization of the point, on natural values.
        values: The value of each outcome at the point.
        std: The posterior standard deviation of each outcome at the point, or `None` for
            observed values. When given it has the outcomes of `values`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    trial_ids: tuple[int, ...] = Field(min_length=1)
    parameters: Mapping[str, LevelValue]
    values: Mapping[str, float]
    std: Mapping[str, float] | None = None

    @field_validator("parameters", "values", "std", mode="after")
    @classmethod
    def _freezeMappings(
        cls, value: Mapping[str, LevelValue | float] | None
    ) -> Mapping[str, LevelValue | float] | None:
        """Stores a validated mapping as a read-only copy of itself."""
        return None if value is None else MappingProxyType(dict(value))

    @field_serializer("parameters", "values", "std")
    def _dumpMappings(
        self, value: Mapping[str, LevelValue | float] | None
    ) -> dict[str, LevelValue | float] | None:
        """Writes a read-only mapping back as plain JSON-compatible data."""
        return None if value is None else dict(value)

    @model_validator(mode="after")
    def _requireConsistentPoint(self) -> Self:
        """Checks that the pieces of the point describe one point.

        Returns:
            The point itself.

        Raises:
            ValueError: naming the field, if a trial identifier is negative or the identifiers
                are not in ascending order without repeats, `values` is empty, a standard
                deviation is negative, or `std` does not cover the outcomes of `values`.
        """
        if any(trial_id < 0 for trial_id in self.trial_ids):
            raise ValueError(f"trial_ids {list(self.trial_ids)!r} must not hold a negative id")
        if list(self.trial_ids) != sorted(set(self.trial_ids)):
            raise ValueError(
                f"trial_ids {list(self.trial_ids)!r} must be in ascending order with no "
                "repeats"
            )
        if not self.values:
            raise ValueError("values is empty: a point has the value of at least one outcome")
        if self.std is not None:
            if set(self.std) != set(self.values):
                raise ValueError(
                    f"std has the outcomes {sorted(self.std)!r}, but values has "
                    f"{sorted(self.values)!r}: they describe the same outcomes"
                )
            negative = sorted(name for name, std in self.std.items() if std < 0.0)
            if negative:
                raise ValueError(
                    f"std must not be negative, but it is for the outcomes {negative!r}"
                )
        return self

    def __hash__(self) -> int:
        """Hashes the contents: equal points hold equal items, and the read-only mappings a
        point holds cannot be hashed themselves.
        """
        return hash(
            (
                self.trial_ids,
                tuple(sorted(self.parameters.items())),
                tuple(sorted(self.values.items())),
                None if self.std is None else tuple(sorted(self.std.items())),
            )
        )
