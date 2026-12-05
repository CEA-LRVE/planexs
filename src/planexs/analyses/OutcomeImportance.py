"""The sensitivity indices of one outcome, for each searched parameter."""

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


class OutcomeImportance(BaseModel):
    """How much each searched parameter matters for one outcome, as the variance-based
    (Sobol) indices of the surrogate's posterior mean (specification 5.10, FR6).

    It is a part of `ParameterImportanceResult`, so it is frozen like the result it is in: no
    field can be assigned, and the two mappings are read-only copies. They map each searched
    parameter, in the order of the search space, to an index:

    - `first_order`: the share of the variance of the outcome that the parameter explains on
      its own, averaged over all values of the others. If the outcome were a sum of one
      function of each parameter, these would add up to 1.
    - `total_order`: the share that would be left unexplained if every other parameter were
      known, which counts the parameter's interactions with the others as well. It is never
      below the first-order index in truth, and the gap between the two is the part of its
      influence that the parameter has only together with others.

    The indices are estimates and they are not clipped: sampling error can put one slightly
    below 0 or above 1, and the result reports it as it is. If the outcome does not vary over
    the sample (`variance` is 0), there is no variance to share out and every index is `None`.
    The result checks this when it is built: the indices are all numbers or all `None`, never
    some of each.

    A record is compared by value, hashed by its contents and written as JSON by `toDict` of
    the result that holds it.

    Attributes:
        outcome: The name of the outcome.
        variance: The variance of the posterior mean over the sample, in the squared unit of
            the outcome (or of its latent function, for a binary outcome), zero or more.
        first_order: Parameter name to first-order index, or `None`.
        total_order: Parameter name to total-order index, or `None`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    outcome: str = Field(strict=True)
    variance: float = Field(ge=0.0)
    first_order: Mapping[str, float | None]
    total_order: Mapping[str, float | None]

    @property
    def parameters(self) -> tuple[str, ...]:
        """The parameter names, in the order of the search space (cheap, snake_case)."""
        return tuple(self.first_order)

    @field_validator("first_order", "total_order", mode="after")
    @classmethod
    def _freeze(cls, value: Mapping[str, float | None]) -> Mapping[str, float | None]:
        """Stores a validated mapping as a read-only copy of itself."""
        return MappingProxyType(dict(value))

    @field_serializer("first_order", "total_order")
    def _dump(self, value: Mapping[str, float | None]) -> dict[str, float | None]:
        """Writes a read-only mapping back as plain JSON-compatible data."""
        return dict(value)

    @model_validator(mode="after")
    def _requireConsistentIndices(self) -> Self:
        """Checks that both mappings name the same parameters, and that the indices are all
        numbers if the outcome varies and all `None` if it does not.

        Returns:
            The record itself.

        Raises:
            ValueError: naming the parameters or the kind of index, if the two mappings do not
                name the same parameters, are empty, or mix numbers with `None`, or if the
                indices are numbers for an outcome with no variance or `None` for one with.
        """
        if list(self.first_order) != list(self.total_order):
            raise ValueError(
                f"first_order and total_order must name the same parameters in the same "
                f"order, but they name {list(self.first_order)} and {list(self.total_order)}"
            )
        if not self.first_order:
            raise ValueError("An outcome has an index for at least one parameter")
        has_variance = self.variance > 0.0
        for kind, indices in (
            ("first_order", self.first_order),
            ("total_order", self.total_order),
        ):
            for name, index in indices.items():
                if (index is not None) != has_variance:
                    raise ValueError(
                        f"The {kind} index of {name!r} is {index!r}, but the variance of "
                        f"outcome {self.outcome!r} is {self.variance!r}: the indices are "
                        "numbers if the outcome varies and None if it does not"
                    )
        return self

    def __hash__(self) -> int:
        """Hashes the contents: equal records hold equal items, and the read-only mappings a
        record holds cannot be hashed themselves.
        """
        return hash(
            (
                self.outcome,
                self.variance,
                tuple(self.first_order.items()),
                tuple(self.total_order.items()),
            )
        )
