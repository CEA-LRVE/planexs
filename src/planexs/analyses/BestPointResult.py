"""The result of the best-point analyses: the point that answers an optimize goal."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal, Self

from pydantic import Field, field_serializer, field_validator, model_validator

from planexs.analyses.AnalysisResult import AnalysisResult

# `bool` first, `int` before `float`: see `Trial`.
_ParameterValue = bool | int | float | str


class BestPointResult(AnalysisResult):
    """The best point of a study for an optimize goal, and what it was ranked by
    (specification 5.10; FR2, FR15).

    Several analyses answer the question "what is the best point?": the best observed trial,
    the observed point with the best posterior mean, the best of a sample of candidates. They
    differ in what they rank, not in what they say, so they share this result and name
    themselves in `analysis` (see `AnalysisResult`). An analysis that ranks points by another
    rule (a lower confidence bound, a probability of being feasible) gives its answer in the
    same form.

    **An empty answer is an answer.** A study with no completed trial has no best point, and so
    has one in which no trial meets the outcome constraints of the goal. The result then has
    no `parameters`, `values`, `std` or `trial_id`, and the counts say why: `n_completed` is
    the number of completed trials that were looked at and `n_feasible` how many of them met
    the constraints.

    **What the numbers are.** `source` says what `values` describe, which is never left to be
    guessed (specification 3.11). With `"observed"` they are what the trial measured, and
    there is no `std`. With `"posterior_mean"` they are the mean that the surrogate predicts
    at the point, for the latent function (no observation noise), in the units of the
    outcomes, and `std` is the standard deviation of that belief. A point that was never
    evaluated can be a posterior-mean answer, and then it is no trial and has no `trial_id`.

    **Ties.** When several trials reach exactly the same best score, the first of them is the
    answer (`trial_id`), and every one of them is listed in `tied_trial_ids`, so that a
    reader who prefers another is not told that the choice was forced. A tie is an exact
    equality of the score: this is a comparison of numbers that were observed or predicted,
    not a tolerance.

    A result is checked when it is built: the point is complete or absent, the answer is among
    the tied trials, and a measured value has no standard deviation. It is frozen, and so are
    the mappings it holds (read-only copies), so it can be compared, hashed and written as
    JSON with `toDict`.

    Attributes:
        source: What the values describe: `"observed"` or `"posterior_mean"`.
        n_completed: The completed trials that were looked at, a non-negative integer.
        n_feasible: How many of them met the outcome constraints of the goal under the values
            that the analysis ranks by (all of them if the constraints were not applied). Never
            more than `n_completed`.
        trial_id: The identifier of the trial of the best point, or `None` if there is no best
            point, or it is a candidate that was never evaluated.
        tied_trial_ids: The identifiers, in ascending order, of every trial whose score equals
            the best one. It holds `trial_id` when that is not `None`. Empty if the best point
            is not a trial.
        parameters: The best parameterization, or `None` if there is no best point.
        values: The value of each outcome at the best point (observed, or the posterior mean),
            or `None` if there is no best point.
        std: The posterior standard deviation of each outcome at the best point, or `None` if
            there is no best point or the values are observed.
    """

    source: Literal["observed", "posterior_mean"]
    n_completed: int = Field(ge=0, strict=True)
    n_feasible: int = Field(ge=0, strict=True)
    trial_id: int | None = Field(default=None, ge=0, strict=True)
    tied_trial_ids: tuple[int, ...] = ()
    parameters: Mapping[str, _ParameterValue] | None = None
    values: Mapping[str, float] | None = None
    std: Mapping[str, float] | None = None

    @field_validator("parameters", "values", "std", mode="after")
    @classmethod
    def _freezeMappings(
        cls, value: Mapping[str, _ParameterValue | float] | None
    ) -> Mapping[str, _ParameterValue | float] | None:
        """Stores a validated mapping as a read-only copy of itself."""
        return None if value is None else MappingProxyType(dict(value))

    @field_serializer("parameters", "values", "std")
    def _dumpMappings(
        self, value: Mapping[str, _ParameterValue | float] | None
    ) -> dict[str, _ParameterValue | float] | None:
        """Writes a read-only mapping back as plain JSON-compatible data."""
        return None if value is None else dict(value)

    @model_validator(mode="after")
    def _requireConsistentAnswer(self) -> Self:
        """Checks that the pieces of the answer describe one point.

        Returns:
            The result itself.

        Raises:
            ValueError: naming the field, if `n_feasible` exceeds `n_completed`, the point is
                incomplete (a `trial_id`, `values`, `std` or tied trials without
                `parameters`, or `parameters` without `values`), `tied_trial_ids` is not
                ascending without repeats, `trial_id` is not among the tied trials, `std` is
                given for observed values, or `std` does not cover the outcomes of `values`.
        """
        if self.n_feasible > self.n_completed:
            raise ValueError(
                f"n_feasible is {self.n_feasible}, more than n_completed "
                f"({self.n_completed}): the feasible trials are some of the completed ones"
            )
        if list(self.tied_trial_ids) != sorted(set(self.tied_trial_ids)):
            raise ValueError(
                f"tied_trial_ids {list(self.tied_trial_ids)!r} must be in ascending order "
                "with no repeats"
            )
        if self.parameters is None:
            extras = [
                name
                for name, present in (
                    ("values", self.values is not None),
                    ("std", self.std is not None),
                    ("trial_id", self.trial_id is not None),
                    ("tied_trial_ids", bool(self.tied_trial_ids)),
                )
                if present
            ]
            if extras:
                raise ValueError(
                    f"There is no best point (parameters is None), but {', '.join(extras)} "
                    "is given: an empty answer has none of them"
                )
            return self
        if self.values is None:
            raise ValueError("values is None, but there is a best point: it needs the values")
        if self.trial_id is not None and self.trial_id not in self.tied_trial_ids:
            raise ValueError(
                f"trial_id {self.trial_id} is not in tied_trial_ids "
                f"{list(self.tied_trial_ids)!r}: the answer is one of the trials at the best "
                "score"
            )
        if self.std is not None:
            if self.source == "observed":
                raise ValueError(
                    "std is given for observed values: a measured value has no posterior "
                    "standard deviation"
                )
            if set(self.std) != set(self.values):
                raise ValueError(
                    f"std has the outcomes {sorted(self.std)!r}, but values has "
                    f"{sorted(self.values)!r}: they describe the same outcomes"
                )
        return self

    def __hash__(self) -> int:
        """Hashes the contents: equal results hold equal items, and the read-only mappings a
        result holds cannot be hashed themselves.
        """
        return hash(
            (
                self.analysis,
                self.history_version,
                self.source,
                self.n_completed,
                self.n_feasible,
                self.trial_id,
                self.tied_trial_ids,
                None if self.parameters is None else tuple(sorted(self.parameters.items())),
                None if self.values is None else tuple(sorted(self.values.items())),
                None if self.std is None else tuple(sorted(self.std.items())),
            )
        )
