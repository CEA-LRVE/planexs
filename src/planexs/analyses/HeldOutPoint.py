"""One observation that the model predicted without having been conditioned on it."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class HeldOutPoint(BaseModel):
    """What a leave-one-out diagnostic says about one completed trial for one outcome: what was
    observed, what the model predicts when it is conditioned on the other observations only,
    and how many standard deviations separate the two (specification 5.10, FR8).

    It is an immutable record, part of a `LooCrossValidationResult`.

    Attributes:
        trial_id: The identifier of the completed trial that was held out.
        observed: The value that the trial observed, in the units of the outcome.
        mean: The predictive mean of that observation, from the others, in the units of the
            outcome.
        std: Its predictive standard deviation, observation noise included, in the units of
            the outcome.
        standardized_residual: The observation minus its predictive mean, divided by the
            predictive standard deviation, all three taken in the space in which the model is
            Gaussian. For a model that rescales its outcomes linearly (standardization) this
            equals `(observed - mean) / std`. For one that transforms them nonlinearly (a
            logarithm) it does not: see `LooCrossValidation`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    trial_id: int = Field(ge=0, strict=True)
    observed: float
    mean: float
    std: float = Field(ge=0.0)
    standardized_residual: float
