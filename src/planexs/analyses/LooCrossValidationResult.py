"""The result of the leave-one-out analysis: held-out predictions and their coverage."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from planexs.analyses.AnalysisResult import AnalysisResult
from planexs.analyses.OutcomeCrossValidation import OutcomeCrossValidation
from planexs.core.ConfigError import ConfigError


class LooCrossValidationResult(AnalysisResult):
    """How well a surrogate predicts each of its observations from the others
    (specification 5.10; FR8).

    **What it describes** (specification 3.11): the predictive distribution of each held-out
    *observation*, not of the latent function, so `space` is always `"response"` and the
    observation noise is always included. That is the distribution that the observed value can
    be compared with. For each outcome it holds one `HeldOutPoint` for each completed trial
    and, for each of the `coverage_levels`, the share of the points whose observation fell in
    the central interval of that probability.

    **What it does not describe.** The hyperparameters of the model are those fitted to all the
    observations: no model is refitted without a point (see `LooCrossValidation`). A model
    fitted to few observations says little about itself, so the result says how many there were
    and whether the builder judged that count too small to trust.

    A result is checked when it is built: the levels are distinct and inside `(0, 1)`, the
    outcomes have distinct names, each holds one point for each of the `n_observations` trials
    (the same trials in the same order for every outcome) and a coverage for each level that
    follows from its points. A stored result whose coverage or residual was changed does not
    load. It is frozen, and so is everything in it, and is written as JSON with `toDict`.

    Attributes:
        space: Always `"response"`: the numbers describe observations.
        includes_observation_noise: Always `True`.
        n_observations: How many completed trials there were, each held out in turn.
        is_low_data: Whether the builder judged that count too small for the model to be
            trusted.
        coverage_levels: The probabilities of the intervals, in the order configured.
        outcomes: The diagnostics of each outcome of the surrogate, in its order.
    """

    space: Literal["response"]
    includes_observation_noise: Literal[True]
    n_observations: int = Field(ge=1, strict=True)
    is_low_data: bool = Field(strict=True)
    coverage_levels: tuple[Annotated[float, Field(gt=0.0, lt=1.0)], ...] = Field(min_length=1)
    outcomes: tuple[OutcomeCrossValidation, ...] = Field(min_length=1)

    def forOutcome(self, outcome: str) -> OutcomeCrossValidation:
        """The diagnostics of one outcome.

        Args:
            outcome: The name of an outcome of the result.

        Returns:
            Its record.

        Raises:
            ConfigError: if the result has no such outcome. The message lists those it has.
        """
        for record in self.outcomes:
            if record.outcome == outcome:
                return record
        raise ConfigError(
            f"The result holds no outcome {outcome!r}; it holds "
            f"{[record.outcome for record in self.outcomes]!r}.",
            component="leave-one-out result",
            field_path="outcome",
            suggestion="ask for one of the outcomes of the result",
        )

    @model_validator(mode="after")
    def _requireConsistentOutcomes(self) -> Self:
        """Checks the levels, the outcomes, their points and their coverage.

        Returns:
            The result itself.

        Raises:
            ValueError: naming what is wrong, if a level or an outcome name repeats, an
                outcome does not hold one point for each trial, outcomes hold different
                trials, or a coverage does not follow from the points.
        """
        levels = self.coverage_levels
        if len(set(levels)) != len(levels):
            raise ValueError(f"The coverage levels must be distinct, but got {list(levels)}")
        names = [record.outcome for record in self.outcomes]
        if len(set(names)) != len(names):
            raise ValueError(f"The outcomes of a result must be distinct, but got {names}")
        trial_ids = [point.trial_id for point in self.outcomes[0].points]
        if len(set(trial_ids)) != len(trial_ids):
            raise ValueError(f"A trial is held out once, but the ids are {trial_ids}")
        for record in self.outcomes:
            held_out = [point.trial_id for point in record.points]
            if len(held_out) != self.n_observations or held_out != trial_ids:
                raise ValueError(
                    f"Outcome {record.outcome!r} holds out the trials {held_out}: every "
                    f"outcome holds out the same {self.n_observations} trials, in the same "
                    "order"
                )
            expected = tuple(
                OutcomeCrossValidation.empiricalCoverage(record.points, level)
                for level in levels
            )
            if record.coverage != expected:
                raise ValueError(
                    f"Outcome {record.outcome!r} reports the coverage {record.coverage}, but "
                    f"its points give {expected} at the levels {levels}"
                )
        return self
