"""The result of the parameter-importance analysis: the Sobol indices of each outcome."""

from __future__ import annotations

from typing import Self

from pydantic import Field, model_validator

from planexs.analyses.AnalysisResult import AnalysisResult
from planexs.analyses.OutcomeImportance import OutcomeImportance
from planexs.core.ConfigError import ConfigError
from planexs.surrogates.PredictionSpace import PredictionSpace


class ParameterImportanceResult(AnalysisResult):
    """How much each searched parameter matters for each outcome, according to the surrogate
    (specification 5.10; FR6, FR8).

    **What it describes.** The importance of a parameter here is a property of the model and
    not of the system that was measured: the indices are the variance-based (Sobol) indices of
    the surrogate's posterior mean over the search space, with every searched parameter drawn
    independently from the distribution the space's sampler draws from. `space` says which
    function that is (specification 3.11): the latent function of the surrogate, with no
    observation noise, and for a binary outcome that is the latent function of the classifier
    on the scale of its link, and not the probability. The uncertainty of the model is not
    propagated, so the result says what the model's best guess depends on. A model fitted to
    few observations has an importance that means little, so the result says how many the
    model was fitted on and whether the builder judged that count too small to trust.

    **The numbers** are estimates from `n_samples` points of a Saltelli scheme and carry the
    error of such an estimate, which shrinks as `n_samples` grows and is not reported by the
    result. They are not clipped: see `OutcomeImportance`. Parameters that are fixed or
    derived are not searched and are not in the result.

    A result is checked when it is built: the outcomes have distinct names, and each reports
    the same parameters in the same order. It is frozen, and so is everything in it, and is
    written as JSON with `toDict`.

    Attributes:
        space: The space of the function that was analysed.
        n_samples: The base sample size `N` of the Saltelli scheme, at least 2.
        n_observations: How many observations the surrogate was fitted on.
        is_low_data: Whether the builder judged that count too small for the model to be
            trusted.
        outcomes: The importance of each analysed outcome, at least one.
    """

    space: PredictionSpace
    n_samples: int = Field(ge=2, strict=True)
    n_observations: int = Field(ge=0, strict=True)
    is_low_data: bool = Field(strict=True)
    outcomes: tuple[OutcomeImportance, ...] = Field(min_length=1)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """The names of the searched parameters, in the order of the search space (cheap,
        snake_case).
        """
        return self.outcomes[0].parameters

    @property
    def n_evaluations(self) -> int:
        """How many times the surrogate was evaluated: `N * (d + 2)` for `d` searched
        parameters (cheap arithmetic, snake_case).
        """
        return self.n_samples * (len(self.parameter_names) + 2)

    def forOutcome(self, outcome: str) -> OutcomeImportance:
        """The importance of one outcome.

        Args:
            outcome: The name of an analysed outcome.

        Returns:
            Its record.

        Raises:
            ConfigError: if the outcome was not analysed. The message lists those that were.
        """
        for record in self.outcomes:
            if record.outcome == outcome:
                return record
        raise ConfigError(
            f"The outcome {outcome!r} was not analysed; the result holds "
            f"{[record.outcome for record in self.outcomes]!r}.",
            component="parameter importance result",
            field_path="outcome",
            suggestion="ask for one of the analysed outcomes",
        )

    @model_validator(mode="after")
    def _requireConsistentOutcomes(self) -> Self:
        """Checks that the outcomes are distinct and report the same parameters.

        Returns:
            The result itself.

        Raises:
            ValueError: naming the outcome, if two outcomes have the same name or one reports
                other parameters than the first.
        """
        names = [record.outcome for record in self.outcomes]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(
                f"The outcomes of a result must be distinct, but {repeated} repeat"
            )
        expected = self.outcomes[0].parameters
        for record in self.outcomes[1:]:
            if record.parameters != expected:
                raise ValueError(
                    f"Outcome {record.outcome!r} reports the parameters "
                    f"{record.parameters!r}, but outcome {self.outcomes[0].outcome!r} reports "
                    f"{expected!r}: every outcome is analysed over the same parameters"
                )
        return self

    def __hash__(self) -> int:
        """Hashes the contents: equal results hold equal items."""
        return hash(
            (
                self.analysis,
                self.history_version,
                self.space,
                self.n_samples,
                self.n_observations,
                self.is_low_data,
                self.outcomes,
            )
        )
