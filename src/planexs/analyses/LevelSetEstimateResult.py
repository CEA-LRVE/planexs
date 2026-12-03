"""The result of the level-set estimate: the candidates, their labels and the boundary."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from planexs.analyses.AnalysisResult import AnalysisResult
from planexs.analyses.levelSetLabel import levelSetLabel
from planexs.analyses.LevelSetPoint import LevelSetPoint
from planexs.surrogates.PredictionSpace import PredictionSpace


class LevelSetEstimateResult(AnalysisResult):
    """The estimate of the level set of one outcome: which candidate points are above the
    level, which are below it, which cannot be told, and the ones nearest to the level
    (specification 5.10; FR20, FR24).

    **What the numbers are.** `space` says what the mean, the standard deviation and the band
    of every point describe, which is never left to be guessed (specification 3.11): the
    latent function of the surrogate, with no observation noise. For a continuous outcome that
    is the function in the units of the outcome. For a binary outcome it is the latent
    function of the classifier, on the scale of its link (a probit scale), and not the
    probability: `level` is the level of the goal, a probability, and `latent_level` is the
    threshold on the latent function at which the response equals it (0 for the level 0.5
    under a probit link), which is what the band is compared with. For a surrogate with no link
    the two are the same number.

    **The labels** follow from the band alone: `"above"` where the whole band is above the
    latent level, `"below"` where the whole band is below it, `"uncertain"` where the band
    holds it, and `band_width` is how wide the band is. A result is checked when it is built:
    every label must follow from the band and the latent level, every band from the mean, the
    standard deviation and `band_width`, the counts from the labels, and the boundary must be
    candidates in the order of their distance to the level. A result that says otherwise
    cannot be made.

    **The boundary** is the `n_boundary_points` candidates whose mean is nearest to the latent
    level, nearest first, and a tie goes to the candidate that came first. It is where the
    surrogate puts the crossing, and each point carries its label, so a reader sees whether
    the model is sure about it. If the function never reaches the level over the candidates,
    the boundary holds the nearest points anyway and none of them is uncertain, which the
    counts show.

    **The candidates** are a sample of the search space or the grid that the caller gave, said
    in `candidate_source`, in the order they were classified.

    A result is frozen, and so is everything in it, and is written as JSON with `toDict`.

    Attributes:
        outcome: The name of the outcome whose level set is estimated.
        level: The level of the goal: in the units of the outcome for a continuous outcome, a
            probability for a binary one.
        latent_level: The level on the latent function that the posterior is compared with.
        space: The space of the means, standard deviations and bands.
        band_width: The half-width of the band, in posterior standard deviations.
        candidate_source: `"sample"` if the candidates were drawn from the search space,
            `"grid"` if the caller gave them.
        n_above: How many candidates are labelled `"above"`.
        n_below: How many candidates are labelled `"below"`.
        n_uncertain: How many candidates are labelled `"uncertain"`.
        candidates: The classified candidates, at least one.
        boundary: The candidates nearest to the level, nearest first, at least one.
    """

    outcome: str = Field(strict=True)
    level: float
    latent_level: float
    space: PredictionSpace
    band_width: float = Field(ge=0.0)
    candidate_source: Literal["sample", "grid"]
    n_above: int = Field(ge=0, strict=True)
    n_below: int = Field(ge=0, strict=True)
    n_uncertain: int = Field(ge=0, strict=True)
    candidates: tuple[LevelSetPoint, ...] = Field(min_length=1)
    boundary: tuple[LevelSetPoint, ...] = Field(min_length=1)

    @property
    def n_candidates(self) -> int:
        """How many candidates were classified (a length: cheap, snake_case)."""
        return len(self.candidates)

    @property
    def fraction_uncertain(self) -> float:
        """The share of the candidates that are uncertain, between 0 and 1: what a stopping
        criterion reads to decide whether the level set is resolved (a division: cheap,
        snake_case).
        """
        return self.n_uncertain / len(self.candidates)

    @model_validator(mode="after")
    def _requireConsistentEstimate(self) -> Self:
        """Checks that the labels, the bands, the counts and the boundary agree.

        Returns:
            The result itself.

        Raises:
            ValueError: naming the candidate or the field, if a band is not the one that the
                mean, the standard deviation and `band_width` give, a label does not follow
                from its band and the latent level, a count does not match the labels, or the
                boundary holds a point that is not a candidate, is out of the order of the
                distance to the level, or has more points than there are candidates.
        """
        counts = {"above": 0, "below": 0, "uncertain": 0}
        for position, point in enumerate(self.candidates):
            spread = self.band_width * point.std
            if point.lower != point.mean - spread or point.upper != point.mean + spread:
                raise ValueError(
                    f"The band of candidate {position} is [{point.lower!r}, {point.upper!r}], "
                    f"but its mean {point.mean!r}, its std {point.std!r} and the band_width "
                    f"{self.band_width!r} give [{point.mean - spread!r}, "
                    f"{point.mean + spread!r}]"
                )
            expected = levelSetLabel(point.lower, point.upper, self.latent_level)
            if point.label != expected:
                raise ValueError(
                    f"The label of candidate {position} is {point.label!r}, but its band "
                    f"[{point.lower!r}, {point.upper!r}] against the latent level "
                    f"{self.latent_level!r} gives {expected!r}"
                )
            counts[point.label] += 1
        stated = {
            "above": self.n_above,
            "below": self.n_below,
            "uncertain": self.n_uncertain,
        }
        if stated != counts:
            raise ValueError(
                f"The counts n_above, n_below and n_uncertain are {stated!r}, but the labels "
                f"of the candidates are {counts!r}"
            )
        if len(self.boundary) > len(self.candidates):
            raise ValueError(
                f"The boundary has {len(self.boundary)} points, more than the "
                f"{len(self.candidates)} candidates it is chosen from"
            )
        distances = [abs(point.mean - self.latent_level) for point in self.boundary]
        if distances != sorted(distances):
            raise ValueError(
                "The boundary must be in the order of the distance of its points to the "
                f"latent level, nearest first, but the distances are {distances!r}"
            )
        for position, point in enumerate(self.boundary):
            if point not in self.candidates:
                raise ValueError(f"Boundary point {position} is not one of the candidates")
        return self

    def __hash__(self) -> int:
        """Hashes the contents: equal results hold equal items."""
        return hash(
            (
                self.analysis,
                self.history_version,
                self.outcome,
                self.level,
                self.latent_level,
                self.space,
                self.band_width,
                self.candidate_source,
                self.n_above,
                self.n_below,
                self.n_uncertain,
                self.candidates,
                self.boundary,
            )
        )
