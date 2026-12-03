"""The `level_set_estimate_v1` analysis: which candidates are above, below or uncertain."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.LevelSetEstimateConfig import LevelSetEstimateConfig
from planexs.analyses.LevelSetEstimateResult import LevelSetEstimateResult
from planexs.analyses.levelSetLabel import levelSetLabel
from planexs.analyses.LevelSetPoint import LevelSetPoint
from planexs.analyses.parameterizationKey import parameterizationKey
from planexs.analyses.registerAnalysis import registerAnalysis
from planexs.analyses.sampleCandidateParameterizations import sampleCandidateParameterizations
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.core.ConfigError import ConfigError
from planexs.encoding.ParameterEncoding import LevelValue
from planexs.goals.LevelSetGoal import LevelSetGoal
from planexs.surrogates.Surrogate import Surrogate


@registerAnalysis(
    "level_set_estimate_v1",
    config=LevelSetEstimateConfig,
    description=(
        "The estimate of the level set of an outcome: candidate points above, below or "
        "uncertain by a posterior band, and the points nearest to the level."
    ),
    needs=frozenset({"goal:level_set", "posterior:marginal_normal"}),
)
class LevelSetEstimate(AbstractAnalysis[LevelSetEstimateConfig, LevelSetEstimateResult]):
    """The estimate of where an outcome crosses a level, from what the surrogate believes
    (specification 5.10; FR20, FR24).

    It is the answer to a level-set goal: the goal names one outcome and a level, and the
    analysis classifies a set of candidate points of the search space as above the level,
    below it, or uncertain, with a posterior band, and reports the candidates nearest to the
    level as the boundary estimate. For a continuous outcome the boundary is where its value
    crosses the level, and for a binary one it is where the probability of the label crosses
    it, for example the boundary between two phases of a material.

    **The band.** The posterior of the latent function at a candidate has a mean and a
    standard deviation, and the band is the mean plus or minus `band_width` standard
    deviations. A candidate is `"above"` if the whole band is above the level, `"below"` if
    the whole band is below it, and `"uncertain"` if the band holds it (`levelSetLabel`). A
    wider band calls more candidates uncertain. The share of uncertain candidates is what says
    how well the level set is resolved, and a result gives it as `fraction_uncertain`.

    **The space.** The comparison is made on the latent function of the surrogate, with no
    observation noise: the result says so in `space` (specification 3.11). For a Gaussian
    surrogate the latent function is in the units of the outcome and the level is used as it
    is. For a surrogate with a link, such as the classifier of a binary outcome, the latent
    function is on the scale of the link, and the level of the goal, a probability, is turned
    into the threshold on the latent function by `Surrogate.latentLevel` (0 for the level 0.5
    under a probit link). The result carries both, `level` and `latent_level`. The mean and the
    band are in the latent space and are not probabilities.

    **The candidates** are either a sample of `n_candidates` feasible points of the search
    space, with the repeats removed, or the `grid` of parameterizations that the caller gave,
    classified as they are. The sample is drawn by the feasible sampler inside the constraints,
    from the random sources of the state, so the same state gives the same estimate
    (specification 3.7). It is a sample of the whole search space, and not of the observed
    points: the level set is a property of the function, and the points that were evaluated
    lie where the search went, not where the boundary is. The surrogate predicts every
    candidate in one batched call.

    **The boundary** is the `n_boundary_points` candidates whose mean is nearest to the latent
    level, nearest first. It is where the surrogate puts the crossing. It is a set of points of
    the candidates and not a curve, so its resolution is that of the candidates, and a level
    that the function never reaches gives the nearest points, none of them uncertain.

    **A surrogate on demand.** The model is always asked for: with too little data the provider
    raises, and the error is passed on, because there is no estimate to give without a model
    (the answer of `best_posterior_mean_v1` for a study with no trial is an empty one, and an
    estimate has no empty form: it needs a level on the latent scale, which only a surrogate
    can give). The goal is checked first, so that no model is fitted for a goal that this
    analysis cannot answer. The surrogate must model the outcome of the goal, and may model
    more.

    Needs `goal:level_set` and `posterior:marginal_normal` (a normal marginal at each point,
    which gives a mean and a standard deviation): the compatibility check refuses it for a goal
    of another type and for a surrogate without one, before it runs.
    """

    def compute(
        self, state: AnalysisState, provider: SurrogateProvider
    ) -> LevelSetEstimateResult:
        """The level-set estimate of the state.

        Args:
            state: The read-only state of the study. Its goal must be a level-set goal.
            provider: Gives the surrogate fitted to the history. It is asked once, after the
                goal has been checked.

        Returns:
            The result: the classified candidates, the boundary and the counts, in the latent
            space of the surrogate.

        Raises:
            ConfigError: if the goal is not a level-set goal, its level is not usable for the
                outcome, the surrogate does not model the outcome of the goal, or the sampler
                finds no feasible candidate. The message names the analysis.
            ParameterizationError: if a point of the `grid` is not legal for the problem. The
                message names its position in the grid.
            Exception: whatever the provider raises when it cannot give a surrogate, for
                example `ModelNotReadyError` for a history with too few completed trials.
        """
        goal = self._requireLevelSetGoal(state)
        level = goal.effectiveLevel(state.problem)
        surrogate = provider.surrogate()
        outcome = goal.config.outcome
        if outcome not in surrogate.outcome_names:
            raise ConfigError(
                f"The {self.label} estimates the level set of {outcome!r}, but the surrogate "
                f"models only {list(surrogate.outcome_names)!r}.",
                component=self.label,
                field_path="goal.outcome",
                suggestion="use a surrogate that models the outcome of the goal",
            )
        latent_level = surrogate.latentLevel(level)
        parameterizations, source = self._candidates(state, surrogate)
        prediction = surrogate.predict(parameterizations)
        points = [
            self._classify(parameters, mean, std, latent_level)
            for parameters, mean, std in zip(
                parameterizations,
                prediction.mean[outcome],
                prediction.std[outcome],
                strict=True,
            )
        ]
        # Python's sort is stable: a tie in the distance goes to the candidate that came first.
        nearest = sorted(points, key=lambda point: abs(point.mean - latent_level))
        return LevelSetEstimateResult(
            analysis=self.config.type,
            history_version=state.history_version,
            outcome=outcome,
            level=level,
            latent_level=latent_level,
            space=prediction.space,
            band_width=self.config.band_width,
            candidate_source=source,
            n_above=sum(point.label == "above" for point in points),
            n_below=sum(point.label == "below" for point in points),
            n_uncertain=sum(point.label == "uncertain" for point in points),
            candidates=tuple(points),
            boundary=tuple(nearest[: self.config.n_boundary_points]),
        )

    def _requireLevelSetGoal(self, state: AnalysisState) -> LevelSetGoal:
        """The goal of the state, which must be a level-set goal.

        Args:
            state: The state of the study.

        Returns:
            The goal.

        Raises:
            ConfigError: if the goal is of another type. The message names the analysis.
        """
        goal = state.goal
        if not isinstance(goal, LevelSetGoal):
            raise ConfigError(
                f"The {self.label} answers a level-set goal, but the goal is {goal.label}.",
                component=self.label,
                field_path="goal",
                suggestion="use a level-set goal, or an analysis that answers this goal",
            )
        return goal

    def _candidates(
        self, state: AnalysisState, surrogate: Surrogate
    ) -> tuple[list[Mapping[str, LevelValue]], Literal["sample", "grid"]]:
        """The candidate points to classify: the caller's grid, or a sample of the space.

        Args:
            state: The state, which gives the random stream of this analysis.
            surrogate: The surrogate, which gives the problem and the encoder.

        Returns:
            The parameterizations in the order they are classified, and where they came from.
            A grid is returned as it was given. A sample has its repeats removed, keeping the
            first of each, so that a space with few points is not classified point by point
            over and over.

        Raises:
            ConfigError: if there is no grid and the constraints leave no feasible point to
                draw. The message names the analysis.
        """
        if self.config.grid is not None:
            return list(self.config.grid), "grid"
        sample = sampleCandidateParameterizations(
            state,
            surrogate,
            count=self.config.n_candidates,
            sampling=self.config.sampling,
            component=self.label,
            path=f"analysis.{self.config.type}",
            field_path="n_candidates",
            suggestion="give a grid of candidate points, or check that the constraints of the "
            "search space leave a feasible region",
        )
        seen: set[tuple[tuple[str, LevelValue], ...]] = set()
        distinct: list[Mapping[str, LevelValue]] = []
        for parameters in sample:
            key = parameterizationKey(parameters)
            if key not in seen:
                seen.add(key)
                distinct.append(parameters)
        return distinct, "sample"

    def _classify(
        self,
        parameters: Mapping[str, LevelValue],
        mean: float,
        std: float,
        latent_level: float,
    ) -> LevelSetPoint:
        """The candidate with its band and its label.

        Args:
            parameters: The parameterization.
            mean: The posterior mean of the latent function there.
            std: The posterior standard deviation of the latent function there.
            latent_level: The level on the latent function.

        Returns:
            The point. The band is written with the same arithmetic that the result checks it
            with, so a result that this analysis builds is always one that can be built.
        """
        spread = self.config.band_width * std
        lower = mean - spread
        upper = mean + spread
        return LevelSetPoint(
            parameters=parameters,
            mean=mean,
            std=std,
            lower=lower,
            upper=upper,
            label=levelSetLabel(lower, upper, latent_level),
        )
