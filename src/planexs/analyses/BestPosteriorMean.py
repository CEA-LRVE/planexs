"""The `best_posterior_mean_v1` analysis: the point with the best posterior mean."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from botorch.exceptions.errors import InfeasibilityError

from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.BestPointResult import BestPointResult
from planexs.analyses.BestPosteriorMeanConfig import BestPosteriorMeanConfig
from planexs.analyses.RankedPoint import RankedPoint
from planexs.analyses.registerAnalysis import registerAnalysis
from planexs.analyses.ScalarObjective import ScalarObjective
from planexs.analyses.selectBestPoint import selectBestPoint
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.core.ConfigError import ConfigError
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.encoding.EncodedConstraints import EncodedConstraints
from planexs.encoding.ParameterEncoding import LevelValue
from planexs.encoding.sampleFeasibleEncoded import sampleFeasibleEncoded
from planexs.surrogates.Surrogate import Surrogate

#: The key of a parameterization: its items sorted by name, so that two mappings with the same
#: values in another order are the same key. Names are unique, so sorting never compares
#: values.
_Key = tuple[tuple[str, LevelValue], ...]


@registerAnalysis(
    "best_posterior_mean_v1",
    config=BestPosteriorMeanConfig,
    description="The point with the best posterior mean, for a one-objective goal.",
    needs=frozenset({"goal:optimize", "objectives:single", "posterior:marginal_normal"}),
)
class BestPosteriorMean(AbstractAnalysis[BestPosteriorMeanConfig, BestPointResult]):
    """The point that the surrogate believes is best for an optimize goal (specification 5.10;
    FR2, FR8, FR15).

    It ranks points by the posterior mean of the scalar objective of the goal, as the surrogate
    predicts it, and not by what was measured (`best_observed_v1`). With noisy measurements the
    belief of a model fitted to all the data is a better estimate of the value of a
    configuration than the single measurement that happened to come out best, and it uses what
    the neighbouring trials say.

    **What it ranks** is the `candidates` setting: the parameterizations of the completed
    trials, or those and a sample of feasible points of the search space that were never
    evaluated, so the answer can be where the surrogate expects the optimum to lie. A
    parameterization evaluated several times is predicted once, and the trials stand for it
    together. A sampled point that repeats an observed one is dropped, so the answer is a trial
    whenever it is an observed point.

    **What the values are.** The predictions describe the latent function, without observation
    noise (`Surrogate.predict`, whose default this is): the result says so in its `source`, and
    carries the standard deviation of each value, so that an answer that is far from certain
    shows it (specification 3.11). The posterior mean of a point is in the units of the
    outcomes, and the objective is the one the search optimized (`ScalarObjective`): one
    outcome in its direction, or several that the goal's weights combine. A goal that optimizes
    several outcomes with no weights is a Pareto problem and is refused.

    **Constraints.** By default a point can be the answer only if the surrogate expects every
    outcome constraint of the goal to hold there: the posterior mean of the constrained outcome
    meets the bound. The uncertainty is not used, so a point that is probably feasible and
    probably not is judged by its mean. The answer is empty if no point is expected to be
    feasible.

    **A surrogate on demand.** The model is fitted only if there is at least one completed
    trial. With none, the answer is empty and the provider is not asked, so a study that has
    not started can be analysed. With too little data the provider raises, and the error is
    passed on. The model must cover every outcome the goal optimizes or constrains.

    **Randomness.** The sample comes from the random sources of the state, so the same state
    gives the same result (specification 3.7). Ties go to the earliest trial, and a trial is
    preferred to a sampled point.

    Needs `goal:optimize`, `objectives:single` and `posterior:marginal_normal` (a normal
    marginal at each point, which gives a mean and a standard deviation): the compatibility
    check refuses it for a goal of another type, a Pareto goal and a surrogate without one,
    before it runs.
    """

    def compute(self, state: AnalysisState, provider: SurrogateProvider) -> BestPointResult:
        """The point with the best posterior mean in the state.

        Args:
            state: The read-only state of the study.
            provider: Gives the surrogate fitted to the history. It is asked once, and only if
                there is a completed trial.

        Returns:
            The result, with `source` `"posterior_mean"`. It is empty if there is no completed
            trial or no point is expected to meet the outcome constraints.

        Raises:
            ConfigError: if the goal is not an optimize goal, it optimizes several outcomes
                with no weights, the surrogate does not cover an outcome that the goal
                optimizes or constrains, or the sampler finds no feasible point to rank. The
                message names the analysis.
        """
        objective = ScalarObjective.fromGoal(
            state.goal,
            component=self.label,
            use_outcome_constraints=self.config.respect_outcome_constraints,
        )
        completed = state.trialsIn(TrialState.completed)
        points: list[RankedPoint] = []
        if completed:
            surrogate = provider.surrogate()
            objective.requireCovered(
                surrogate.outcome_names, component=self.label, covered_by="the surrogate"
            )
            groups = _groupByParameterization(completed)
            candidates = [parameters for parameters, _ in groups]
            if self.config.candidates == "observed_and_sample":
                seen = {_keyOf(parameters) for parameters in candidates}
                candidates.extend(
                    parameters
                    for parameters in self._sampleParameterizations(state, surrogate)
                    if _keyOf(parameters) not in seen
                )
            points = _rankedPoints(surrogate, candidates, [ids for _, ids in groups])
        return selectBestPoint(
            points,
            objective,
            analysis=self.config.type,
            source="posterior_mean",
            history_version=state.history_version,
        )

    def _sampleParameterizations(
        self, state: AnalysisState, surrogate: Surrogate
    ) -> list[dict[str, LevelValue]]:
        """Draws the candidate sample: feasible points of the search space, never evaluated.

        The points are drawn by the sampler that the designs use, inside the constraints of
        the search space, on the encoding of the surrogate (so that what is decoded here is
        what the surrogate encodes again), with a seed that comes from the random sources of
        the state. The sampling settings of the configuration are those the constraints are
        built with, which is where the sampler reads them from, as for the designs.

        Args:
            state: The state, which gives the random stream of this analysis.
            surrogate: The surrogate, which gives the problem and the encoder.

        Returns:
            `n_candidates` parameterizations (fewer distinct ones if the feasible region holds
            fewer: the sampler repeats what it found).

        Raises:
            ConfigError: if the constraints leave no feasible point to draw. The sampler
                reports that in two ways, a `RuntimeError` when its rounds find nothing and
                the engine's `InfeasibilityError` when the linear constraints are an empty
                polytope, and both are turned into this error, which names the analysis.
        """
        encoder = surrogate.encoder
        generator = state.generatorFor(f"analysis.{self.config.type}")
        seed = int(generator.integers(np.iinfo(np.int32).max))
        constraints = EncodedConstraints(
            surrogate.problem.search_space, encoder, self.config.sampling
        )
        try:
            encoded = sampleFeasibleEncoded(
                encoder,
                constraints,
                self.config.n_candidates,
                seed=seed,
                snap=True,
            )
        except (RuntimeError, InfeasibilityError) as error:
            raise ConfigError(
                f"The {self.label} could not draw a candidate point inside the constraints of "
                f"the search space: {error}",
                component=self.label,
                field_path="candidates",
                suggestion="use candidates 'observed', or check that the constraints of the "
                "search space leave a feasible region",
            ) from error
        return [encoder.decode(row) for row in encoded]


def _keyOf(parameters: Mapping[str, LevelValue]) -> _Key:
    """The key of a parameterization, the same for equal mappings whatever their order.

    Args:
        parameters: A parameterization.

    Returns:
        Its items, sorted by name.
    """
    return tuple(sorted(parameters.items()))


def _groupByParameterization(
    trials: Sequence[Trial],
) -> list[tuple[Mapping[str, LevelValue], tuple[int, ...]]]:
    """Groups completed trials by parameterization: a model predicts one value per point.

    Args:
        trials: The completed trials, in the order they were made.

    Returns:
        One entry per distinct parameterization, in the order of its first trial: the
        parameterization and the identifiers of every trial that evaluated it.
    """
    groups: dict[_Key, tuple[Mapping[str, LevelValue], list[int]]] = {}
    for trial in trials:
        _, ids = groups.setdefault(_keyOf(trial.parameters), (trial.parameters, []))
        ids.append(trial.id)
    return [(parameters, tuple(ids)) for parameters, ids in groups.values()]


def _rankedPoints(
    surrogate: Surrogate,
    parameterizations: Sequence[Mapping[str, LevelValue]],
    trial_ids: Sequence[tuple[int, ...]],
) -> list[RankedPoint]:
    """Predicts the outcomes at the points and pairs each with its trials.

    Args:
        surrogate: The fitted surrogate.
        parameterizations: The points to predict, observed ones first.
        trial_ids: For the first points, the trials that evaluated each, in the same order. The
            points after them (the sample) are no trial's.

    Returns:
        One ranked point for each parameterization, with the posterior mean and the standard
        deviation of every outcome the surrogate covers.
    """
    prediction = surrogate.predict(parameterizations)
    return [
        RankedPoint(
            parameters=parameters,
            values={name: prediction.mean[name][index] for name in prediction.outcomes},
            std={name: prediction.std[name][index] for name in prediction.outcomes},
            trial_ids=trial_ids[index] if index < len(trial_ids) else (),
        )
        for index, parameters in enumerate(parameterizations)
    ]
