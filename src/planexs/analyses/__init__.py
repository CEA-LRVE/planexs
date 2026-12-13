"""Analyses: what is computed over the state of a study (specification 5.10, 6).

An analysis is a registered computation over a read-only state of the study that returns a
typed, serializable result: the answer to the goal (the best point, a Pareto front, a
level-set estimate), parameter importance, prediction grids and slices, and model diagnostics.
It may ask the study for a surrogate on demand, and it declares what it needs. The catalogue is
open. This layer is organized around the `analysis` kind of components: the contract that every
analysis honours (`AbstractAnalysis`), the read-only state that it receives (`AnalysisState`),
the way it obtains a surrogate (`SurrogateProvider`), what it returns (`AnalysisResult`), the
registry (`analysisRegistry`) and the registration decorator (`registerAnalysis`). The
analyses themselves arrive one task at a time in roadmap Phase 7. The best point of an optimize
goal is here, as `best_observed_v1` (`BestObserved`, with its settings in
`BestObservedConfig`: the best completed trial by observed value) and `best_posterior_mean_v1`
(`BestPosteriorMean`, with its settings in `BestPosteriorMeanConfig`: the point that the
surrogate believes is best, among the observed points or those and a sample of candidates).
They share the `BestPointResult` that they return, `ScalarObjective` (how the goal ranks
points and which it admits), `RankedPoint` and `selectBestPoint` (the choice of the best, with
ties and the empty answer).
The answer to a level-set goal is `level_set_estimate_v1` (`LevelSetEstimate`, with its
settings in `LevelSetEstimateConfig`): the candidate points of the search space classified as
above, below or uncertain by a posterior band, and the points nearest to the level. It returns
a `LevelSetEstimateResult` of `LevelSetPoint`s, whose labels follow one rule, `levelSetLabel`.
The analyses that evaluate the model on a sample share `sampleCandidateParameterizations`, and
those that group or compare parameterizations share `parameterizationKey`.
What the surrogate depends on is `parameter_importance_v1` (`ParameterImportance`, with its
settings in `ParameterImportanceConfig`): the first-order and total-order Sobol indices of each
searched parameter for each outcome, from the posterior mean, by Saltelli's scheme
(`saltelliMatrices`, `sobolIndices`). It returns a `ParameterImportanceResult` of
`OutcomeImportance` records.
Whether the surrogate can be trusted about what it has not seen is `loo_cross_validation_v1`
(`LooCrossValidation`, with its settings in `LooCrossValidationConfig`): for an exact GP, each
completed trial predicted from all the others, its standardized residual and the empirical
coverage at configured levels. It returns a `LooCrossValidationResult` of
`OutcomeCrossValidation` records, which hold `HeldOutPoint`s.
The answer to a goal with several outcomes and no preference between them is
`pareto_front_v1` (`ParetoFront`, with its settings in `ParetoFrontConfig`): the completed
trials that no other trial beats in every objective at once, compared by what they measured or
by the surrogate's posterior mean at their points, each objective in its own direction. It
returns a `ParetoFrontResult` of `FrontObjective`s and `ParetoPoint`s, and is built from
`FrontObjectives` (what a front is of, and which points it admits), `nonDominatedMask` (which
points nothing beats) and `selectParetoFront`. The outcome constraints of a goal are applied by
`meetsOutcomeConstraints`, and the outcomes an analysis reads are checked by
`requireOutcomesCovered`, which the best-point analyses share. The analyses that predict at the
points of the completed trials share `groupTrialsByParameterization` and `predictRankedPoints`.
What the surrogate predicts on a grid or a slice is `prediction_grid_v1` (`PredictionGrid`,
with its settings in `PredictionGridConfig` and `PredictionAxisConfig`): the chosen
parameters vary along the axes, the others are held at a configured value or their default,
and the mean and standard deviation of each outcome come back at every point, with the space
they describe. It returns a `PredictionGridResult` of `GridAxis`, `FixedParameter` and
`OutcomeGrid` records, and builds its points with `gridAxisLevels`, `resolveFixedParameters`
and `gridParameterizations`.
"""

from planexs.analyses import (
    BestObserved,
    BestPosteriorMean,
    LevelSetEstimate,
    LooCrossValidation,
    ParameterImportance,
    ParetoFront,
    PredictionGrid,
    analysisRegistry,
)

__all__ = [
    "BestObserved",
    "BestPosteriorMean",
    "LevelSetEstimate",
    "LooCrossValidation",
    "ParameterImportance",
    "ParetoFront",
    "PredictionGrid",
    "analysisRegistry",
]
