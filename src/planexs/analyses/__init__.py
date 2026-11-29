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
"""

from planexs.analyses import BestObserved, BestPosteriorMean, analysisRegistry

__all__ = ["BestObserved", "BestPosteriorMean", "analysisRegistry"]
