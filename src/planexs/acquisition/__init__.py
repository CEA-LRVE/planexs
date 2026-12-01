"""The `acquisition` layer: the scores that rank candidate points (specification 5.1, 5.8).

An acquisition is a score over candidate points, built from a surrogate, a goal and the pending
points: higher means more worth evaluating. Which one is used is a choice of configuration, so
this layer is organized around the `acquisition` kind of components: the contract that every
acquisition honours (`AbstractAcquisitionBuilder`), what it is given
(`AcquisitionBuildContext`) and the error for a context that does not fit
(`AcquisitionContextError`), the registry (`acquisitionRegistry`) and the registration
decorator (`registerAcquisition`). The registered acquisitions come with the tasks of roadmap
Phase 5: so far the Monte Carlo log noisy expected improvement, `qlog_nei_v1`
(`QLogNEIBuilder`, with its settings in `QLogNEIConfig`), which handles noisy data, pending
points, batches and the outcome constraints of the goal, the analytic log expected
improvement, `log_ei_v1` (`LogEIBuilder`, with its settings in `LogEIConfig`), which scores one
point at a time against an incumbent that a named rule chooses, the analytic upper confidence
bound, `ucb_v1` (`UCBBuilder`, with its settings in `UCBConfig`), which also scores one point
at a time, the multi-objective Monte Carlo log noisy expected hypervolume improvement,
`qlog_nehvi_v1` (`QLogNEHVIBuilder`, with its settings in `QLogNEHVIConfig`, whose reference
point of the hypervolume is either explicit, `ExplicitReferencePointConfig`, or read off the
data by a named rule, `InferredReferencePointConfig`), and the negative integrated posterior
variance, `neg_integrated_variance_v1` (`NegIntegratedVarianceBuilder`, with its settings in
`NegIntegratedVarianceConfig`), which has no direction and learns the outcomes of an explore
goal (`requireExploreGoal`, `exploreOutcomeWeights`), and the blend of exploitation and
exploration with a single weight, `exploration_exploitation_v1`
(`ExplorationExploitationBuilder`, with its settings in `ExplorationExploitationConfig`, which
builds the native `ExplorationExploitationFunction` over a reference set that the policy
draws) and its version for several objectives, `exploration_exploitation_multi_v1`
(`ExplorationExploitationMultiBuilder`, with its settings in
`ExplorationExploitationMultiConfig`, which builds `ExplorationExploitationMultiFunction` and
reads its reference point from the same two forms as `qlog_nehvi_v1`), and the straddle of the
level of a level-set goal, `straddle_v1` (`StraddleBuilder`, with its settings in
`StraddleConfig`, which builds the native `StraddleFunction`, an analytic function that scores
one point at a time; the goal is read by `requireLevelSetGoal`, and the surrogate converts the
level to its latent space), and the seven active-learning acquisitions of the engine, all of
them for an explore goal with a fully Bayesian model (`posterior:gaussian_mixture`) of a
single outcome and none of them with a direction: Bayesian active learning by disagreement,
`bald_v1` (`BaldBuilder`, with its settings in `BaldConfig`), the predictive variance
`bayesian_variance_reduction_v1` (`BayesianVarianceReductionBuilder`), the disagreement
between the means of the samples, `bayesian_query_by_committee_v1`
(`BayesianQueryByCommitteeBuilder`, one point at a time), the statistical distance variant,
`statistical_distance_active_learning_v1` (`StatisticalDistanceActiveLearningBuilder`, with its
metric in `StatisticalDistanceActiveLearningConfig`) and the three that measure over a test
set of the search space, `expected_predictive_information_gain_v1`
(`ExpectedPredictiveInformationGainBuilder`), `conditional_hyperparameter_information_gain_v1`
(`ConditionalHyperparameterInformationGainBuilder`) and
`hyperparameter_informed_predictive_exploration_v1`
(`HyperparameterInformedPredictiveExplorationBuilder`); they share `fullyBayesianExploreModel`
(the checks of the explore goal and of the model), `seededSampler` (a Monte Carlo sampler
seeded from the generator of the build) and `drawTestPoints` (the test set). The
acquisitions that score the value of one objective share
`requireOptimizeGoalConfig` (the optimize goal of a build context) and `objectiveWeights` (the
goal's scalar objective as a weight for each output of the model); the one for a Pareto problem
reads the objectives apart instead (`selectParetoObjectives`, `ParetoObjectives`) and resolves
the reference point (`resolveReferencePoint`, `predictedParetoFront`). The Monte Carlo ones
also share
`baselinePoints` (the observed points of a model), `outcomeConstraintCallables` (the goal's
constraints as BoTorch feasibility constraints), `outcomeSpreads` (the scale of each outcome)
and `drawSeed` (a seed for a sampler, drawn from the generator of the build).
The analytic expected improvement, which measures a candidate against the best value that was
observed, reads those values, in their own units, with `observedOutcomes`.

The rule of this layer: it may import `planexs.core`, `planexs.domain`, `planexs.encoding`,
`planexs.surrogates` and `planexs.goals`, and no higher layer. Like `encoding`, it may import
torch and BoTorch; only `adapters` may import Ax.

Importing the package defines the `acquisition` kind and registers the capability tags of the
layer (`acquisition:differentiable`, `pending:supported`): that is what `acquisitionRegistry`
is imported for below. The third tag of the layer, `outcome_constraints:supported`, is
registered with the goal tags, by `planexs.goals.goalRegistry`, which `acquisitionRegistry`
imports for that effect. A module that registers an acquisition must be imported here, one
line per module, or the acquisition is silently unregistered (specification 5.12, 10.6).

The modules of the legacy alpha layer that this package still holds (`AcquisitionStrategy`,
`AlphaAcquisitionStrategy`, `ExplorationExploitationAcquisition`,
`MultiObjectiveExplorationExploitationAcquisition` and `modelParetoFront`: the blend with its
single weight, FR5, and the optimization of it) are not imported here and are not registered.
The single-objective blend is ported as `exploration_exploitation_v1` (roadmap task P5-07) and
the multi-objective one as `exploration_exploitation_multi_v1` (P5-08), whose front is
`predictedParetoFront`, the port of `modelParetoFront`. The two legacy classes and
`modelParetoFront` stay only for the parity tests. The rest is deleted with the legacy layer
(P11-02).
"""

from planexs.acquisition import (
    BaldBuilder,
    BayesianQueryByCommitteeBuilder,
    BayesianVarianceReductionBuilder,
    ConditionalHyperparameterInformationGainBuilder,
    ExpectedPredictiveInformationGainBuilder,
    ExplorationExploitationBuilder,
    ExplorationExploitationMultiBuilder,
    HyperparameterInformedPredictiveExplorationBuilder,
    LogEIBuilder,
    NegIntegratedVarianceBuilder,
    QLogNEHVIBuilder,
    QLogNEIBuilder,
    StatisticalDistanceActiveLearningBuilder,
    StraddleBuilder,
    UCBBuilder,
    acquisitionRegistry,
)

__all__ = [
    "BaldBuilder",
    "BayesianQueryByCommitteeBuilder",
    "BayesianVarianceReductionBuilder",
    "ConditionalHyperparameterInformationGainBuilder",
    "ExpectedPredictiveInformationGainBuilder",
    "ExplorationExploitationBuilder",
    "ExplorationExploitationMultiBuilder",
    "HyperparameterInformedPredictiveExplorationBuilder",
    "LogEIBuilder",
    "NegIntegratedVarianceBuilder",
    "QLogNEHVIBuilder",
    "QLogNEIBuilder",
    "StatisticalDistanceActiveLearningBuilder",
    "StraddleBuilder",
    "UCBBuilder",
    "acquisitionRegistry",
]
