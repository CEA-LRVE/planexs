"""Stopping criteria: what says that a study can stop (specification 5.10, 6; FR28).

A stopping criterion is a registered evaluation of the read-only state of a study that answers
continue or stop, with a reason: a trial budget, no recent improvement, a resolved level set.
The study reports the answer and never stops the caller's loop by itself. This layer is
organized around the `stopping` kind of components: the contract that every criterion honours
(`AbstractStoppingCriterion`), what it answers (`StopDecision`), the registry
(`stoppingRegistry`) and the registration decorator (`registerStopping`). The criteria
themselves arrive one task at a time in roadmap Phase 7. The first is `max_trials_v1`
(`MaxTrials`, with its settings in `MaxTrialsConfig`): stop when the completed trials reach a
configured count. The second is `no_improvement_v1` (`NoImprovement`, with its settings in
`NoImprovementConfig`): stop when the best observed value, in the direction of the goal, has
not improved by more than a configured relative amount over a configured number of completed
trials. The third is `level_set_resolved_v1` (`LevelSetResolved`, with its settings in
`LevelSetResolvedConfig`): stop when the share of candidates that the level-set estimate
cannot place on one side of the level falls below a configured threshold. It is the one
criterion that reads the model, through the `SurrogateProvider` that `evaluate` may be given.

The rule of this layer: it may import `core`, `domain`, `surrogates`, `goals` and `analyses`
(specification 5.1). A criterion is given the read-only state that an analysis is given
(`AnalysisState`), and it does not import the study that evaluates it.

Importing the package defines the `stopping` kind: that is what `stoppingRegistry` is imported
for below. A module that registers a criterion must be imported here, one line per module, or
the criterion is silently unregistered (specification 5.12, 10.6).
"""

from planexs.stopping import LevelSetResolved, MaxTrials, NoImprovement, stoppingRegistry

__all__ = ["LevelSetResolved", "MaxTrials", "NoImprovement", "stoppingRegistry"]
