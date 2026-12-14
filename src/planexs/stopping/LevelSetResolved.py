"""The `level_set_resolved_v1` stopping criterion: the level set is resolved."""

from __future__ import annotations

from typing import Any, Self

from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.LevelSetEstimateResult import LevelSetEstimateResult
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.core.ConfigError import ConfigError
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Problem import Problem
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.stopping.AbstractStoppingCriterion import AbstractStoppingCriterion
from planexs.stopping.LevelSetResolvedConfig import LevelSetResolvedConfig
from planexs.stopping.registerStopping import registerStopping
from planexs.stopping.StopDecision import StopDecision
from planexs.stopping.stoppingRegistry import stoppingRegistry


@registerStopping(
    "level_set_resolved_v1",
    config=LevelSetResolvedConfig,
    description="Stop when the share of uncertain level-set candidates is below a threshold.",
    needs=frozenset({"goal:level_set", "posterior:marginal_normal"}),
)
class LevelSetResolved(AbstractStoppingCriterion[LevelSetResolvedConfig]):
    """Says to stop when the level set is resolved: the share of candidates that the model
    cannot place on one side of the level is below a threshold (specification 5.10, FR20,
    FR28).

    **What is read.** The criterion runs the level-set estimate of its `estimate` setting,
    which is by default `level_set_estimate_v1`, the analysis that the study reports the level
    set by. The estimate classifies a sample of the search space as above, below or uncertain
    with a posterior band, and the criterion reads the share of the candidates that are
    uncertain (`LevelSetEstimateResult.fraction_uncertain`). It says to stop when that share is
    strictly below `uncertain_fraction_threshold`; a share equal to the threshold continues.
    It does not change the rule: the labels, the band and the latent level (for a binary
    outcome, the link) are the estimate's, so the criterion stops on the level set that the
    study would report, in the same space. Because the estimate draws its sample from the
    study's seed by its own path, a criterion with the settings of an analysis reads exactly
    the sample that `Study.analyze` shows for the same state.

    **The model.** The estimate needs a fitted surrogate, which the criterion obtains from the
    provider that `Study.shouldStop` passes, so it reads the same model as the policy and
    the analyses (specification 5.13). A history that is too short for any model to be
    fitted is not a mistake: it raises `ModelNotReadyError`, which this criterion reads as
    "continue", with the reason, because a level set that cannot be estimated is not
    resolved. A model that the surrogate flags as fitted on too little data (`is_low_data`) is
    not trusted either: by default it never ends a study (`stop_on_low_data_fit`), because the
    uncertainty of a model fitted on a handful of points can be small for lack of evidence, and
    the criterion would then resolve the level set at once. The criterion says to continue and
    gives the fraction it saw, so the caller can see how far the study is.

    **Needs.** A level-set goal (`goal:level_set`) and a surrogate whose posterior has a
    normal marginal (`posterior:marginal_normal`), which are the needs of the default
    estimate: the compatibility check refuses the criterion, when the study is built, for a
    goal of another type and for a policy with no such surrogate (random search, for
    example), naming the components that would work. An `estimate` that needs more than that
    is refused when the criterion is built, because the check could not refuse it. It
    supports no tag.
    """

    def __init__(
        self, config: LevelSetResolvedConfig, estimate: AbstractAnalysis[Any, Any]
    ) -> None:
        """Keeps the configuration and the analysis that gives the estimate.

        Args:
            config: The validated configuration.
            estimate: The analysis built from `config.estimate`, for the problem and the goal
                of the study.
        """
        super().__init__(config)
        self._estimate = estimate

    @classmethod
    def fromConfig(
        cls,
        config: LevelSetResolvedConfig,
        *,
        problem: Problem,
        goal: AbstractGoal[Any],
        runtime: RuntimeConfig,
    ) -> Self:
        """Builds the criterion and the estimate analysis that it reads, for a problem and a
        goal (the builder of the registry entry, specification 5.12).

        Args:
            config: The validated configuration, whose `estimate` is already a configuration
                of a registered analysis.
            problem: What can be varied and what is measured.
            goal: What the study is for.
            runtime: The precision, the device and the determinism of the study.

        Returns:
            The criterion.

        Raises:
            ConfigError: if the estimate analysis needs a capability that this criterion does
                not declare as a need, so that the compatibility check could not refuse the
                study that lacks it. The message names the field and a way to fix it.
        """
        entry = analysisRegistry().lookup(config.estimate.type)
        estimate: AbstractAnalysis[Any, Any] = entry.builder(
            config.estimate, problem=problem, goal=goal, runtime=runtime
        )
        declared = stoppingRegistry().lookup(config.type).needs
        undeclared = estimate.needs - declared
        if undeclared:
            raise ConfigError(
                f"The estimate analysis {config.estimate.type!r} needs {sorted(undeclared)}, "
                f"which {config.type!r} does not declare as needs ({sorted(declared)}), so "
                "the compatibility check could not refuse a study that lacks them.",
                component=f"stopping {config.type!r}",
                field_path="estimate",
                suggestion=(
                    "choose an estimate analysis whose needs are within "
                    f"{sorted(declared)}, such as 'level_set_estimate_v1'"
                ),
            )
        return cls(config, estimate)

    def evaluate(
        self, state: AnalysisState, provider: SurrogateProvider | None = None
    ) -> StopDecision:
        """Reads the share of uncertain candidates of the level-set estimate and compares it
        with the threshold.

        Args:
            state: The read-only state of the study. Its goal must be a level-set goal.
            provider: How to ask the study for its fitted surrogate. It is asked by the
                estimate analysis, and once more for the fit status: the study keeps the fit,
                so the second request is not a second fit.

        Returns:
            The decision: `stop` is `True` if the surrogate could be fitted, its fit is not
            flagged low-data (unless `stop_on_low_data_fit`) and the share of uncertain
            candidates is strictly below the threshold. The reason says why either way, with
            the numbers; it says that the estimate cannot be made yet if the history is too
            short for a surrogate.

        Raises:
            ConfigError: if no `provider` is given, the goal is not a level-set goal, or the
                estimate analysis returns something that is not a level-set estimate. The
                message names the criterion.
        """
        if provider is None:
            raise ConfigError(
                f"The {self.label} reads the fitted surrogate, but no way to ask for one was "
                "given.",
                component=self.label,
                field_path="provider",
                suggestion="evaluate it with Study.shouldStop, or pass a SurrogateProvider",
            )
        try:
            result = self._estimate.compute(state, provider)
        except ModelNotReadyError as error:
            return self._decision(
                state,
                stop=False,
                reason=(
                    "The level-set estimate cannot be made yet, because no surrogate can be "
                    f"fitted to the history: {error.message}"
                ),
            )
        if not isinstance(result, LevelSetEstimateResult):
            raise ConfigError(
                f"The estimate analysis {self.config.estimate.type!r} of the {self.label} "
                f"returned a {type(result).__name__}, not a LevelSetEstimateResult, so the "
                "share of uncertain candidates cannot be read.",
                component=self.label,
                field_path="estimate",
                suggestion="choose an estimate analysis that returns a level-set estimate",
            )
        threshold = self.config.uncertain_fraction_threshold
        fraction = result.fraction_uncertain
        counted = (
            f"{result.n_uncertain} of the {result.n_candidates} candidates are uncertain "
            f"about the level {result.level} of {result.outcome!r}, "
            f"a fraction of {fraction:.4g}"
        )
        status = provider.surrogate().status
        if status.is_low_data and not self.config.stop_on_low_data_fit:
            return self._decision(
                state,
                stop=False,
                reason=(
                    f"The surrogate was fitted on {status.n_observations} observations, "
                    "which it flags as low-data, so its uncertainty is not trusted to end "
                    f"the study (stop_on_low_data_fit is False). {counted}, "
                    f"against the threshold of {threshold}."
                ),
            )
        resolved = fraction < threshold
        relation = "below" if resolved else "not below"
        conclusion = "resolved" if resolved else "not resolved yet"
        return self._decision(
            state,
            stop=resolved,
            reason=(
                f"{counted} that is {relation} the threshold of {threshold}, "
                f"so the level set is {conclusion}."
            ),
        )

    def _decision(self, state: AnalysisState, *, stop: bool, reason: str) -> StopDecision:
        """Makes the decision, naming this criterion and the version of the history it was made
        on.

        Args:
            state: The state that was evaluated.
            stop: Whether the criterion says to stop.
            reason: What the answer rests on.

        Returns:
            The decision.
        """
        return StopDecision(
            criterion=self.config.type,
            history_version=state.history_version,
            stop=stop,
            reason=reason,
        )
