"""The `lab_fit_report_v1` analysis, defined outside planexs."""

from __future__ import annotations

from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.registerAnalysis import registerAnalysis
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.core.ConfigError import ConfigError
from planexs.domain.TrialState import TrialState
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from uc11_lab_plugin.FitReportConfig import FitReportConfig
from uc11_lab_plugin.FitReportResult import FitReportResult

#: Who the errors of this module are about.
_COMPONENT = "analysis 'lab_fit_report_v1'"


@registerAnalysis(
    "lab_fit_report_v1",
    config=FitReportConfig,
    description=(
        "The best value so far after each completed trial, and the kernel and lengthscales "
        "of the fitted model."
    ),
    needs=frozenset({"goal:optimize", "objectives:single"}),
)
class FitReport(AbstractAnalysis[FitReportConfig, FitReportResult]):
    """Reads the history for the running best, and the model for what it was fitted with.

    It changes nothing in the study. The model is asked of the provider, so it is the one that
    the policy uses, and it is a fit of the history of the state.
    """

    def compute(self, state: AnalysisState, provider: SurrogateProvider) -> FitReportResult:
        """Computes the report.

        Args:
            state: The read-only state of the study.
            provider: Gives the fitted surrogate.

        Returns:
            The running best, and the kernels of the model with their lengthscales.

        Raises:
            ConfigError: if the goal is not an optimize goal with one outcome.
        """
        goal = state.goal.config
        if not isinstance(goal, OptimizeGoalConfig) or len(goal.outcomes) != 1:
            raise ConfigError(
                f"The {_COMPONENT} reports the one outcome that an optimize goal optimizes.",
                component=_COMPONENT,
                field_path="goal",
                suggestion="use an optimize goal with one outcome",
            )
        ((outcome, direction),) = goal.outcomes.items()
        running: list[float] = []
        for trial in state.trialsIn(TrialState.completed):
            assert trial.observation is not None  # a completed trial holds its observation
            value = trial.observation.values[outcome]
            if running:
                best = running[-1]
                better = value < best if direction == "minimize" else value > best
                value = value if better else best
            running.append(value)

        model = provider.surrogate().model
        # A model of several outcomes holds one model for each; one outcome is one model.
        parts = list(getattr(model, "models", [model]))
        if any(not hasattr(part, "covar_module") for part in parts):
            raise ConfigError(
                f"The {_COMPONENT} reads the kernel of the fitted model, and the model of "
                "this study has none: the vocabulary of capability tags has no tag to ask for "
                "one.",
                component=_COMPONENT,
                field_path="surrogate",
                suggestion="use it with a Gaussian-process surrogate",
            )
        kernels = [part.covar_module for part in parts]
        return FitReportResult(
            analysis=self.config.type,
            history_version=state.history_version,
            best_so_far=tuple(running),
            kernels=tuple(type(kernel).__name__ for kernel in kernels),
            lengthscales=(
                tuple(
                    tuple(float(value) for value in kernel.lengthscale.detach().flatten())
                    for kernel in kernels
                )
                if self.config.lengthscales
                else ()
            ),
        )
