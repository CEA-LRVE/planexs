"""The `max_trials_v1` stopping criterion: a budget of completed trials."""

from __future__ import annotations

from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.domain.TrialState import TrialState
from planexs.stopping.AbstractStoppingCriterion import AbstractStoppingCriterion
from planexs.stopping.MaxTrialsConfig import MaxTrialsConfig
from planexs.stopping.registerStopping import registerStopping
from planexs.stopping.StopDecision import StopDecision


@registerStopping(
    "max_trials_v1",
    config=MaxTrialsConfig,
    description="Stop when the completed trials reach a configured count.",
)
class MaxTrials(AbstractStoppingCriterion[MaxTrialsConfig]):
    """Says to stop when the number of completed trials has reached `n_trials`
    (specification 5.10, FR28).

    It counts the trials in the state `completed`, and only those: a pending trial has no
    observation yet, and a failed or an abandoned one never had one, so none of them uses any
    of the budget. Data attached from outside (a warm start) counts as soon as it is
    completed. A study whose evaluations all fail therefore never reaches the budget: the
    caller's loop is the place to guard against that, because a criterion that counted
    failures would end a study on the evidence of nothing.

    The decision is `stop` when the count is `n_trials` or more (a study that was given more
    completed trials than the budget at the start, by attaching them, is over it), and it says
    the count and the limit whichever way it answers.

    It needs no tag and supports none: it reads only the trials and no model, and it applies
    to every goal.
    """

    def evaluate(
        self, state: AnalysisState, provider: SurrogateProvider | None = None
    ) -> StopDecision:
        """Counts the completed trials of the state against the budget.

        Args:
            state: The read-only state of the study.
            provider: Ignored: this criterion reads the trials and not the model.

        Returns:
            The decision: `stop` is `True` if the number of completed trials is at least
            `n_trials`, and the reason gives both numbers.
        """
        completed = len(state.trialsIn(TrialState.completed))
        limit = self.config.n_trials
        reached = completed >= limit
        relation = "has reached" if reached else "is below"
        reason = (
            f"The number of completed trials, {completed}, {relation} the limit of {limit}."
        )
        return StopDecision(
            criterion=self.config.type,
            history_version=state.history_version,
            stop=reached,
            reason=reason,
        )
