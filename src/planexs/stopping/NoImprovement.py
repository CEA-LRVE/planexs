"""The `no_improvement_v1` stopping criterion: the best observed value stopped improving."""

from __future__ import annotations

from collections.abc import Sequence

from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.ScalarObjective import ScalarObjective
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.domain.TrialState import TrialState
from planexs.stopping.AbstractStoppingCriterion import AbstractStoppingCriterion
from planexs.stopping.NoImprovementConfig import NoImprovementConfig
from planexs.stopping.registerStopping import registerStopping
from planexs.stopping.StopDecision import StopDecision


@registerStopping(
    "no_improvement_v1",
    config=NoImprovementConfig,
    description="Stop when the best observed value has not improved over a window of trials.",
    needs=frozenset({"goal:optimize", "objectives:single"}),
)
class NoImprovement(AbstractStoppingCriterion[NoImprovementConfig]):
    """Says to stop when the best observed value has not improved by more than a relative
    amount over the last `window` completed trials (specification 5.10, FR28).

    **What is compared.** The criterion takes the completed trials in the order of the history
    and compares the best value now with the best value before the last `window` of them. The
    best value is the best score of the goal (`ScalarObjective`, the objective that the search
    optimized and that `best_observed_v1` reports): one outcome in its direction, or several
    that the goal's weights combine into one preference, a minimized outcome counting the other
    way, so the direction always comes from the goal and never from this criterion. The study
    has improved when

        best now - best before > `min_relative_improvement` * abs(best before)

    in score terms, in which a higher score is better. A gain that is not strictly above the
    threshold is no improvement, so with the default amount of 0 a history whose best value has
    not moved at all stops after the window, and one that found any better value continues.
    The threshold is a product and not a quotient, so a best value of exactly 0 needs no rule
    of its own: the threshold is 0 and any better value counts.

    **The window.** Only completed trials count: a pending trial has no observation yet, and a
    failed or an abandoned one never had one, so none of them fills the window and none resets
    it. The trials are taken in the order of the history, which is the order they were made,
    because the state does not record when a trial completed. With asynchronous workers a trial
    can complete after trials that were made later; it then counts at its place in the history,
    and the decision is still a function of the state alone. The criterion needs more than
    `window` completed trials, because it compares with what was best before the window: with
    fewer it says to continue, and says why.

    **Constraints.** By default only the trials that meet every outcome constraint of the goal
    hold the best value (`respect_outcome_constraints`), as for the best-point analyses. While
    no completed trial meets them there is no best value to follow, and the criterion says to
    continue: it never ends a study on the evidence of nothing, as `max_trials_v1` never counts
    a failure. The first feasible trial inside the window is an improvement from nothing.

    **Needs.** It reads the trials and no model, so it needs no tag about the posterior. It
    ranks by one scalar objective, so it needs `goal:optimize` and `objectives:single`, as
    `best_observed_v1` does: the compatibility check refuses it for a goal of another type and
    for a Pareto goal, before it runs. It supports no tag.
    """

    def evaluate(
        self, state: AnalysisState, provider: SurrogateProvider | None = None
    ) -> StopDecision:
        """Compares the best value now with the best value before the last `window` completed
        trials.

        Args:
            state: The read-only state of the study.
            provider: Ignored: this criterion reads the trials and not the model.

        Returns:
            The decision: `stop` is `True` if there are more than `window` completed trials, a
            best value exists, and it has not improved over the window by more than the
            configured relative amount. The reason says why either way, with the numbers.

        Raises:
            ConfigError: if the goal is not an optimize goal, it optimizes several outcomes
                with no weights, or it names an outcome that the problem does not have. The
                message names the criterion.
        """
        objective = ScalarObjective.fromGoal(
            state.goal,
            component=self.label,
            use_outcome_constraints=self.config.respect_outcome_constraints,
        )
        objective.requireCovered(
            [outcome.name for outcome in state.problem.outcomes],
            component=self.label,
            covered_by="the problem",
        )
        scores = _scoresOfCompletedTrials(state, objective)
        window = self.config.window
        completed = len(scores)
        if completed <= window:
            return self._decision(
                state,
                stop=False,
                reason=(
                    f"The number of completed trials, {completed}, is not above the window of "
                    f"{window}, so there is no earlier best value to compare with."
                ),
            )
        best_now = _bestOf(scores)
        if best_now is None:
            return self._decision(
                state,
                stop=False,
                reason=(
                    f"None of the {completed} completed trials meets the outcome constraints "
                    "of the goal, so there is no best value to follow yet."
                ),
            )
        best_before = _bestOf(scores[:-window])
        if best_before is None:
            return self._decision(
                state,
                stop=False,
                reason=(
                    "The first completed trial that meets the outcome constraints of the "
                    f"goal is among the last {window} of {completed}, so the best value is "
                    f"new: it is {_inUnitsOf(objective, best_now)}."
                ),
            )
        improved = best_now - best_before > (
            self.config.min_relative_improvement * abs(best_before)
        )
        outcome = "improved" if improved else "did not improve"
        reason = (
            f"{_subject(objective)} {outcome} by more than the relative amount "
            f"{self.config.min_relative_improvement} over the last {window} completed trials: "
            f"it was {_inUnitsOf(objective, best_before)} before them and is "
            f"{_inUnitsOf(objective, best_now)} now."
        )
        return self._decision(state, stop=not improved, reason=reason)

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


def _scoresOfCompletedTrials(
    state: AnalysisState, objective: ScalarObjective
) -> list[float | None]:
    """The score of each completed trial, in the order of the history.

    Args:
        state: The read-only state of the study.
        objective: The scalar objective and the limits of the goal.

    Returns:
        One entry per completed trial: its score, a higher score being better, or `None` if the
        trial does not meet the outcome constraints that the objective holds.
    """
    scores: list[float | None] = []
    for trial in state.trialsIn(TrialState.completed):
        observation = trial.observation
        assert observation is not None  # a completed trial always holds its observation
        values = observation.values
        scores.append(objective.score(values) if objective.isFeasible(values) else None)
    return scores


def _bestOf(scores: Sequence[float | None]) -> float | None:
    """The best of some scores.

    Args:
        scores: Scores, a higher score being better, with `None` for a trial that is not
            admitted.

    Returns:
        The highest score, or `None` if there is none.
    """
    admitted = [score for score in scores if score is not None]
    return max(admitted) if admitted else None


def _subject(objective: ScalarObjective) -> str:
    """What the best value is, for the first words of a reason.

    Args:
        objective: The scalar objective and the limits of the goal.

    Returns:
        The best observed value of the outcome, for one outcome, or the best weighted score of
        the goal, for several. Said among the trials that meet the outcome constraints if the
        objective holds any.
    """
    if len(objective.coefficients) == 1:
        subject = f"The best observed value of {objective.coefficients[0][0]!r}"
    else:
        subject = "The best weighted score of the goal"
    if objective.constraints:
        subject += ", among the trials that meet the outcome constraints,"
    return subject


def _inUnitsOf(objective: ScalarObjective, score: float) -> float:
    """A best score in the units a reader knows, for a reason.

    One outcome is shown as it was measured: a score is the value times a signed weight, so the
    value is the score divided by it (for the weight 1 of the usual goal this is exact, and
    only a display, never used in a decision). Several outcomes have no unit of their own and
    are shown as the weighted score.

    Args:
        objective: The scalar objective of the goal.
        score: A score of that objective.

    Returns:
        The value of the outcome, or the score.
    """
    if len(objective.coefficients) == 1:
        return score / objective.coefficients[0][1]
    return score
