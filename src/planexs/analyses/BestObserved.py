"""The `best_observed_v1` analysis: the best completed trial by observed value."""

from __future__ import annotations

from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.BestObservedConfig import BestObservedConfig
from planexs.analyses.BestPointResult import BestPointResult
from planexs.analyses.RankedPoint import RankedPoint
from planexs.analyses.registerAnalysis import registerAnalysis
from planexs.analyses.ScalarObjective import ScalarObjective
from planexs.analyses.selectBestPoint import selectBestPoint
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.domain.TrialState import TrialState


@registerAnalysis(
    "best_observed_v1",
    config=BestObservedConfig,
    description="The best completed trial by observed value, for a one-objective goal.",
    needs=frozenset({"goal:optimize", "objectives:single"}),
)
class BestObserved(AbstractAnalysis[BestObservedConfig, BestPointResult]):
    """The completed trial that measured the best value for an optimize goal (specification
    5.10; FR2, FR15).

    It answers the goal from what was measured and from nothing else: it reads the completed
    trials, ranks them by the scalar objective of the goal and returns the best one, so it
    never asks for a surrogate and costs nothing to run. The objective is the one the search
    optimized: one outcome in its direction, or several outcomes that the goal's weights
    combine into one preference (`ScalarObjective`). A goal that optimizes several outcomes
    with no weights is a Pareto problem, which has no single best trial, and is refused.

    **Direction.** A minimized outcome is ranked the other way round, so the answer is the
    trial with the lowest value for it, and a maximized one the highest.

    **Failed, abandoned and pending trials** have no observation and are ignored, as the
    surrogate ignores them. **Replicates** of one parameterization are separate trials with
    their own measurements, and each is ranked on its own.

    **Constraints.** By default only the trials that meet every outcome constraint of the goal
    can be the answer (`respect_outcome_constraints`), so the answer for a goal that limits a
    throughput is the best feasible trial, and it is empty if none is feasible.

    **Ties.** If several trials measured exactly the best score, the earliest is the answer
    and every one of them is listed in `tied_trial_ids`.

    **A limit.** A measurement of a noisy outcome is biased in favour of the trial that was
    lucky, so the best observed value tends to overstate the best configuration. The
    surrogate's belief is the remedy: see `best_posterior_mean_v1`.

    The analysis is a function of the state it is given, which it never changes
    (specification 5.10): the same history gives the same result.

    Needs `goal:optimize` and `objectives:single`: the compatibility check refuses it for a
    goal of another type and for a Pareto goal, before it runs. It needs no surrogate, so no
    tag about the posterior.
    """

    def compute(self, state: AnalysisState, provider: SurrogateProvider) -> BestPointResult:
        """The best completed trial of the state by observed value.

        Args:
            state: The read-only state of the study.
            provider: Not used: the analysis never asks for a surrogate.

        Returns:
            The result, with `source` `"observed"`. It is empty if there is no completed trial
            or none meets the outcome constraints.

        Raises:
            ConfigError: if the goal is not an optimize goal, it optimizes several outcomes
                with no weights, or it names an outcome that the problem does not have. The
                message names the analysis.
        """
        del provider  # the analysis reads only the history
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
        points = []
        for trial in state.trialsIn(TrialState.completed):
            observation = trial.observation
            assert observation is not None  # a completed trial always holds its observation
            points.append(
                RankedPoint(
                    parameters=trial.parameters,
                    values=observation.values,
                    trial_ids=(trial.id,),
                )
            )
        return selectBestPoint(
            points,
            objective,
            analysis=self.config.type,
            source="observed",
            history_version=state.history_version,
        )
