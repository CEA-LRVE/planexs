"""The `pareto_front_v1` analysis: the non-dominated completed trials of a goal."""

from __future__ import annotations

from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.FrontObjectives import FrontObjectives
from planexs.analyses.groupTrialsByParameterization import groupTrialsByParameterization
from planexs.analyses.ParetoFrontConfig import ParetoFrontConfig
from planexs.analyses.ParetoFrontResult import ParetoFrontResult
from planexs.analyses.predictRankedPoints import predictRankedPoints
from planexs.analyses.RankedPoint import RankedPoint
from planexs.analyses.registerAnalysis import registerAnalysis
from planexs.analyses.selectParetoFront import selectParetoFront
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.domain.TrialState import TrialState

# The capability tags of this analysis. They are written once here, for the registry entry and
# for the narrowing of an instance below to agree; they are registered in the vocabulary by
# the goal and surrogate layers (specification 5.12).
_OPTIMIZE = "goal:optimize"
_MULTI = "objectives:multi"
_NORMAL = "posterior:marginal_normal"


@registerAnalysis(
    "pareto_front_v1",
    config=ParetoFrontConfig,
    description="The non-dominated completed trials of a multi-objective optimize goal.",
    needs=frozenset({_OPTIMIZE, _MULTI, _NORMAL}),
)
class ParetoFront(AbstractAnalysis[ParetoFrontConfig, ParetoFrontResult]):
    """The completed trials that no other trial beats in every objective at once, for an
    optimize goal with several outcomes and no preference between them (specification 5.10;
    FR2, FR15).

    A goal that names several outcomes without weights is a Pareto problem: it has no single
    best point, but a set of trade-offs. This analysis answers it. It compares the completed
    trials by the values of the goal's outcomes, each in its own direction, and returns the
    ones that are not dominated: a trial is dominated when another is at least as good in every
    objective and strictly better in one. A goal with one outcome, or with weights that turn
    its outcomes into one scalar preference, has a best point and not a front, and is refused.

    **What is compared** is the `source` setting. With `"observed"` it is what each trial
    measured: the front costs nothing to compute and never asks for a surrogate. With
    `"posterior_mean"` it is what the surrogate predicts at the point of each trial, for the
    latent function with no observation noise, which is a better estimate of what a
    configuration gives when the measurements are noisy: a measurement that came out well by
    luck makes a trial look dominant, and the model's belief, fitted to all the data, does
    not. A parameterization evaluated several times is one point then (a model predicts one
    value at a point), and every trial that evaluated it is listed. Each point of such a front
    carries the standard deviation of the prediction, so that a front that is far from certain
    shows it (specification 3.11).

    **Direction.** A minimized outcome is compared the other way round, so a lower value is
    better for it, and a maximized one a higher value.

    **Failed, abandoned and pending trials** have no observation and are ignored, as the
    surrogate ignores them. **Replicates** of one parameterization are separate trials with
    their own measurements for `"observed"`, and each is compared on its own.

    **Constraints.** By default only the trials that meet every outcome constraint of the
    goal can be on the front (`respect_outcome_constraints`), judged by the same values the
    front is made of. The constraints are applied before the comparison, so a feasible trial
    that only an infeasible one beats is on the front, and the front is empty if no trial is
    feasible.

    **Ties.** Trials with exactly the same values do not dominate each other, so each is on the
    front. Nothing is merged and nothing is hidden: the choice among equals is the reader's.

    **A surrogate on demand.** The model is fitted only for `"posterior_mean"`, and only if
    there is at least one completed trial. With none, the front is empty and the provider is
    not asked, so a study that has not started can be analysed. With too little data the
    provider raises, and the error is passed on. The model must cover every outcome the goal
    optimizes or constrains.

    The analysis draws no random number and is a function of the state it is given, which it
    never changes (specification 5.10): the same history gives the same result.

    **Capability tags.** The registry entry declares the union of what any configuration can
    need, `goal:optimize`, `objectives:multi` and `posterior:marginal_normal`, and an
    instance narrows it to its own configuration: a front of observed values does not need a
    model, so it does not need the posterior tag, and the compatibility check accepts it for a
    study whose surrogate has no normal marginal (specification 5.12). The compatibility check
    refuses it for a goal of another type and for a goal with one scalar objective, before it
    runs.
    """

    @property
    def needs(self) -> frozenset[str]:
        """The tags this analysis needs some participant to support, for its own configuration:
        `goal:optimize` and `objectives:multi` always, and `posterior:marginal_normal` only for
        a front of posterior means (a lookup and a comparison: cheap, snake_case).

        Returns:
            The tags. Only tags that the registry entry declares.
        """
        wanted = {_OPTIMIZE, _MULTI}
        if self.config.source == "posterior_mean":
            wanted.add(_NORMAL)
        return super().needs & frozenset(wanted)

    def compute(self, state: AnalysisState, provider: SurrogateProvider) -> ParetoFrontResult:
        """The Pareto front of the completed trials of the state.

        Args:
            state: The read-only state of the study.
            provider: Gives the surrogate fitted to the history. It is asked once, and only
                for `"posterior_mean"` when there is a completed trial.

        Returns:
            The result, with the `source` of the configuration. It is empty if there is no
            completed trial or none meets the outcome constraints.

        Raises:
            ConfigError: if the goal is not an optimize goal, it optimizes one outcome or
                combines its outcomes with weights, or it names an outcome that the problem
                (or, for `"posterior_mean"`, the surrogate) does not cover. The message names
                the analysis.
        """
        objectives = FrontObjectives.fromGoal(
            state.goal,
            component=self.label,
            use_outcome_constraints=self.config.respect_outcome_constraints,
        )
        completed = state.trialsIn(TrialState.completed)
        points: list[RankedPoint] = []
        if self.config.source == "observed":
            objectives.requireCovered(
                [outcome.name for outcome in state.problem.outcomes],
                component=self.label,
                covered_by="the problem",
            )
            for trial in completed:
                observation = trial.observation
                # A completed trial always holds its observation.
                assert observation is not None
                points.append(
                    RankedPoint(
                        parameters=trial.parameters,
                        values=observation.values,
                        trial_ids=(trial.id,),
                    )
                )
        elif completed:
            surrogate = provider.surrogate()
            objectives.requireCovered(
                surrogate.outcome_names, component=self.label, covered_by="the surrogate"
            )
            groups = groupTrialsByParameterization(completed)
            points = predictRankedPoints(
                surrogate,
                [parameters for parameters, _ in groups],
                [trial_ids for _, trial_ids in groups],
            )
        return selectParetoFront(
            points,
            objectives,
            analysis=self.config.type,
            source=self.config.source,
            history_version=state.history_version,
        )
