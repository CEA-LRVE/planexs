"""The `pareto_front_v1` analysis (roadmap task P7-03, specification 5.10, FR2, FR15).

Every front below is worked out by hand from the numbers in the test. The observed mode reads
the history alone, so it is tested on histories; the posterior-mean mode is tested through a
real `Surrogate` over a fake native model whose mean is a known function of the point.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from analysis_fakes import CountingProvider
from best_point_fakes import (
    FunctionModel,
    buildAnalysis,
    completedTrial,
    makeGoal,
    makeProblem,
    makeState,
    makeSurrogate,
    plane,
    point,
    providerOf,
)
from pareto_fakes import NAME, frontGoal, frontProblem, history, runFront, trialOf

from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.ParetoFront import ParetoFront
from planexs.analyses.ParetoFrontResult import ParetoFrontResult
from planexs.core.ConfigError import ConfigError
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.domain.Observation import Observation
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.surrogates.Surrogate import Surrogate

#: `(yield, cost)` of five trials. With the yield maximized and the cost minimized, trial 0 is
#: the cheapest, trial 3 has the best yield and trial 2 sits between: those three are the
#: trade-off. Trial 1 (2, 3) is beaten by trial 2 (3, 2), and trial 4 (0.5, 4) by trial 0
#: (1, 1).
FIVE = ((1.0, 1.0), (2.0, 3.0), (3.0, 2.0), (5.0, 5.0), (0.5, 4.0))


def ids(result: ParetoFrontResult) -> tuple[int, ...]:
    """The trials on the front, in the order of the points."""
    return tuple(point_.trial_ids[0] for point_ in result.points)


class TestAKnownFront:
    """The first done-when box: a known non-dominated set."""

    def test_the_trade_off_trials_are_the_front(self) -> None:
        assert ids(runFront(history(*FIVE))) == (0, 2, 3)

    def test_the_beaten_trials_are_not(self) -> None:
        result = runFront(history(*FIVE))
        assert 1 not in result.trial_ids
        assert 4 not in result.trial_ids

    def test_the_points_hold_what_each_trial_measured(self) -> None:
        result = runFront(history(*FIVE))
        by_trial = {p.trial_ids[0]: p for p in result.points}
        assert dict(by_trial[2].values) == {"yield": 3.0, "cost": 2.0}
        assert dict(by_trial[2].parameters) == {"x0": pytest.approx(0.3), "x1": 0.5}
        assert by_trial[2].std is None

    def test_one_trial_that_beats_all_the_others_is_the_front(self) -> None:
        trials = history((1.0, 5.0), (9.0, 0.5), (3.0, 3.0))
        assert ids(runFront(trials)) == (1,)

    def test_a_single_completed_trial_is_its_own_front(self) -> None:
        assert ids(runFront(history((1.0, 1.0)))) == (0,)

    def test_the_order_is_the_order_the_trials_were_made(self) -> None:
        trials = history((5.0, 5.0), (3.0, 2.0), (1.0, 1.0))
        assert ids(runFront(trials)) == (0, 1, 2)

    def test_a_trade_off_of_many_points_on_a_curve_keeps_them_all(self) -> None:
        trials = history(*((float(k), float(k)) for k in range(8)))  # more yield costs more
        assert ids(runFront(trials)) == tuple(range(8))


class TestMixedDirections:
    """Each outcome is compared in the direction of the goal."""

    def test_minimize_the_yield_and_maximize_the_cost(self) -> None:
        goal = frontGoal({"yield": "minimize", "cost": "maximize"})
        # Trial 4 (0.5, 4) beats trials 0, 1 and 2 in both; trial 3 (5, 5) has the best cost.
        assert ids(runFront(history(*FIVE), goal=goal)) == (3, 4)

    def test_maximize_both(self) -> None:
        goal = frontGoal({"yield": "maximize", "cost": "maximize"})
        assert ids(runFront(history(*FIVE), goal=goal)) == (3,)

    def test_minimize_both(self) -> None:
        goal = frontGoal({"yield": "minimize", "cost": "minimize"})
        # Trial 0 (1, 1) is the cheapest and beats 1, 2, 3; trial 4 has the lowest yield.
        assert ids(runFront(history(*FIVE), goal=goal)) == (0, 4)

    def test_the_four_directions_give_four_different_fronts(self) -> None:
        fronts = set()
        for yield_dir in ("minimize", "maximize"):
            for cost_dir in ("minimize", "maximize"):
                goal = frontGoal({"yield": yield_dir, "cost": cost_dir})
                fronts.add(ids(runFront(history(*FIVE), goal=goal)))
        assert len(fronts) == 4

    def test_the_result_names_the_directions_of_the_goal(self) -> None:
        result = runFront(history(*FIVE))
        assert [(o.outcome, o.direction) for o in result.objectives] == [
            ("yield", "maximize"),
            ("cost", "minimize"),
        ]

    def test_the_order_the_goal_names_its_outcomes_does_not_change_the_front(self) -> None:
        goal = frontGoal({"cost": "minimize", "yield": "maximize"})
        assert ids(runFront(history(*FIVE), goal=goal)) == (0, 2, 3)

    def test_negative_values_are_compared_in_the_direction_of_the_goal(self) -> None:
        trials = history((-1.0, -1.0), (-3.0, -5.0), (-5.0, -9.0))
        # Trial 0 has the best yield and the highest cost, trial 2 the worst yield and the
        # lowest cost: all three trade off when the cost is minimized.
        assert ids(runFront(trials)) == (0, 1, 2)
        # With both maximized, trial 0 (-1, -1) is the highest in both and beats the others.
        both_up = frontGoal({"yield": "maximize", "cost": "maximize"})
        assert ids(runFront(trials, goal=both_up)) == (0,)

    def test_three_objectives(self) -> None:
        goal = makeGoal({"yield": "maximize", "cost": "minimize", "qps": "maximize"})
        problem = frontProblem(("yield", "cost", "qps"))
        trials = [
            trialOf(0, 1.0, 1.0, qps=1.0),  # beaten by trial 2: same cost, more of the others
            trialOf(1, 0.5, 0.5, qps=0.5),  # beaten by trial 3: same cost, more of the others
            trialOf(2, 3.0, 1.0, qps=3.0),  # the most yield and throughput, at a higher cost
            trialOf(3, 2.0, 0.5, qps=2.0),  # the lowest cost, with less yield and throughput
        ]
        assert ids(runFront(trials, goal=goal, problem=problem)) == (2, 3)


class TestTies:
    """Trials with exactly the same values are all on the front."""

    def test_two_trials_that_measured_the_same_are_both_kept(self) -> None:
        trials = history((2.0, 2.0), (2.0, 2.0), (1.0, 1.0), (4.0, 5.0))
        result = runFront(trials)
        # (1, 1) and (4, 5) trade off against (2, 2), which appears twice: nothing is merged.
        assert ids(result) == (0, 1, 2, 3)

    def test_three_identical_trials_are_all_kept(self) -> None:
        assert ids(runFront(history((1.0, 1.0), (1.0, 1.0), (1.0, 1.0)))) == (0, 1, 2)

    def test_identical_trials_that_are_beaten_are_all_dropped(self) -> None:
        trials = history((1.0, 2.0), (1.0, 2.0), (3.0, 1.0))
        assert ids(runFront(trials)) == (2,)

    def test_a_trial_that_is_better_by_a_hair_is_not_a_tie(self) -> None:
        trials = history((1.0, 1.0), (1.0000000000000002, 1.0))
        assert ids(runFront(trials)) == (1,)

    def test_replicates_at_one_parameterization_are_ranked_on_their_own(self) -> None:
        trials = [
            completedTrial(0, point(0.4, 0.4), **{"yield": 1.0, "cost": 1.0}),
            completedTrial(1, point(0.4, 0.4), **{"yield": 3.0, "cost": 2.0}),
            completedTrial(2, point(0.4, 0.4), **{"yield": 0.5, "cost": 4.0}),
        ]
        result = runFront(trials)
        assert ids(result) == (0, 1)
        assert [p.trial_ids for p in result.points] == [(0,), (1,)]


class TestOnlyCompletedTrialsCount:
    """Pending, failed and abandoned trials have no observation and are ignored."""

    def mixedHistory(self) -> list[Trial]:
        return [
            trialOf(0, 1.0, 1.0),
            Trial(id=1, parameters=point(0.2, 0.2), state=TrialState.pending),
            Trial(id=2, parameters=point(0.3, 0.3), state=TrialState.failed, reason="broke"),
            trialOf(3, 3.0, 2.0),
            Trial(id=4, parameters=point(0.5, 0.5), state=TrialState.abandoned),
        ]

    def test_only_the_completed_trials_are_compared(self) -> None:
        result = runFront(self.mixedHistory())
        assert result.trial_ids == (0, 3)
        assert result.n_completed == 2

    def test_the_front_is_the_same_without_them(self) -> None:
        with_others = runFront(self.mixedHistory())
        without = runFront([trialOf(0, 1.0, 1.0), trialOf(3, 3.0, 2.0)])
        assert with_others.points == without.points

    def test_a_history_of_failures_only_has_an_empty_front(self) -> None:
        trials = [
            Trial(id=0, parameters=point(0.1, 0.1), state=TrialState.failed, reason="x"),
            Trial(id=1, parameters=point(0.2, 0.2), state=TrialState.pending),
        ]
        result = runFront(trials)
        assert result.points == ()
        assert (result.n_completed, result.n_feasible) == (0, 0)


class TestAnEmptyHistory:
    """An empty history returns an empty result."""

    def test_no_trial_gives_an_empty_front_with_zero_counts(self) -> None:
        result = runFront([])
        assert result.points == ()
        assert (result.n_completed, result.n_feasible) == (0, 0)
        assert result.trial_ids == ()

    def test_the_empty_result_still_says_what_it_is_a_front_of(self) -> None:
        result = runFront([])
        assert [o.outcome for o in result.objectives] == ["yield", "cost"]
        assert result.source == "observed"

    def test_the_empty_result_is_serializable(self) -> None:
        result = runFront([])
        assert ParetoFrontResult.fromDict(json.loads(json.dumps(result.toDict()))) == result

    def test_the_posterior_mean_of_an_empty_history_is_empty_and_asks_for_no_model(
        self,
    ) -> None:
        provider = CountingProvider()
        result = runFront([], provider=provider, source="posterior_mean")
        assert result.points == ()
        assert result.source == "posterior_mean"
        assert provider.calls == 0


class TestOutcomeConstraints:
    """A point that breaks a limit of the goal is not an answer to the goal (FR15)."""

    PROBLEM = frontProblem(("yield", "cost", "qps"))

    def constrained(self) -> Any:
        return frontGoal(constraints=[("qps", ">=", 10.0)])

    def test_a_trial_that_breaks_the_limit_is_left_out(self) -> None:
        trials = [
            trialOf(0, 1.0, 1.0, qps=20.0),
            trialOf(1, 3.0, 2.0, qps=5.0),  # a trade-off point, but it breaks the limit
            trialOf(2, 5.0, 5.0, qps=11.0),
        ]
        result = runFront(trials, goal=self.constrained(), problem=self.PROBLEM)
        assert result.trial_ids == (0, 2)
        assert (result.n_completed, result.n_feasible) == (3, 2)

    def test_a_feasible_trial_that_only_an_infeasible_one_beats_stays_on_the_front(
        self,
    ) -> None:
        trials = [
            trialOf(0, 5.0, 1.0, qps=1.0),  # beats trial 1 in both, but breaks the limit
            trialOf(1, 3.0, 2.0, qps=20.0),
        ]
        result = runFront(trials, goal=self.constrained(), problem=self.PROBLEM)
        assert result.trial_ids == (1,)

    def test_the_constraint_is_a_choice_of_the_configuration(self) -> None:
        trials = [trialOf(0, 5.0, 1.0, qps=1.0), trialOf(1, 3.0, 2.0, qps=20.0)]
        result = runFront(
            trials,
            goal=self.constrained(),
            problem=self.PROBLEM,
            respect_outcome_constraints=False,
        )
        assert result.trial_ids == (0,)
        assert result.n_feasible == 2

    def test_the_bound_itself_is_feasible(self) -> None:
        result = runFront(
            [trialOf(0, 1.0, 1.0, qps=10.0)], goal=self.constrained(), problem=self.PROBLEM
        )
        assert result.trial_ids == (0,)

    def test_a_less_or_equal_constraint(self) -> None:
        goal = frontGoal(constraints=[("qps", "<=", 10.0)])
        trials = [trialOf(0, 1.0, 1.0, qps=30.0), trialOf(1, 2.0, 2.0, qps=10.0)]
        assert runFront(trials, goal=goal, problem=self.PROBLEM).trial_ids == (1,)

    def test_no_feasible_trial_is_an_empty_front_with_the_counts(self) -> None:
        trials = [trialOf(0, 1.0, 1.0, qps=1.0), trialOf(1, 2.0, 2.0, qps=2.0)]
        result = runFront(trials, goal=self.constrained(), problem=self.PROBLEM)
        assert result.points == ()
        assert (result.n_completed, result.n_feasible) == (2, 0)

    def test_a_goal_with_no_constraint_is_not_changed_by_the_setting(self) -> None:
        on = runFront(history(*FIVE), respect_outcome_constraints=True)
        off = runFront(history(*FIVE), respect_outcome_constraints=False)
        assert on.points == off.points


class TestWhatIsRefused:
    """A front is the answer to several outcomes and no preference between them."""

    def test_a_goal_with_one_outcome_is_refused(self) -> None:
        with pytest.raises(ConfigError) as caught:
            runFront(history(*FIVE), goal=makeGoal({"yield": "maximize"}))
        assert "pareto_front_v1" in str(caught.value)
        assert caught.value.field_path == "goal.outcomes"

    def test_a_weighted_goal_is_refused(self) -> None:
        goal = makeGoal(
            {"yield": "maximize", "cost": "minimize"}, weights={"yield": 1, "cost": 3}
        )
        with pytest.raises(ConfigError) as caught:
            runFront(history(*FIVE), goal=goal)
        assert caught.value.field_path == "goal.weights"

    def test_a_goal_that_is_not_an_optimize_goal_is_refused(self) -> None:
        goal = ExploreGoal.fromConfig(ExploreGoalConfig())
        with pytest.raises(ConfigError, match="not an optimize goal"):
            runFront(history(*FIVE), goal=goal)

    def test_the_refusal_comes_even_when_there_is_nothing_to_compare(self) -> None:
        with pytest.raises(ConfigError):
            runFront([], goal=makeGoal({"yield": "maximize"}))

    def test_an_outcome_that_the_problem_does_not_have_is_named(self) -> None:
        goal = makeGoal({"yield": "maximize", "gone": "minimize"})
        with pytest.raises(ConfigError, match=r"\['gone'\]") as caught:
            runFront(history(*FIVE), goal=goal)
        assert "the problem" in str(caught.value)

    def test_a_constrained_outcome_that_the_problem_does_not_have_is_named(self) -> None:
        goal = frontGoal(constraints=[("qps", ">=", 1.0)])
        with pytest.raises(ConfigError, match=r"\['qps'\]"):
            runFront(history(*FIVE), goal=goal)


class TestObservedValuesNeedNoModel:
    """The default front reads the history alone."""

    def test_the_provider_is_never_asked(self) -> None:
        provider = CountingProvider()
        runFront(history(*FIVE), provider=provider)
        assert provider.calls == 0

    def test_a_provider_that_would_fail_is_never_reached(self) -> None:
        class Failing:
            def surrogate(self) -> Surrogate:
                raise AssertionError("the observed front must not ask for a surrogate")

        runFront(history(*FIVE), provider=Failing())  # type: ignore[arg-type]


def modelOfCoordinates(extra: tuple[str, ...] = ()) -> tuple[FunctionModel, Surrogate]:
    """A surrogate that predicts `yield = x0` and `cost = x1` (and `qps = 10 * x0` if asked),
    each with a standard deviation of 0.25, 0.5 and 1.
    """
    means = [plane(1.0, 0.0), plane(0.0, 1.0)]
    stds = [0.25, 0.5]
    if "qps" in extra:
        means.append(plane(10.0, 0.0))
        stds.append(1.0)
    names = ("yield", "cost", *extra)
    model = FunctionModel(means, stds=stds)
    return model, makeSurrogate(model, problem=makeProblem(names), outcome_names=names)


def predictedHistory() -> list[Trial]:
    """Four trials whose observed values disagree with the model's belief.

    The model says `(yield, cost)` is `(x0, x1)`: `(0.2, 0.1)`, `(0.5, 0.4)`, `(0.9, 0.3)`,
    `(0.3, 0.8)`. Trial 1 happened to measure a lucky `(10, 0)`, which beats every other
    measurement.
    """
    return [
        completedTrial(0, point(0.2, 0.1), **{"yield": 1.0, "cost": 1.0}),
        completedTrial(1, point(0.5, 0.4), **{"yield": 10.0, "cost": 0.0}),
        completedTrial(2, point(0.9, 0.3), **{"yield": 2.0, "cost": 2.0}),
        completedTrial(3, point(0.3, 0.8), **{"yield": 0.0, "cost": 5.0}),
    ]


class TestPosteriorMeans:
    """The front of what the surrogate predicts at the points of the trials."""

    def run(
        self, trials: list[Trial], surrogate: Surrogate, **fields: Any
    ) -> ParetoFrontResult:
        return runFront(
            trials, provider=providerOf(surrogate), source="posterior_mean", **fields
        )

    def test_the_front_is_of_the_predictions_and_not_of_the_measurements(self) -> None:
        _, surrogate = modelOfCoordinates()
        observed = runFront(predictedHistory())
        predicted = self.run(predictedHistory(), surrogate)
        # Measured, the lucky trial 1 beats everything. Predicted, trial 0 (0.2, 0.1) is the
        # cheapest and trial 2 (0.9, 0.3) has the best yield; trial 1 (0.5, 0.4) is beaten by
        # trial 2 and trial 3 (0.3, 0.8) by trial 1.
        assert observed.trial_ids == (1,)
        assert predicted.trial_ids == (0, 2)

    def test_the_points_hold_the_posterior_means_and_deviations(self) -> None:
        _, surrogate = modelOfCoordinates()
        result = self.run(predictedHistory(), surrogate)
        by_trial = {p.trial_ids[0]: p for p in result.points}
        assert dict(by_trial[0].values) == pytest.approx({"yield": 0.2, "cost": 0.1})
        assert dict(by_trial[2].values) == pytest.approx({"yield": 0.9, "cost": 0.3})
        assert dict(by_trial[2].std or {}) == pytest.approx({"yield": 0.25, "cost": 0.5})

    def test_the_result_says_the_values_are_posterior_means(self) -> None:
        _, surrogate = modelOfCoordinates()
        result = self.run(predictedHistory(), surrogate)
        assert result.source == "posterior_mean"
        assert result.analysis == NAME

    def test_every_direction_is_honoured(self) -> None:
        _, surrogate = modelOfCoordinates()
        goal = frontGoal({"yield": "minimize", "cost": "maximize"})
        # Minimize x0, maximize x1: trial 3 (0.3, 0.8) has the highest cost and trial 0
        # (0.2, 0.1) the lowest yield. Trial 1 (0.5, 0.4) is beaten by trial 3 in both, and
        # trial 2 (0.9, 0.3) too.
        assert self.run(predictedHistory(), surrogate, goal=goal).trial_ids == (0, 3)

    def test_the_surrogate_is_asked_once_for_all_the_points_in_one_batch(self) -> None:
        model, surrogate = modelOfCoordinates()
        provider = providerOf(surrogate)
        runFront(predictedHistory(), provider=provider, source="posterior_mean")
        assert provider.calls == 1
        assert len(model.calls) == 1
        assert model.calls[0][0] == 4

    def test_a_parameterization_evaluated_twice_is_one_point_listing_both_trials(self) -> None:
        _, surrogate = modelOfCoordinates()
        trials = [
            completedTrial(0, point(0.2, 0.1), **{"yield": 1.0, "cost": 1.0}),
            completedTrial(1, point(0.9, 0.3), **{"yield": 5.0, "cost": 0.0}),
            completedTrial(2, point(0.2, 0.1), **{"yield": 0.0, "cost": 9.0}),
        ]
        result = self.run(trials, surrogate)
        assert [p.trial_ids for p in result.points] == [(0, 2), (1,)]
        assert (result.n_completed, result.n_feasible) == (3, 3)

    def test_points_with_equal_predictions_are_all_on_the_front(self) -> None:
        model = FunctionModel(
            [lambda X: X[..., 0] * 0.0 + 1.0, lambda X: X[..., 0] * 0.0 + 2.0]
        )
        surrogate = makeSurrogate(
            model, problem=makeProblem(("yield", "cost")), outcome_names=("yield", "cost")
        )
        result = self.run(predictedHistory(), surrogate)
        assert result.trial_ids == (0, 1, 2, 3)

    def test_the_constraints_are_judged_by_the_posterior_mean(self) -> None:
        _, surrogate = modelOfCoordinates(("qps",))
        goal = frontGoal(constraints=[("qps", ">=", 4.0)])
        problem = frontProblem(("yield", "cost", "qps"))
        # Every trial measured a throughput of 100, so the measured values are all feasible.
        # The model predicts qps = 10 * x0: 2, 5, 9 and 3 for the four points, so only trials
        # 1 and 2 are expected to meet the limit, whatever the others measured.
        trials = [
            completedTrial(index, point(x0, x1), **{"yield": 1.0, "cost": 1.0, "qps": 100.0})
            for index, (x0, x1) in enumerate([(0.2, 0.1), (0.5, 0.4), (0.9, 0.3), (0.3, 0.8)])
        ]
        predicted = runFront(
            trials,
            goal=goal,
            problem=problem,
            provider=providerOf(surrogate),
            source="posterior_mean",
        )
        measured = runFront(trials, goal=goal, problem=problem)
        assert (measured.n_completed, measured.n_feasible) == (4, 4)
        assert (predicted.n_completed, predicted.n_feasible) == (4, 2)
        # Of the two that are expected to be feasible, trial 2 (0.9, 0.3) beats trial 1
        # (0.5, 0.4): a higher yield at a lower cost.
        assert predicted.trial_ids == (2,)

    def test_a_surrogate_that_misses_an_outcome_is_named(self) -> None:
        model = FunctionModel([plane(1.0, 0.0)])
        surrogate = makeSurrogate(model, outcome_names=("yield",))
        with pytest.raises(ConfigError, match=r"\['cost'\]") as caught:
            self.run(predictedHistory(), surrogate)
        assert "the surrogate" in str(caught.value)

    def test_a_surrogate_with_too_little_data_is_passed_on(self) -> None:
        class NotReady:
            def surrogate(self) -> Surrogate:
                raise ModelNotReadyError("two completed trials are needed")

        with pytest.raises(ModelNotReadyError):
            runFront(
                predictedHistory(),
                provider=NotReady(),  # type: ignore[arg-type]
                source="posterior_mean",
            )

    def test_a_goal_that_is_refused_is_refused_before_the_model_is_fitted(self) -> None:
        provider = CountingProvider()
        with pytest.raises(ConfigError):
            runFront(
                predictedHistory(),
                goal=makeGoal({"yield": "maximize"}),
                provider=provider,
                source="posterior_mean",
            )
        assert provider.calls == 0


class TestTheResult:
    """What the result says about itself."""

    def test_it_names_the_analysis_and_the_history_it_was_computed_on(self) -> None:
        result = runFront(history(*FIVE), history_version=12)
        assert (result.analysis, result.history_version) == ("pareto_front_v1", 12)

    def test_the_counts_are_the_completed_and_the_feasible_trials(self) -> None:
        result = runFront(history(*FIVE))
        assert (result.n_completed, result.n_feasible) == (5, 5)

    def test_the_result_is_json(self) -> None:
        result = runFront(history(*FIVE))
        assert ParetoFrontResult.fromDict(json.loads(json.dumps(result.toDict()))) == result

    def test_the_same_state_gives_the_same_result(self) -> None:
        assert runFront(history(*FIVE)) == runFront(history(*FIVE))

    def test_the_result_follows_the_history_version(self) -> None:
        assert runFront(history(*FIVE), history_version=1) != runFront(
            history(*FIVE), history_version=2
        )

    def test_the_state_is_unchanged(self) -> None:
        trials = history(*FIVE)
        state = makeState(trials, goal=frontGoal(), problem=frontProblem(), history_version=4)
        before = (state.trials, state.history_version, state.ask_index)
        buildAnalysis(NAME, goal=state.goal, problem=state.problem).compute(
            state, CountingProvider()
        )
        assert (state.trials, state.history_version, state.ask_index) == before

    def test_the_history_is_not_reordered_by_the_comparison(self) -> None:
        trials = history((5.0, 5.0), (3.0, 2.0), (1.0, 1.0), (2.0, 3.0))
        state = makeState(trials, goal=frontGoal(), problem=frontProblem())
        buildAnalysis(NAME, goal=state.goal, problem=state.problem).compute(
            state, CountingProvider()
        )
        assert [t.id for t in state.trials] == [0, 1, 2, 3]

    def test_noise_standard_deviation_does_not_change_the_front(self) -> None:
        noisy = [
            Trial(
                id=trial.id,
                parameters=trial.parameters,
                state=TrialState.completed,
                observation=Observation(
                    values=trial.observation.values,  # type: ignore[union-attr]
                    noise_std={"yield": 5.0, "cost": 5.0},
                ),
            )
            for trial in history(*FIVE)
        ]
        assert runFront(noisy).points == runFront(history(*FIVE)).points


class TestBuildingTheAnalysis:
    """The registry builds the analysis the way a study does."""

    def test_the_built_object_is_this_class_and_an_analysis(self) -> None:
        analysis = buildAnalysis(NAME, goal=frontGoal(), problem=frontProblem())
        assert isinstance(analysis, ParetoFront)
        assert isinstance(analysis, AbstractAnalysis)

    def test_it_is_labelled_by_its_registered_name(self) -> None:
        analysis = buildAnalysis(NAME, goal=frontGoal(), problem=frontProblem())
        assert analysis.label == "analysis 'pareto_front_v1'"

    def test_its_configuration_is_kept(self) -> None:
        analysis = buildAnalysis(
            NAME, goal=frontGoal(), problem=frontProblem(), source="posterior_mean"
        )
        assert analysis.config.source == "posterior_mean"
        assert analysis.config.respect_outcome_constraints is True

    def test_it_supports_nothing(self) -> None:
        assert buildAnalysis(NAME, goal=frontGoal(), problem=frontProblem()).supports == set()
