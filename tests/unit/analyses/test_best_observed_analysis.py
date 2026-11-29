"""The `best_observed_v1` analysis (roadmap task P7-02, specification 5.10, FR2, FR15)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from analysis_fakes import CountingProvider
from best_point_fakes import (
    buildAnalysis,
    completedTrial,
    makeGoal,
    makeProblem,
    makeState,
    point,
)

from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.BestObserved import BestObserved
from planexs.analyses.BestPointResult import BestPointResult
from planexs.core.ConfigError import ConfigError
from planexs.domain.Observation import Observation
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig

NAME = "best_observed_v1"


def run(
    trials: list[Trial],
    *,
    goal: Any = None,
    problem: Any = None,
    provider: CountingProvider | None = None,
    **fields: Any,
) -> BestPointResult:
    """Builds the analysis as a study does and runs it on a state made of `trials`."""
    state = makeState(trials, goal=goal, problem=problem, history_version=9)
    analysis = buildAnalysis(NAME, goal=goal, problem=problem, **fields)
    result = analysis.compute(state, CountingProvider() if provider is None else provider)
    assert isinstance(result, BestPointResult)
    return result


def historyOfYields(*yields: float) -> list[Trial]:
    """Completed trials 0, 1, ... that observed these yields, at distinct points, with a
    throughput of 100.
    """
    return [
        completedTrial(index, point(0.1 * (index + 1), 0.5), **{"yield": value, "qps": 100.0})
        for index, value in enumerate(yields)
    ]


class TestMaximizeAndMinimize:
    """The best trial is the one with the best value in the direction of the goal."""

    def test_the_highest_yield_wins_when_maximizing(self) -> None:
        result = run(historyOfYields(1.0, 5.0, 3.0), goal=makeGoal({"yield": "maximize"}))
        assert result.trial_id == 1
        assert result.parameters == point(0.2, 0.5)
        assert result.values == {"yield": 5.0, "qps": 100.0}

    def test_the_lowest_yield_wins_when_minimizing(self) -> None:
        result = run(historyOfYields(4.0, 2.0, 9.0), goal=makeGoal({"yield": "minimize"}))
        assert result.trial_id == 1
        assert result.values is not None
        assert result.values["yield"] == 2.0

    def test_the_same_history_gives_the_opposite_answer_in_the_other_direction(self) -> None:
        trials = historyOfYields(1.0, 5.0, 3.0)
        assert run(trials, goal=makeGoal({"yield": "maximize"})).trial_id == 1
        assert run(trials, goal=makeGoal({"yield": "minimize"})).trial_id == 0

    def test_negative_values_are_ranked_in_the_direction_of_the_goal(self) -> None:
        trials = historyOfYields(-5.0, -1.0, -3.0)
        assert run(trials, goal=makeGoal({"yield": "maximize"})).trial_id == 1
        assert run(trials, goal=makeGoal({"yield": "minimize"})).trial_id == 0

    def test_the_best_trial_may_be_the_first_or_the_last(self) -> None:
        assert run(historyOfYields(9.0, 1.0, 2.0)).trial_id == 0
        assert run(historyOfYields(1.0, 2.0, 9.0)).trial_id == 2

    def test_the_result_is_an_observed_answer_for_this_analysis_and_version(self) -> None:
        result = run(historyOfYields(1.0, 5.0))
        assert result.analysis == NAME
        assert result.source == "observed"
        assert result.history_version == 9
        assert result.std is None

    def test_the_result_counts_the_completed_trials(self) -> None:
        result = run(historyOfYields(1.0, 5.0, 3.0))
        assert (result.n_completed, result.n_feasible) == (3, 3)

    def test_the_outcome_that_is_not_optimized_is_ignored(self) -> None:
        trials = [
            completedTrial(0, point(0.1, 0.1), **{"yield": 5.0, "qps": 1.0}),
            completedTrial(1, point(0.2, 0.2), **{"yield": 4.0, "qps": 999.0}),
        ]
        assert run(trials).trial_id == 0

    def test_a_single_trial_is_the_best(self) -> None:
        result = run(historyOfYields(3.0))
        assert (result.trial_id, result.tied_trial_ids) == (0, (0,))


class TestTheOtherStatesAreIgnored:
    """Only completed trials have an observation to rank."""

    def history(self) -> list[Trial]:
        trials = historyOfYields(1.0, 5.0)
        trials.append(Trial(id=2, parameters=point(0.7, 0.7)))
        trials.append(Trial(id=3, parameters=point(0.8, 0.8)).fail("it broke"))
        trials.append(Trial(id=4, parameters=point(0.9, 0.9)).abandon())
        return trials

    def test_pending_failed_and_abandoned_trials_are_ignored(self) -> None:
        result = run(self.history())
        assert result.trial_id == 1
        assert result.n_completed == 2

    def test_the_answer_is_the_same_without_them(self) -> None:
        assert run(self.history()) == run(historyOfYields(1.0, 5.0))

    def test_a_history_of_failures_only_has_no_best_point(self) -> None:
        trials = [Trial(id=0, parameters=point(0.1, 0.1)).fail("it broke")]
        result = run(trials)
        assert result.parameters is None
        assert result.n_completed == 0

    def test_a_failed_trial_that_comes_first_does_not_hide_the_completed_ones(self) -> None:
        trials = [
            Trial(id=0, parameters=point(0.5, 0.5)).fail("it broke"),
            completedTrial(1, point(0.1, 0.1), **{"yield": 7.0, "qps": 1.0}),
        ]
        assert run(trials).trial_id == 1


class TestTies:
    """The earliest of the trials that reached the best value is the answer."""

    def test_the_first_tied_trial_wins_and_all_are_listed(self) -> None:
        result = run(historyOfYields(1.0, 5.0, 5.0, 2.0, 5.0))
        assert result.trial_id == 1
        assert result.tied_trial_ids == (1, 2, 4)

    def test_the_tie_is_resolved_the_same_way_when_minimizing(self) -> None:
        result = run(historyOfYields(3.0, 1.0, 1.0), goal=makeGoal({"yield": "minimize"}))
        assert (result.trial_id, result.tied_trial_ids) == (1, (1, 2))

    def test_replicates_at_one_parameterization_are_ranked_on_their_own(self) -> None:
        trials = [
            completedTrial(0, point(0.3, 0.3), **{"yield": 1.0, "qps": 1.0}),
            completedTrial(1, point(0.3, 0.3), **{"yield": 4.0, "qps": 1.0}),
            completedTrial(2, point(0.3, 0.3), **{"yield": 2.0, "qps": 1.0}),
        ]
        result = run(trials)
        assert result.trial_id == 1
        assert result.tied_trial_ids == (1,)

    def test_a_tie_that_is_broken_by_a_hair_is_not_a_tie(self) -> None:
        result = run(historyOfYields(5.0, 5.0 + 1e-9))
        assert (result.trial_id, result.tied_trial_ids) == (1, (1,))


class TestScalarizedGoals:
    """Several outcomes with weights are ranked as one preference."""

    def test_the_weighted_sum_decides(self) -> None:
        goal = makeGoal(
            {"yield": "maximize", "qps": "maximize"}, weights={"yield": 1.0, "qps": 0.1}
        )
        trials = [
            completedTrial(0, point(0.1, 0.1), **{"yield": 5.0, "qps": 0.0}),
            completedTrial(1, point(0.2, 0.2), **{"yield": 1.0, "qps": 100.0}),
        ]
        assert run(trials, goal=goal).trial_id == 1
        heavier = makeGoal(
            {"yield": "maximize", "qps": "maximize"}, weights={"yield": 1.0, "qps": 0.01}
        )
        assert run(trials, goal=heavier).trial_id == 0

    def test_each_outcome_is_taken_in_its_own_direction(self) -> None:
        goal = makeGoal(
            {"yield": "maximize", "qps": "minimize"}, weights={"yield": 1.0, "qps": 1.0}
        )
        trials = [
            completedTrial(0, point(0.1, 0.1), **{"yield": 5.0, "qps": 4.0}),
            completedTrial(1, point(0.2, 0.2), **{"yield": 5.0, "qps": 1.0}),
        ]
        assert run(trials, goal=goal).trial_id == 1

    def test_the_result_holds_the_values_of_every_outcome(self) -> None:
        goal = makeGoal(
            {"yield": "maximize", "qps": "maximize"}, weights={"yield": 1.0, "qps": 1.0}
        )
        result = run(historyOfYields(1.0, 5.0), goal=goal)
        assert result.values == {"yield": 5.0, "qps": 100.0}


class TestOutcomeConstraints:
    """By default the best point is the best feasible one (FR15, UC-3)."""

    def constrained(self) -> Any:
        return makeGoal(constraints=[("qps", ">=", 50.0)])

    def trials(self) -> list[Trial]:
        return [
            completedTrial(0, point(0.1, 0.1), **{"yield": 3.0, "qps": 80.0}),
            completedTrial(1, point(0.2, 0.2), **{"yield": 9.0, "qps": 10.0}),
            completedTrial(2, point(0.3, 0.3), **{"yield": 6.0, "qps": 60.0}),
        ]

    def test_the_best_feasible_trial_is_the_answer(self) -> None:
        result = run(self.trials(), goal=self.constrained())
        assert result.trial_id == 2
        assert (result.n_completed, result.n_feasible) == (3, 2)

    def test_the_constraint_is_a_choice_of_the_configuration(self) -> None:
        result = run(self.trials(), goal=self.constrained(), respect_outcome_constraints=False)
        assert result.trial_id == 1
        assert (result.n_completed, result.n_feasible) == (3, 3)

    def test_the_bound_itself_is_feasible(self) -> None:
        trials = [completedTrial(0, point(0.1, 0.1), **{"yield": 3.0, "qps": 50.0})]
        assert run(trials, goal=self.constrained()).trial_id == 0

    def test_no_feasible_trial_is_an_empty_answer_with_the_counts(self) -> None:
        trials = [completedTrial(0, point(0.1, 0.1), **{"yield": 3.0, "qps": 1.0})]
        result = run(trials, goal=self.constrained())
        assert result.parameters is None
        assert (result.n_completed, result.n_feasible) == (1, 0)

    def test_a_less_or_equal_constraint(self) -> None:
        # qps <= 70 excludes trial 0 (80); of trials 1 (yield 9) and 2 (yield 6), the first
        # wins. Read as ">= 70" the constraint would leave only trial 0.
        goal = makeGoal(constraints=[("qps", "<=", 70.0)])
        result = run(self.trials(), goal=goal)
        assert result.trial_id == 1
        assert (result.n_completed, result.n_feasible) == (3, 2)

    def test_a_goal_with_no_constraint_is_not_changed_by_the_setting(self) -> None:
        trials = historyOfYields(1.0, 5.0)
        assert run(trials, respect_outcome_constraints=False) == run(trials)

    def test_a_constraint_on_the_optimized_outcome_itself(self) -> None:
        goal = makeGoal(constraints=[("yield", "<=", 5.0)])
        assert run(historyOfYields(1.0, 5.0, 8.0), goal=goal).trial_id == 1


class TestNothingToAnalyse:
    """A study that has not started has no best point, and that is not an error."""

    def test_an_empty_history_has_no_best_point(self) -> None:
        result = run([])
        assert result.parameters is None
        assert result.values is None
        assert result.trial_id is None
        assert (result.n_completed, result.n_feasible) == (0, 0)
        assert result.history_version == 9

    def test_pending_trials_alone_have_no_best_point(self) -> None:
        result = run([Trial(id=0, parameters=point(0.1, 0.1))])
        assert result.parameters is None


class TestWhatIsRefused:
    """An analysis that cannot answer the goal says so, naming itself."""

    def test_a_pareto_goal_is_refused(self) -> None:
        goal = makeGoal({"yield": "maximize", "qps": "maximize"})
        with pytest.raises(ConfigError, match=r"Pareto problem.*analysis 'best_observed_v1'"):
            run(historyOfYields(1.0), goal=goal)

    def test_a_goal_that_is_not_an_optimize_goal_is_refused(self) -> None:
        goal = ExploreGoal.fromConfig(ExploreGoalConfig())
        with pytest.raises(ConfigError, match="is not an optimize goal"):
            run(historyOfYields(1.0), goal=goal)

    def test_the_refusal_comes_even_when_there_is_nothing_to_rank(self) -> None:
        goal = makeGoal({"yield": "maximize", "qps": "maximize"})
        with pytest.raises(ConfigError, match="Pareto problem"):
            run([], goal=goal)

    def test_an_outcome_that_the_problem_does_not_have_is_named(self) -> None:
        problem = makeProblem(("yield",))
        goal = makeGoal(constraints=[("qps", ">=", 1.0)])
        with pytest.raises(ConfigError, match=r"\['qps'\].*the problem does not cover"):
            run([], goal=goal, problem=problem)


class TestNoSurrogate:
    """The analysis reads the history and never fits a model."""

    def test_the_provider_is_never_asked(self) -> None:
        provider = CountingProvider()
        run(historyOfYields(1.0, 5.0, 3.0), provider=provider)
        run([], provider=provider)
        assert provider.calls == 0

    def test_a_provider_that_would_fail_is_never_reached(self) -> None:
        class Failing:
            def surrogate(self) -> Any:
                raise AssertionError("the analysis must not ask for a surrogate")

        state = makeState(historyOfYields(1.0, 5.0))
        result = buildAnalysis(NAME).compute(state, Failing())
        assert result.trial_id == 1


class TestAnAnalysisNeverChangesTheStudy:
    """The result is a function of the state, which is left as it was."""

    def test_the_same_state_gives_the_same_result(self) -> None:
        state = makeState(historyOfYields(1.0, 5.0, 3.0), history_version=2)
        analysis = buildAnalysis(NAME)
        assert analysis.compute(state, CountingProvider()) == analysis.compute(
            state, CountingProvider()
        )

    def test_the_state_is_unchanged(self) -> None:
        trials = historyOfYields(1.0, 5.0, 3.0)
        state = makeState(trials, history_version=2, ask_index=3)
        buildAnalysis(NAME).compute(state, CountingProvider())
        assert list(state.trials) == trials
        assert (state.history_version, state.ask_index) == (2, 3)

    def test_the_trials_are_not_reordered_by_the_ranking(self) -> None:
        state = makeState(historyOfYields(1.0, 5.0, 3.0))
        buildAnalysis(NAME).compute(state, CountingProvider())
        assert [trial.id for trial in state.trials] == [0, 1, 2]

    def test_the_result_follows_the_history_version(self) -> None:
        trials = historyOfYields(1.0, 5.0)
        analysis = buildAnalysis(NAME)
        first = analysis.compute(makeState(trials, history_version=1), CountingProvider())
        second = analysis.compute(makeState(trials, history_version=2), CountingProvider())
        assert (first.history_version, second.history_version) == (1, 2)
        assert first.trial_id == second.trial_id


class TestAsARegisteredAnalysis:
    """What a study sees of the analysis."""

    def test_the_built_object_is_this_class_and_an_analysis(self) -> None:
        analysis = buildAnalysis(NAME)
        assert isinstance(analysis, BestObserved)
        assert isinstance(analysis, AbstractAnalysis)

    def test_it_is_labelled_by_its_registered_name(self) -> None:
        assert buildAnalysis(NAME).label == "analysis 'best_observed_v1'"

    def test_it_needs_an_optimize_goal_with_a_single_objective_and_supports_nothing(
        self,
    ) -> None:
        analysis = buildAnalysis(NAME)
        assert analysis.needs == {"goal:optimize", "objectives:single"}
        assert analysis.supports == frozenset()

    def test_its_configuration_is_kept(self) -> None:
        analysis = buildAnalysis(NAME, respect_outcome_constraints=False)
        assert analysis.config.respect_outcome_constraints is False

    def test_its_result_is_json(self) -> None:
        result = run(historyOfYields(1.0, 5.0))
        assert BestPointResult.fromDict(json.loads(json.dumps(result.toDict()))) == result


class TestTheObservedValueIsTheMeasuredOne:
    """A replicate with noise information is ranked by its value, not by its noise."""

    def test_noise_standard_deviation_does_not_change_the_ranking(self) -> None:
        trials = [
            Trial(
                id=0,
                parameters=point(0.1, 0.1),
                state=TrialState.completed,
                observation=Observation(
                    values={"yield": 5.0, "qps": 1.0}, noise_std={"yield": 100.0}
                ),
            ),
            Trial(
                id=1,
                parameters=point(0.2, 0.2),
                state=TrialState.completed,
                observation=Observation(
                    values={"yield": 4.0, "qps": 1.0}, noise_std={"yield": 0.0}
                ),
            ),
        ]
        assert run(trials).trial_id == 0
