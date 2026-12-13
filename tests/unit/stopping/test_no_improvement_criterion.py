"""Unit tests for the `no_improvement_v1` criterion (roadmap task P7-09, spec 5.10; FR28).

The box of the card: an improving history continues, a flat history stops after the window, and
both hold for minimizing and for maximizing. Around it: the window and its boundary, the
relative amount (strictly more, relative to the magnitude, at a zero, cumulative over the
window), what counts as a trial (only completed ones), the outcome constraints, a weighted
goal, the goals that it refuses, and what the decision says.

Every expected answer is worked out by hand from the numbers written in the test. The rule, in
score terms where a higher score is better: with `n` completed trials and a window of `w`, the
criterion continues if `n <= w`, and otherwise stops unless the best score now is better than
the best score of the first `n - w` trials by strictly more than the relative amount times the
magnitude of that earlier best.
"""

from __future__ import annotations

from typing import ClassVar

import pytest
from no_improvement_fakes import (
    answersAlong,
    completed,
    makeCriterion,
    makeGoal,
    makeProblem,
    makeState,
    unfinished,
    yields,
)

from planexs.core.ConfigError import ConfigError
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig

MAXIMIZE = makeGoal({"yield": "maximize"})
MINIMIZE = makeGoal({"yield": "minimize"})


class TestAnImprovingHistoryContinues:
    def test_a_maximized_outcome_that_keeps_rising(self) -> None:
        trials = yields([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])

        assert answersAlong(makeCriterion(3), trials) == [False] * 9

    def test_a_minimized_outcome_that_keeps_falling(self) -> None:
        trials = yields([8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])

        assert (
            answersAlong(makeCriterion(3, goal=MINIMIZE), trials, goal=MINIMIZE) == [False] * 9
        )

    def test_the_reason_says_that_it_improved_and_from_what_to_what(self) -> None:
        decision = makeCriterion(3).evaluate(makeState(yields([1.0, 2.0, 3.0, 5.0])))

        assert decision.stop is False
        assert decision.reason == (
            "The best observed value of 'yield' improved by more than the relative amount "
            "0.0 over the last 3 completed trials: it was 1.0 before them and is 5.0 now."
        )

    def test_a_gain_made_by_the_last_trial_of_the_window_is_enough(self) -> None:
        # The best before the window is 3.0, and the last trial alone beats it.
        trials = yields([1.0, 2.0, 3.0, 3.0, 3.0, 4.0])

        assert makeCriterion(3).evaluate(makeState(trials)).stop is False


class TestAFlatHistoryStopsAfterTheWindow:
    def test_a_maximized_outcome_that_never_moves(self) -> None:
        trials = yields([5.0] * 8)

        # With three trials in the window it needs four to answer, and stops from then on.
        assert answersAlong(makeCriterion(3), trials) == [False] * 4 + [True] * 5

    def test_a_minimized_outcome_that_never_moves(self) -> None:
        trials = yields([5.0] * 8)

        assert answersAlong(makeCriterion(3, goal=MINIMIZE), trials, goal=MINIMIZE) == (
            [False] * 4 + [True] * 5
        )

    @pytest.mark.parametrize("window", [1, 2, 5, 10])
    def test_it_stops_at_the_first_trial_after_the_window_whatever_its_length(
        self, window: int
    ) -> None:
        trials = yields([5.0] * (window + 3))

        answers = answersAlong(makeCriterion(window), trials)

        assert answers == [False] * (window + 1) + [True] * 3

    def test_the_reason_says_that_it_did_not_improve_and_the_values(self) -> None:
        decision = makeCriterion(3).evaluate(makeState(yields([5.0] * 4)))

        assert decision.stop is True
        assert decision.reason == (
            "The best observed value of 'yield' did not improve by more than the relative "
            "amount 0.0 over the last 3 completed trials: it was 5.0 before them and is "
            "5.0 now."
        )

    def test_a_history_that_only_gets_worse_stops_for_a_maximized_outcome(self) -> None:
        trials = yields([8.0, 7.0, 6.0, 5.0, 4.0, 3.0])

        assert answersAlong(makeCriterion(2), trials) == [False] * 3 + [True] * 4


class TestTheDirectionComesFromTheGoal:
    DECREASING: ClassVar[list[float]] = [8.0, 7.0, 6.0, 5.0, 4.0, 3.0]

    def test_the_same_falling_history_stops_a_maximizer_and_continues_a_minimizer(
        self,
    ) -> None:
        trials = yields(self.DECREASING)

        maximizer = answersAlong(makeCriterion(2, goal=MAXIMIZE), trials, goal=MAXIMIZE)
        minimizer = answersAlong(makeCriterion(2, goal=MINIMIZE), trials, goal=MINIMIZE)

        assert maximizer == [False] * 3 + [True] * 4
        assert minimizer == [False] * 7

    def test_the_same_rising_history_continues_a_maximizer_and_stops_a_minimizer(self) -> None:
        trials = yields(sorted(self.DECREASING))

        maximizer = answersAlong(makeCriterion(2, goal=MAXIMIZE), trials, goal=MAXIMIZE)
        minimizer = answersAlong(makeCriterion(2, goal=MINIMIZE), trials, goal=MINIMIZE)

        assert maximizer == [False] * 7
        assert minimizer == [False] * 3 + [True] * 4

    def test_a_minimized_best_is_reported_in_the_units_of_the_outcome(self) -> None:
        decision = makeCriterion(3, goal=MINIMIZE).evaluate(
            makeState(yields([9.0, 8.0, 7.0, 5.0]), goal=MINIMIZE)
        )

        assert decision.stop is False
        assert decision.reason.endswith("it was 9.0 before them and is 5.0 now.")


class TestTheWindowAndItsBoundary:
    PLATEAU: ClassVar[list[float]] = [1.0, 2.0, 3.0, 5.0, 4.0, 4.0, 4.0, 4.0, 4.0]

    def test_it_stops_at_the_third_trial_after_the_best_for_a_window_of_three(self) -> None:
        # The best, 5.0, is the fourth trial. With the third trial after it (the seventh) the
        # best before the window is 5.0 and the best now is 5.0. One trial sooner (the sixth)
        # the best before the window is 3.0, so the study is still improving.
        answers = answersAlong(makeCriterion(3), yields(self.PLATEAU))

        assert answers == [False] * 7 + [True] * 3

    def test_it_is_the_same_for_a_minimized_outcome(self) -> None:
        trials = yields([10.0 - value for value in self.PLATEAU])

        answers = answersAlong(makeCriterion(3, goal=MINIMIZE), trials, goal=MINIMIZE)

        assert answers == [False] * 7 + [True] * 3

    def test_a_longer_window_waits_longer(self) -> None:
        answers = answersAlong(makeCriterion(4), yields(self.PLATEAU))

        assert answers == [False] * 8 + [True] * 2

    def test_a_better_value_late_in_the_plateau_starts_the_count_again(self) -> None:
        trials = yields([1.0, 2.0, 3.0, 5.0, 4.0, 4.0, 6.0, 4.0, 4.0, 4.0])

        answers = answersAlong(makeCriterion(3), trials)

        # The 6.0 (the seventh trial) beats the best before the window until the tenth trial.
        assert answers == [False] * 10 + [True]

    def test_only_more_than_the_window_gives_an_answer(self) -> None:
        criterion = makeCriterion(3)

        for count in range(4):
            decision = criterion.evaluate(makeState(yields([5.0] * count)))
            assert decision.stop is False
            assert decision.reason == (
                f"The number of completed trials, {count}, is not above the window of 3, so "
                "there is no earlier best value to compare with."
            )
        assert criterion.evaluate(makeState(yields([5.0] * 4))).stop is True

    def test_a_window_of_one_compares_the_last_trial_with_the_best_before_it(self) -> None:
        trials = yields([1.0, 3.0, 2.0, 4.0, 4.0])

        assert answersAlong(makeCriterion(1), trials) == [
            False,
            False,
            False,
            True,
            False,
            True,
        ]


class TestTheRelativeAmount:
    # Four trials and a window of three: the best before the window is the first value, and
    # the best now is the best of all four. A value of 8.0 and an amount of 0.25 make a
    # threshold of exactly 2.0, so a gain of 2.0 is not "more than", and 2.5 is.

    @pytest.mark.parametrize(
        ("last", "stops"),
        [(8.0, True), (9.0, True), (10.0, True), (10.5, False), (16.0, False)],
    )
    def test_a_maximized_gain_must_be_strictly_more_than_the_threshold(
        self, last: float, stops: bool
    ) -> None:
        criterion = makeCriterion(3, min_relative_improvement=0.25)

        decision = criterion.evaluate(makeState(yields([8.0, 1.0, 1.0, last])))

        assert decision.stop is stops

    @pytest.mark.parametrize(
        ("last", "stops"),
        [(8.0, True), (7.0, True), (6.0, True), (5.5, False), (0.0, False)],
    )
    def test_a_minimized_gain_must_be_strictly_more_than_the_threshold(
        self, last: float, stops: bool
    ) -> None:
        criterion = makeCriterion(3, min_relative_improvement=0.25, goal=MINIMIZE)
        state = makeState(yields([8.0, 9.0, 9.0, last]), goal=MINIMIZE)

        assert criterion.evaluate(state).stop is stops

    @pytest.mark.parametrize("scale", [0.5, 1.0, 128.0])  # powers of two: exact floats
    def test_the_amount_is_relative_so_the_scale_of_the_outcome_does_not_matter(
        self, scale: float
    ) -> None:
        criterion = makeCriterion(3, min_relative_improvement=0.25)

        at_threshold = [8.0 * scale, 1.0 * scale, 1.0 * scale, 10.0 * scale]
        above = [8.0 * scale, 1.0 * scale, 1.0 * scale, 10.5 * scale]

        assert criterion.evaluate(makeState(yields(at_threshold))).stop is True
        assert criterion.evaluate(makeState(yields(above))).stop is False

    @pytest.mark.parametrize(("last", "stops"), [(-6.0, True), (-5.5, False), (-7.0, True)])
    def test_it_is_relative_to_the_magnitude_of_a_negative_best(
        self, last: float, stops: bool
    ) -> None:
        # The best before the window is -8.0: a gain of 2.0 is a quarter of its magnitude.
        criterion = makeCriterion(3, min_relative_improvement=0.25)

        decision = criterion.evaluate(makeState(yields([-8.0, -9.0, -9.0, last])))

        assert decision.stop is stops

    def test_a_best_of_exactly_zero_counts_any_better_value(self) -> None:
        criterion = makeCriterion(3, min_relative_improvement=0.5)
        tiny_gain = 2.0**-40

        assert (
            criterion.evaluate(makeState(yields([0.0, -1.0, -1.0, tiny_gain]))).stop is False
        )
        assert criterion.evaluate(makeState(yields([0.0, -1.0, -1.0, 0.0]))).stop is True

    def test_the_default_amount_counts_any_better_value(self) -> None:
        tiny_gain = 1.0 + 2.0**-40
        criterion = makeCriterion(3)

        assert criterion.evaluate(makeState(yields([1.0, 1.0, 1.0, tiny_gain]))).stop is False
        assert criterion.evaluate(makeState(yields([1.0, 1.0, 1.0, 1.0]))).stop is True

    def test_gains_below_the_threshold_one_by_one_add_up_over_the_window(self) -> None:
        # 8.0 to 9.0 is a gain of 1.0 and 9.0 to 10.5 one of 1.5, each below the threshold of
        # 2.0. Together they are 2.5 over the window, which is more than 2.0.
        criterion = makeCriterion(3, min_relative_improvement=0.25)

        decision = criterion.evaluate(makeState(yields([8.0, 8.0, 9.0, 10.5])))

        assert decision.stop is False

    def test_the_window_slides_so_an_old_gain_stops_counting(self) -> None:
        trials = yields([8.0, 8.0, 9.0, 10.5, 10.5, 10.5, 10.5])
        criterion = makeCriterion(3, min_relative_improvement=0.25)

        # At the sixth trial the best before the window is 9.0, the threshold is 2.25, and the
        # gain to 10.5 is 1.5.
        assert answersAlong(criterion, trials) == [False] * 6 + [True] * 2

    def test_the_amount_is_written_in_the_reason(self) -> None:
        criterion = makeCriterion(3, min_relative_improvement=0.25)

        decision = criterion.evaluate(makeState(yields([8.0, 1.0, 1.0, 10.0])))

        assert decision.reason == (
            "The best observed value of 'yield' did not improve by more than the relative "
            "amount 0.25 over the last 3 completed trials: it was 8.0 before them and is "
            "10.0 now."
        )


class TestOnlyCompletedTrialsCount:
    def test_a_trial_that_never_completed_is_not_in_the_window(self) -> None:
        # Four completed trials, the last one the best, with ten failed ones among them. If a
        # failed trial counted toward the window, the best would be out of it.
        trials = [
            completed(0, **{"yield": 1.0}),
            *[unfinished(1 + i, TrialState.failed) for i in range(5)],
            completed(6, **{"yield": 2.0}),
            completed(7, **{"yield": 3.0}),
            *[unfinished(8 + i, TrialState.failed) for i in range(5)],
            completed(13, **{"yield": 5.0}),
        ]

        decision = makeCriterion(3).evaluate(makeState(trials))

        assert decision.stop is False
        assert decision.reason.endswith("it was 1.0 before them and is 5.0 now.")

    @pytest.mark.parametrize(
        "state", [TrialState.pending, TrialState.failed, TrialState.abandoned]
    )
    def test_a_study_with_few_completed_trials_waits_however_many_others_there_are(
        self, state: TrialState
    ) -> None:
        trials = [*yields([5.0] * 3), *[unfinished(3 + i, state) for i in range(10)]]

        decision = makeCriterion(3).evaluate(makeState(trials))

        assert decision.stop is False
        assert decision.reason.startswith("The number of completed trials, 3,")

    def test_they_neither_fill_the_window_nor_reset_it(self) -> None:
        flat = yields([5.0] * 6)
        mixed = [
            flat[0],
            unfinished(10, TrialState.pending),
            flat[1],
            unfinished(11, TrialState.failed),
            flat[2],
            unfinished(12, TrialState.abandoned),
            flat[3],
            flat[4],
            unfinished(13, TrialState.failed),
            flat[5],
        ]
        criterion = makeCriterion(3)

        # Every prefix of the mixed history decides as the completed trials alone would.
        for length in range(len(mixed) + 1):
            prefix = mixed[:length]
            n_completed = sum(trial.state is TrialState.completed for trial in prefix)
            assert criterion.evaluate(makeState(prefix)) == criterion.evaluate(
                makeState(flat[:n_completed])
            )

    def test_a_pending_trial_that_has_no_observation_cannot_improve_anything(self) -> None:
        trials = [*yields([5.0] * 4), unfinished(4, TrialState.pending)]

        assert makeCriterion(3).evaluate(makeState(trials)).stop is True


class TestTheOutcomeConstraints:
    # Maximize the yield while the throughput `qps` stays at 10 or more.
    GOAL = makeGoal({"yield": "maximize"}, constraints=[("qps", ">=", 10.0)])

    @staticmethod
    def rows(*pairs: tuple[float, float]) -> list[Trial]:
        return [
            completed(index, **{"yield": value, "qps": qps})
            for index, (value, qps) in enumerate(pairs)
        ]

    def test_a_better_yield_that_breaks_the_limit_is_not_an_improvement(self) -> None:
        trials = self.rows((1.0, 20.0), (1.0, 20.0), (1.0, 20.0), (100.0, 5.0))
        criterion = makeCriterion(3, goal=self.GOAL)

        decision = criterion.evaluate(makeState(trials, goal=self.GOAL))

        assert decision.stop is True
        assert decision.reason == (
            "The best observed value of 'yield', among the trials that meet the outcome "
            "constraints, did not improve by more than the relative amount 0.0 over the last "
            "3 completed trials: it was 1.0 before them and is 1.0 now."
        )

    def test_the_constraints_can_be_ignored(self) -> None:
        trials = self.rows((1.0, 20.0), (1.0, 20.0), (1.0, 20.0), (100.0, 5.0))
        criterion = makeCriterion(3, goal=self.GOAL, respect_outcome_constraints=False)

        decision = criterion.evaluate(makeState(trials, goal=self.GOAL))

        assert decision.stop is False
        assert decision.reason.endswith("it was 1.0 before them and is 100.0 now.")

    def test_a_bound_that_is_met_exactly_is_feasible(self) -> None:
        trials = self.rows(*[(1.0, 10.0)] * 4)

        decision = makeCriterion(3, goal=self.GOAL).evaluate(makeState(trials, goal=self.GOAL))

        assert decision.stop is True
        assert "it was 1.0 before them and is 1.0 now." in decision.reason

    def test_with_no_feasible_trial_there_is_no_best_value_and_it_continues(self) -> None:
        trials = self.rows(*[(1.0, 5.0)] * 4)

        decision = makeCriterion(3, goal=self.GOAL).evaluate(makeState(trials, goal=self.GOAL))

        assert decision.stop is False
        assert decision.reason == (
            "None of the 4 completed trials meets the outcome constraints of the goal, so "
            "there is no best value to follow yet."
        )

    def test_without_the_constraints_the_same_history_is_a_plateau(self) -> None:
        trials = self.rows(*[(1.0, 5.0)] * 4)
        criterion = makeCriterion(3, goal=self.GOAL, respect_outcome_constraints=False)

        assert criterion.evaluate(makeState(trials, goal=self.GOAL)).stop is True

    def test_the_first_feasible_trial_inside_the_window_is_an_improvement_from_nothing(
        self,
    ) -> None:
        trials = self.rows((1.0, 5.0), (1.0, 5.0), (2.0, 20.0), (2.0, 20.0))

        decision = makeCriterion(3, goal=self.GOAL).evaluate(makeState(trials, goal=self.GOAL))

        assert decision.stop is False
        assert decision.reason == (
            "The first completed trial that meets the outcome constraints of the goal is "
            "among the last 3 of 4, so the best value is new: it is 2.0."
        )

    def test_a_feasible_trial_found_before_the_window_starts_the_plateau(self) -> None:
        trials = self.rows((1.0, 20.0), (1.0, 5.0), (1.0, 5.0), (1.0, 5.0))

        decision = makeCriterion(3, goal=self.GOAL).evaluate(makeState(trials, goal=self.GOAL))

        assert decision.stop is True

    def test_a_goal_without_constraints_is_not_changed_by_the_flag(self) -> None:
        trials = yields([5.0] * 4)

        for flag in (True, False):
            criterion = makeCriterion(3, respect_outcome_constraints=flag)
            assert criterion.evaluate(makeState(trials)).stop is True


class TestAWeightedGoal:
    GOAL = makeGoal(
        {"yield": "maximize", "qps": "minimize"}, weights={"yield": 1.0, "qps": 1.0}
    )

    @staticmethod
    def rows(*pairs: tuple[float, float]) -> list[Trial]:
        return [
            completed(index, **{"yield": value, "qps": qps})
            for index, (value, qps) in enumerate(pairs)
        ]

    def test_the_score_is_what_is_followed_and_not_one_outcome(self) -> None:
        # The yield rises by one at each trial, and so does the throughput that is minimized:
        # the score, yield minus qps, stays at 1.0.
        trials = self.rows((1.0, 0.0), (2.0, 1.0), (3.0, 2.0), (4.0, 3.0))
        criterion = makeCriterion(3, goal=self.GOAL)

        decision = criterion.evaluate(makeState(trials, goal=self.GOAL))

        assert decision.stop is True
        assert decision.reason == (
            "The best weighted score of the goal did not improve by more than the relative "
            "amount 0.0 over the last 3 completed trials: it was 1.0 before them and is "
            "1.0 now."
        )

    def test_the_weights_decide_what_improves(self) -> None:
        goal = makeGoal(
            {"yield": "maximize", "qps": "minimize"}, weights={"yield": 2.0, "qps": 1.0}
        )
        trials = self.rows((1.0, 0.0), (2.0, 1.0), (3.0, 2.0), (4.0, 3.0))

        # The score is 2 * yield - qps: 2, 3, 4, 5.
        decision = makeCriterion(3, goal=goal).evaluate(makeState(trials, goal=goal))

        assert decision.stop is False
        assert decision.reason.endswith("it was 2.0 before them and is 5.0 now.")

    def test_one_weighted_outcome_is_still_reported_in_its_own_units(self) -> None:
        goal = makeGoal({"yield": "maximize"}, weights={"yield": 2.0})

        decision = makeCriterion(3, goal=goal).evaluate(
            makeState(yields([4.0, 4.0, 4.0, 4.0]), goal=goal)
        )

        assert decision.stop is True
        assert decision.reason.endswith("it was 4.0 before them and is 4.0 now.")


class TestWhatItRefuses:
    def test_a_goal_of_another_type_is_refused_by_name(self) -> None:
        goal = ExploreGoal.fromConfig(ExploreGoalConfig())

        with pytest.raises(ConfigError, match="stopping 'no_improvement_v1'") as caught:
            makeCriterion(3).evaluate(makeState(yields([1.0, 2.0]), goal=goal))

        assert caught.value.field_path == "goal"

    def test_a_pareto_goal_is_refused_with_the_weights_as_the_fix(self) -> None:
        goal = makeGoal({"yield": "maximize", "qps": "maximize"})

        with pytest.raises(ConfigError, match="Pareto") as caught:
            makeCriterion(3).evaluate(makeState(yields([1.0, 2.0]), goal=goal))

        assert caught.value.field_path == "goal.weights"
        assert "stopping 'no_improvement_v1'" in str(caught.value)

    def test_it_is_refused_before_any_trial_exists(self) -> None:
        goal = ExploreGoal.fromConfig(ExploreGoalConfig())

        with pytest.raises(ConfigError):
            makeCriterion(3).evaluate(makeState([], goal=goal))

    def test_an_outcome_of_the_goal_that_the_problem_does_not_have_is_named(self) -> None:
        problem = makeProblem(("throughput",))

        with pytest.raises(ConfigError, match="yield") as caught:
            makeCriterion(3).evaluate(makeState([], problem=problem))

        assert caught.value.field_path == "goal.outcomes"
        assert "throughput" in str(caught.value)


class TestWhatTheDecisionSays:
    def test_it_names_the_criterion_on_every_branch(self) -> None:
        criterion = makeCriterion(3)
        histories = [yields([]), yields([5.0] * 4), yields([1.0, 2.0, 3.0, 4.0])]

        for trials in histories:
            assert criterion.evaluate(makeState(trials)).criterion == "no_improvement_v1"

    def test_it_carries_the_version_of_the_history_it_was_made_on(self) -> None:
        criterion = makeCriterion(3)

        assert criterion.evaluate(makeState([], history_version=0)).history_version == 0
        stopped = criterion.evaluate(makeState(yields([5.0] * 4), history_version=9))
        assert stopped.history_version == 9

    def test_every_answer_has_a_reason_with_numbers_in_it(self) -> None:
        criterion = makeCriterion(3)

        for trials in (yields([5.0] * 2), yields([5.0] * 5), yields([1.0, 2.0, 3.0, 9.0])):
            decision = criterion.evaluate(makeState(trials))
            assert decision.reason.strip()
            assert any(character.isdigit() for character in decision.reason)

    def test_the_same_state_gives_the_same_decision(self) -> None:
        state = makeState(yields([1.0, 2.0, 2.0, 2.0, 2.0]), history_version=5)
        criterion = makeCriterion(3)

        assert criterion.evaluate(state) == criterion.evaluate(state)

    def test_another_window_gives_another_decision_on_the_same_state(self) -> None:
        state = makeState(yields([1.0, 2.0, 3.0, 3.0, 3.0]))

        assert makeCriterion(2).evaluate(state).stop is True
        assert makeCriterion(3).evaluate(state).stop is False

    def test_it_changes_nothing_in_the_state(self) -> None:
        trials = yields([5.0] * 5)
        state = makeState(trials, history_version=6, ask_index=2)

        makeCriterion(3).evaluate(state)

        assert list(state.trials) == trials
        assert (state.history_version, state.ask_index) == (6, 2)

    def test_the_order_of_the_history_is_the_order_of_the_trials(self) -> None:
        # The same four values, in two orders: the best last improves, the best first does not.
        rising = makeCriterion(3).evaluate(makeState(yields([1.0, 2.0, 3.0, 5.0])))
        falling = makeCriterion(3).evaluate(makeState(yields([5.0, 3.0, 2.0, 1.0])))

        assert rising.stop is False
        assert falling.stop is True
