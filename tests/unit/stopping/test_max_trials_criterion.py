"""Unit tests for the `max_trials_v1` criterion (roadmap task P7-08, specification 5.10; FR28).

The first box of the card: the decision values and their reasons. What is tested: the number of
completed trials against the budget at, below and above it, that only completed trials count,
the history version and the name that the decision carries, the reasons as they are written,
and the criterion as the registry gives it.
"""

from __future__ import annotations

from typing import Any

import pytest
from stopping_fakes import makeGoal, makeProblem, makeState, makeTrial, makeTrials

import planexs.stopping  # noqa: F401
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.stopping.AbstractStoppingCriterion import AbstractStoppingCriterion
from planexs.stopping.MaxTrials import MaxTrials
from planexs.stopping.MaxTrialsConfig import MaxTrialsConfig
from planexs.stopping.StopDecision import StopDecision
from planexs.stopping.stoppingRegistry import stoppingRegistry


def criterion(n_trials: int) -> MaxTrials:
    """The criterion with a budget, made the way a study makes one: from a mapping."""
    resolved = resolveComponent(
        stoppingRegistry(), {"type": "max_trials_v1", "n_trials": n_trials}
    )
    built = resolved.entry.builder(
        resolved.config, problem=makeProblem(), goal=makeGoal(), runtime=RuntimeConfig()
    )
    assert isinstance(built, MaxTrials)
    return built


def decide(n_trials: int, trials: list[Trial] | None = None, **state: Any) -> StopDecision:
    """The decision of the criterion on a state that holds the trials."""
    return criterion(n_trials).evaluate(makeState(trials, **state))


class TestBelowTheBudget:
    def test_it_continues_and_says_how_far_it_is(self) -> None:
        decision = decide(5, makeTrials(completed=2))

        assert decision.stop is False
        assert decision.reason == "The number of completed trials, 2, is below the limit of 5."

    def test_one_trial_short_of_the_budget_it_still_continues(self) -> None:
        decision = decide(5, makeTrials(completed=4))

        assert decision.stop is False
        assert decision.reason == "The number of completed trials, 4, is below the limit of 5."

    def test_with_no_trial_at_all_it_continues(self) -> None:
        decision = decide(5)

        assert decision.stop is False
        assert decision.reason == "The number of completed trials, 0, is below the limit of 5."


class TestAtTheBudget:
    def test_it_stops_when_the_count_is_reached(self) -> None:
        decision = decide(5, makeTrials(completed=5))

        assert decision.stop is True
        assert (
            decision.reason == "The number of completed trials, 5, has reached the limit of 5."
        )

    def test_a_budget_of_one_is_reached_by_the_first_completed_trial(self) -> None:
        assert decide(1).stop is False
        assert decide(1, makeTrials(completed=1)).stop is True


class TestAboveTheBudget:
    def test_a_study_over_its_budget_stops_and_says_both_numbers(self) -> None:
        # Data attached before the first ask can put a study over the budget at the start.
        decision = decide(5, makeTrials(completed=8))

        assert decision.stop is True
        assert (
            decision.reason == "The number of completed trials, 8, has reached the limit of 5."
        )


class TestOnlyCompletedTrialsCount:
    @pytest.mark.parametrize("state", ["pending", "failed", "abandoned"])
    def test_a_trial_that_never_completed_uses_none_of_the_budget(self, state: str) -> None:
        trials = makeTrials(**{state: 10})

        decision = decide(5, trials)

        assert decision.stop is False
        assert "completed trials, 0," in decision.reason

    def test_they_do_not_push_a_study_over_the_budget_that_the_completed_ones_leave(
        self,
    ) -> None:
        trials = makeTrials(completed=4, failed=3, pending=2, abandoned=2)

        assert decide(5, trials).stop is False

    def test_they_do_not_hold_back_a_study_that_has_completed_enough(self) -> None:
        trials = makeTrials(completed=5, failed=3, pending=2, abandoned=2)

        decision = decide(5, trials)

        assert decision.stop is True
        assert "completed trials, 5," in decision.reason

    def test_the_order_of_the_trials_does_not_matter(self) -> None:
        mixed = [
            makeTrial(0, TrialState.failed),
            makeTrial(1, TrialState.completed),
            makeTrial(2, TrialState.pending),
            makeTrial(3, TrialState.completed),
            makeTrial(4, TrialState.abandoned),
            makeTrial(5, TrialState.completed),
        ]

        assert decide(3, mixed).stop is True
        assert decide(4, mixed).stop is False


class TestAsTheStudyGrows:
    def test_it_stops_at_the_trial_that_reaches_the_budget_and_not_before(self) -> None:
        trials = [makeTrial(i, TrialState.completed) for i in range(8)]

        answers = [decide(5, trials[:count]).stop for count in range(len(trials) + 1)]

        assert answers == [False] * 5 + [True] * 4

    def test_a_pending_trial_that_completes_is_counted_from_then_on(self) -> None:
        pending = makeTrials(completed=4, pending=1)
        completed = makeTrials(completed=5)

        assert decide(5, pending).stop is False
        assert decide(5, completed).stop is True


class TestWhatTheDecisionSays:
    def test_it_names_the_criterion(self) -> None:
        assert decide(5).criterion == "max_trials_v1"

    def test_it_carries_the_version_of_the_history_it_was_made_on(self) -> None:
        assert decide(5, makeTrials(completed=2), history_version=7).history_version == 7
        assert decide(5, history_version=0).history_version == 0

    def test_the_same_state_gives_the_same_decision(self) -> None:
        state = makeState(makeTrials(completed=3, failed=1), history_version=4)
        stopping = criterion(3)

        assert stopping.evaluate(state) == stopping.evaluate(state)

    def test_another_budget_gives_another_decision_on_the_same_state(self) -> None:
        state = makeState(makeTrials(completed=3))

        assert criterion(3).evaluate(state).stop is True
        assert criterion(4).evaluate(state).stop is False

    def test_it_changes_nothing_in_the_state(self) -> None:
        trials = makeTrials(completed=3, pending=1)
        state = makeState(trials, history_version=6, ask_index=2)

        criterion(3).evaluate(state)

        assert list(state.trials) == trials
        assert (state.history_version, state.ask_index) == (6, 2)


class TestTheRegisteredCriterion:
    def test_the_entry_is_the_one_the_card_asks_for(self) -> None:
        entry = stoppingRegistry().lookup("max_trials_v1")

        assert entry.name == "max_trials_v1"
        assert entry.config_schema is MaxTrialsConfig
        assert entry.builder == MaxTrials.fromConfig
        assert entry.description == "Stop when the completed trials reach a configured count."

    def test_it_is_built_from_the_mapping_of_a_configuration_file(self) -> None:
        # The shape of the example in specification 9.2: `{type: max_trials_v1, n_trials: 60}`.
        resolved = resolveComponent(
            stoppingRegistry(), {"type": "max_trials_v1", "n_trials": 60}
        )

        built = resolved.entry.builder(
            resolved.config, problem=makeProblem(), goal=makeGoal(), runtime=RuntimeConfig()
        )

        assert isinstance(built, AbstractStoppingCriterion)
        assert built.config.n_trials == 60
        assert built.evaluate(makeState(makeTrials(completed=59))).stop is False
        assert built.evaluate(makeState(makeTrials(completed=60))).stop is True

    def test_it_is_labelled_with_its_kind_and_name(self) -> None:
        assert criterion(5).label == "stopping 'max_trials_v1'"
