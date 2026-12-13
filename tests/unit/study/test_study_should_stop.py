"""Unit tests for `Study.shouldStop` and the stopping criteria a study is configured with
(roadmap task P7-11, specification 5.10, FR28).

What is tested: the answer of a study with no criterion, with the real `max_trials_v1` (which
trials count, when it flips) and with several criteria (one `stop` is enough, in what order
the decisions and the reasons come); that the answer carries the history version it was made
on and that asking changes nothing; that a criterion is checked against the study's
components when the study is built, with the policy's components counting; and the errors of
a configuration that is wrong, with their paths.
"""

from __future__ import annotations

from typing import Any

import pytest
from study_component_fakes import defineProbeCriterion
from study_fakes import composed, continuous, levelSet, maximize, problemOf

from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.study.Study import Study
from planexs.study.StudyStopDecision import StudyStopDecision

RANDOM = {"type": "random_policy_v1"}


def budget(n_trials: int) -> dict[str, Any]:
    """The configuration of a trial budget."""
    return {"type": "max_trials_v1", "n_trials": n_trials}


def newStudy(n_completed: int = 0, *, stopping: Any = None, policy: Any = None) -> Study:
    """A study over one real `x` with `n_completed` completed trials and the given criteria."""
    study = Study(
        problemOf(),
        maximize("y"),
        policy=RANDOM if policy is None else policy,
        seed=2,
        stopping=stopping,
    )
    for i in range(n_completed):
        study.attach({"x": (i + 1) / 20}, {"y": float(i)})
    return study


class TestNoCriterion:
    def test_the_study_cannot_say_that_it_may_stop_and_says_why(self) -> None:
        answer = newStudy(5).shouldStop()

        assert isinstance(answer, StudyStopDecision)
        assert answer.stop is False
        assert answer.decisions == ()
        assert "No stopping criterion is configured" in answer.reason

    def test_an_empty_list_is_the_same_as_none_given(self) -> None:
        assert newStudy(stopping=[]).shouldStop() == newStudy().shouldStop()


class TestATrialBudget:
    def test_it_continues_below_the_budget_and_stops_at_it(self) -> None:
        stops = [newStudy(n, stopping=[budget(3)]).shouldStop().stop for n in range(5)]

        assert stops == [False, False, False, True, True]

    def test_the_reason_names_the_criterion_and_the_numbers(self) -> None:
        answer = newStudy(3, stopping=[budget(3)]).shouldStop()

        assert answer.reason.startswith("max_trials_v1: ")
        assert "3" in answer.reason

    def test_only_completed_trials_use_the_budget(self) -> None:
        study = newStudy(2, stopping=[budget(3)])
        pending = study._history.add({"x": 0.91})
        failing = study._history.add({"x": 0.92})
        abandoned = study._history.add({"x": 0.93})
        study.fail(failing.id, "the instrument broke")
        study.abandon(abandoned.id)

        assert study.shouldStop().stop is False

        study.tell(pending.id, {"y": 1.0})

        assert study.shouldStop().stop is True

    def test_data_attached_from_outside_counts_as_soon_as_it_is_completed(self) -> None:
        study = newStudy(2, stopping=[budget(3)])

        study.attach({"x": 0.5}, {"y": 1.0})

        assert study.shouldStop().stop is True


class TestSeveralCriteria:
    def test_one_that_stops_is_enough(self) -> None:
        answer = newStudy(3, stopping=[budget(100), budget(3)]).shouldStop()

        assert answer.stop is True
        assert [d.stop for d in answer.decisions] == [False, True]

    def test_the_order_of_the_decisions_is_the_order_configured(self) -> None:
        answer = newStudy(4, stopping=[budget(10), budget(2), budget(7)]).shouldStop()

        assert [d.stop for d in answer.decisions] == [False, True, False]

    def test_when_one_stops_the_reason_is_that_of_the_criteria_that_stopped(self) -> None:
        answer = newStudy(3, stopping=[budget(100), budget(3)]).shouldStop()

        assert answer.reason == f"max_trials_v1: {answer.decisions[1].reason}"
        assert answer.decisions[0].reason not in answer.reason

    def test_when_none_stops_every_reason_is_in_it(self) -> None:
        answer = newStudy(1, stopping=[budget(100), budget(50)]).shouldStop()

        assert answer.stop is False
        assert all(d.reason in answer.reason for d in answer.decisions)

    def test_each_criterion_is_evaluated_even_when_an_earlier_one_has_stopped(
        self, componentKinds: KindTable
    ) -> None:
        # The decisions are data for the caller too (how far each criterion is from firing),
        # so no criterion is skipped because another has already said stop.
        probe = defineProbeCriterion()
        study = newStudy(
            stopping=[
                {"type": "probe_stopping_v1", "stop": True, "label": "first"},
                {"type": "probe_stopping_v1", "stop": False, "label": "second"},
            ]
        )

        answer = study.shouldStop()

        assert len(probe.seen) == 2
        assert [d.stop for d in answer.decisions] == [True, False]


class TestWhatItReadsAndWhatItChanges:
    def test_the_decision_carries_the_version_of_the_history_it_was_made_on(self) -> None:
        study = newStudy(4, stopping=[budget(3)])

        answer = study.shouldStop()

        assert answer.history_version == study.history_version
        assert all(d.history_version == study.history_version for d in answer.decisions)

    def test_a_decision_is_out_of_date_exactly_when_the_study_has_changed(self) -> None:
        study = newStudy(1, stopping=[budget(3)])
        before = study.shouldStop()

        study.attach({"x": 0.7}, {"y": 1.0})

        assert study.shouldStop().history_version != before.history_version

    def test_it_flips_when_the_history_does(self) -> None:
        study = newStudy(2, stopping=[budget(3)])
        assert study.shouldStop().stop is False

        study.attach({"x": 0.7}, {"y": 1.0})

        assert study.shouldStop().stop is True

    def test_asking_twice_with_no_change_gives_the_same_answer(self) -> None:
        study = newStudy(2, stopping=[budget(3)])

        assert study.shouldStop() == study.shouldStop()

    def test_asking_changes_nothing_in_the_study(self) -> None:
        study = newStudy(2, stopping=[budget(3)])
        study._history.add({"x": 0.97})
        before = (
            study.history_version,
            study.trials(),
            study.toConfig(),
            study.componentStates(),
        )

        study.shouldStop()
        study.shouldStop()

        assert before == (
            study.history_version,
            study.trials(),
            study.toConfig(),
            study.componentStates(),
        )

    def test_the_criterion_is_handed_a_snapshot_of_the_state_and_not_the_study(
        self, componentKinds: KindTable
    ) -> None:
        probe = defineProbeCriterion()
        study = newStudy(3, stopping=[{"type": "probe_stopping_v1"}])

        study.shouldStop()
        study.attach({"x": 0.99}, {"y": 0.0})

        (state,) = probe.seen
        assert not isinstance(state, Study)
        assert len(state.trials) == 3 and len(study.trials()) == 4
        assert state.problem is study.problem and state.goal is study.goal

    def test_the_study_reports_and_never_stops_anything_by_itself(self) -> None:
        study = newStudy(5, stopping=[budget(3)])

        assert study.shouldStop().stop is True
        # Still a study that works: the caller decides what the answer means.
        study.attach({"x": 0.99}, {"y": 0.0})
        assert len(study.trials()) == 6


class TestTheCriteriaAreCheckedWhenTheStudyIsBuilt:
    def test_an_unmet_need_raises_a_compatibility_error_and_the_criterion_does_not_run(
        self, componentKinds: KindTable
    ) -> None:
        probe = defineProbeCriterion(needs=frozenset({"goal:level_set"}))

        with pytest.raises(CompatibilityError) as raised:
            newStudy(stopping=[{"type": "probe_stopping_v1"}])

        assert probe.seen == []
        assert "goal:level_set" in str(raised.value)
        assert "probe_stopping_v1" in str(raised.value)

    def test_the_need_is_met_when_the_goal_is_of_the_type(
        self, componentKinds: KindTable
    ) -> None:
        defineProbeCriterion(needs=frozenset({"goal:level_set"}))

        study = Study(
            problemOf(),
            levelSet("y", 0.5),
            seed=1,
            stopping=[{"type": "probe_stopping_v1"}],
        )

        assert study.shouldStop().stop is False

    def test_a_component_of_the_policy_can_meet_the_need(
        self, componentKinds: KindTable
    ) -> None:
        defineProbeCriterion(needs=frozenset({"posterior:gaussian"}))

        study = newStudy(policy=composed(), stopping=[{"type": "probe_stopping_v1"}])

        assert study.shouldStop().stop is False

    def test_when_no_component_can_the_error_says_which_ones_would(
        self, componentKinds: KindTable
    ) -> None:
        defineProbeCriterion(needs=frozenset({"posterior:gaussian"}))

        with pytest.raises(CompatibilityError) as raised:
            newStudy(policy=RANDOM, stopping=[{"type": "probe_stopping_v1"}])

        assert "single_task_gp_v1" in str(raised.value)

    def test_every_unmet_need_of_every_criterion_is_reported_together(
        self, componentKinds: KindTable
    ) -> None:
        defineProbeCriterion("needs_level_set_v1", needs=frozenset({"goal:level_set"}))
        defineProbeCriterion("needs_explore_v1", needs=frozenset({"goal:explore"}))

        with pytest.raises(CompatibilityError) as raised:
            newStudy(stopping=[{"type": "needs_level_set_v1"}, {"type": "needs_explore_v1"}])

        assert "goal:level_set" in str(raised.value) and "goal:explore" in str(raised.value)

    def test_the_policy_is_still_checked_first_and_with_its_own_message(self) -> None:
        # A policy that cannot serve the goal fails the way it did before criteria existed.
        problem = problemOf(*continuous("y", "z"))

        with pytest.raises(CompatibilityError) as raised:
            Study(problem, maximize("y", "z"), policy=composed(), seed=1, stopping=[budget(3)])

        assert "objectives:single" in str(raised.value)
        assert "qlog_nei_v1" in str(raised.value)


class TestAWrongConfiguration:
    def test_a_missing_budget_carries_the_position_and_the_field(self) -> None:
        with pytest.raises(ConfigError) as raised:
            newStudy(stopping=[budget(3), {"type": "max_trials_v1"}])

        assert raised.value.field_path == "stopping[1].n_trials"

    def test_an_unknown_criterion_lists_the_ones_that_exist(self) -> None:
        with pytest.raises(ConfigError) as raised:
            newStudy(stopping=[{"type": "max_trial_v1", "n_trials": 3}])

        assert raised.value.field_path == "stopping[0].type"
        assert "max_trials_v1" in str(raised.value)

    @pytest.mark.parametrize("given", ["max_trials_v1", {"type": "max_trials_v1"}, 3])
    def test_something_that_is_not_a_list_is_refused(self, given: Any) -> None:
        with pytest.raises(ConfigError) as raised:
            newStudy(stopping=given)

        assert raised.value.field_path == "stopping"

    def test_an_item_that_is_not_a_configuration_is_refused_by_position(self) -> None:
        with pytest.raises(ConfigError) as raised:
            newStudy(stopping=[budget(3), "max_trials_v1"])

        assert raised.value.field_path == "stopping[1]"
