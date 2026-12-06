"""Unit tests for `History` (roadmap task P6-09, specification 5.2, 5.4; ADR-0012).

What is tested: the ids come from a counter, are unique and increase, and an invalid trial does
not use one up; the version changes at each change of a trial's state (a trial added, a trial
moved) and at nothing else (a read, a lookup, a refused move or a refused trial); the list only
grows and never reorders; and a trial that was handed out is never rewritten.
"""

from __future__ import annotations

import numpy as np
import pytest

from planexs.core.TrialStateError import TrialStateError
from planexs.domain.Observation import Observation
from planexs.domain.Outcome import Outcome
from planexs.domain.TrialState import TrialState
from planexs.study.History import History

OUTCOMES = [Outcome(name="y", type="continuous")]


def observed(value: float = 1.0) -> Observation:
    """An observation of the one outcome."""
    return Observation.create(OUTCOMES, {"y": value})


class TestANewHistory:
    def test_it_is_empty_at_version_zero(self) -> None:
        history = History()

        assert len(history) == 0
        assert history.trials() == ()
        assert history.version == 0

    def test_the_first_trial_has_the_id_zero(self) -> None:
        assert History().add({"x": 0.5}).id == 0


class TestIds:
    def test_they_come_from_a_counter_and_increase_by_one(self) -> None:
        history = History()

        ids = [history.add({"x": value / 10}).id for value in range(6)]

        assert ids == [0, 1, 2, 3, 4, 5]

    def test_they_are_unique_whatever_the_state_a_trial_is_made_in(self) -> None:
        history = History()
        made = [
            history.add({"x": 0.1}),
            history.add({"x": 0.2}, state=TrialState.completed, observation=observed()),
            history.add({"x": 0.3}, state=TrialState.failed, reason="crashed"),
            history.add({"x": 0.4}),
        ]

        ids = [trial.id for trial in made]

        assert ids == sorted(set(ids)) == [0, 1, 2, 3]

    def test_a_move_does_not_use_one_up_and_the_next_trial_goes_on_counting(self) -> None:
        history = History()
        history.add({"x": 0.1})
        history.transition(0, TrialState.abandoned)

        assert history.add({"x": 0.2}).id == 1

    def test_the_same_parameterization_gets_a_new_id_each_time(self) -> None:
        # Replicated evaluations of one parameterization are allowed (specification 5.4).
        history = History()

        assert [history.add({"x": 0.5}).id for _ in range(3)] == [0, 1, 2]

    def test_an_invalid_trial_does_not_use_one_up(self) -> None:
        history = History()
        with pytest.raises(ValueError, match="observation"):
            history.add({"x": 0.1}, state=TrialState.completed)

        assert history.add({"x": 0.2}).id == 0

    def test_two_histories_count_apart(self) -> None:
        first, second = History(), History()
        first.add({"x": 0.1})
        first.add({"x": 0.2})

        assert second.add({"x": 0.3}).id == 0


class TestAddingATrial:
    def test_a_trial_is_pending_unless_it_is_given_another_state(self) -> None:
        trial = History().add({"x": 0.5})

        assert trial.state is TrialState.pending
        assert trial.observation is None
        assert trial.reason is None
        assert dict(trial.metadata) == {}

    def test_it_keeps_what_it_is_given(self) -> None:
        trial = History().add(
            {"x": 0.5},
            state=TrialState.completed,
            observation=observed(3.0),
            metadata={"worker": "a"},
        )

        assert trial.state is TrialState.completed
        assert trial.observation == observed(3.0)
        assert dict(trial.metadata) == {"worker": "a"}
        assert dict(trial.parameters) == {"x": 0.5}

    def test_a_failed_trial_keeps_its_reason(self) -> None:
        trial = History().add({"x": 0.5}, state=TrialState.failed, reason="timeout")

        assert trial.reason == "timeout"

    @pytest.mark.parametrize(
        ("fields", "message"),
        [
            ({"state": TrialState.completed}, "observation"),
            ({"state": TrialState.failed}, "reason"),
            ({"state": TrialState.failed, "reason": "  "}, "reason"),
            ({"observation": observed()}, "observation"),
            ({"reason": "why"}, "reason"),
        ],
        ids=[
            "completed without observation",
            "failed without reason",
            "failed with a blank reason",
            "pending with an observation",
            "pending with a reason",
        ],
    )
    def test_a_trial_that_its_state_does_not_fit_is_refused(
        self, fields: dict[str, object], message: str
    ) -> None:
        history = History()

        with pytest.raises(ValueError, match=message):
            history.add({"x": 0.5}, **fields)  # type: ignore[arg-type]

        assert len(history) == 0
        assert history.version == 0

    def test_a_value_that_is_not_finite_is_refused(self) -> None:
        history = History()

        with pytest.raises(ValueError, match="finite"):
            history.add({"x": float("nan")})

        assert (len(history), history.version) == (0, 0)


class TestMovingATrial:
    def test_a_pending_trial_can_be_completed_failed_or_abandoned(self) -> None:
        history = History()
        for _ in range(3):
            history.add({"x": 0.5})

        done = history.transition(0, TrialState.completed, observation=observed(2.0))
        failed = history.transition(1, TrialState.failed, reason="crashed")
        dropped = history.transition(2, TrialState.abandoned)

        assert [trial.state for trial in (done, failed, dropped)] == [
            TrialState.completed,
            TrialState.failed,
            TrialState.abandoned,
        ]
        assert done.observation == observed(2.0)
        assert failed.reason == "crashed"

    def test_the_new_record_has_the_same_id_parameters_and_metadata_and_the_same_place(
        self,
    ) -> None:
        history = History()
        history.add({"x": 0.1})
        history.add({"x": 0.2}, metadata={"k": 1})
        history.add({"x": 0.3})

        moved = history.transition(1, TrialState.completed, observation=observed())

        assert (moved.id, dict(moved.parameters), dict(moved.metadata)) == (
            1,
            {"x": 0.2},
            {"k": 1},
        )
        assert [trial.id for trial in history.trials()] == [0, 1, 2]
        assert history.get(1) is moved

    def test_a_terminal_trial_never_moves_again(self) -> None:
        history = History()
        history.add({"x": 0.5})
        history.transition(0, TrialState.completed, observation=observed())

        for target in (TrialState.pending, TrialState.completed, TrialState.failed):
            with pytest.raises(TrialStateError):
                history.transition(0, target, observation=observed(), reason="r")

        assert history.get(0).state is TrialState.completed

    def test_a_move_to_pending_is_refused(self) -> None:
        history = History()
        history.add({"x": 0.5})

        with pytest.raises(TrialStateError):
            history.transition(0, TrialState.pending)

    def test_an_invalid_new_record_is_refused_and_the_trial_stays_pending(self) -> None:
        history = History()
        history.add({"x": 0.5})

        with pytest.raises(ValueError, match="reason"):
            history.transition(0, TrialState.failed, reason=" ")
        with pytest.raises(ValueError, match="observation"):
            history.transition(0, TrialState.completed)

        assert history.get(0).state is TrialState.pending

    def test_an_unknown_id_is_refused(self) -> None:
        history = History()
        history.add({"x": 0.5})

        with pytest.raises(TrialStateError, match="no trial with the id 7"):
            history.transition(7, TrialState.abandoned)


class TestLookingUpATrial:
    def test_it_gives_the_trial_in_its_current_state(self) -> None:
        history = History()
        history.add({"x": 0.5})
        assert history.get(0).state is TrialState.pending

        history.transition(0, TrialState.abandoned)

        assert history.get(0).state is TrialState.abandoned

    @pytest.mark.parametrize("integer", [np.int64, np.int32, np.uint8])
    def test_an_integer_of_numpy_names_the_same_trial(self, integer: type) -> None:
        history = History()
        history.add({"x": 0.25})
        second = history.add({"x": 0.75})

        assert history.get(integer(1)) is second
        moved = history.transition(integer(1), TrialState.abandoned)

        assert type(moved.id) is int
        assert moved.id == 1
        assert history.get(1) is moved

    @pytest.mark.parametrize(
        "bad",
        [
            np.bool_(False),
            np.float64(0.0),
            np.int64(1),
            np.int64(-1),
            np.array(0),
            np.array([0]),
        ],
        ids=["bool", "float", "too large", "negative", "0-d array", "array"],
    )
    def test_what_numpy_does_not_call_an_integer_in_range_names_no_trial(
        self, bad: object
    ) -> None:
        history = History()
        history.add({"x": 0.5})

        with pytest.raises(TrialStateError, match="no trial with the id"):
            history.get(bad)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad", [-1, 1, 99, True, 0.0, "0", None])
    def test_an_id_that_names_no_trial_is_refused_with_the_ids_there_are(
        self, bad: object
    ) -> None:
        history = History()
        history.add({"x": 0.5})

        with pytest.raises(TrialStateError, match="ids 0 to 0") as raised:
            history.get(bad)  # type: ignore[arg-type]

        assert raised.value.field_path == "id"

    @pytest.mark.parametrize("bad", [True, False])
    def test_a_boolean_is_not_an_id_even_though_it_equals_one(self, bad: bool) -> None:
        # `True == 1` and `False == 0` and both name a trial here: only the type refuses them.
        history = History()
        history.add({"x": 0.1})
        history.add({"x": 0.2})

        with pytest.raises(TrialStateError):
            history.get(bad)

    def test_the_message_of_an_empty_history_says_there_is_no_trial_yet(self) -> None:
        with pytest.raises(TrialStateError, match="no trial yet"):
            History().get(0)


class TestTheVersion:
    def test_it_grows_by_one_when_a_trial_is_added(self) -> None:
        history = History()

        versions = []
        for value in range(4):
            history.add({"x": value / 10})
            versions.append(history.version)

        assert versions == [1, 2, 3, 4]

    def test_it_grows_by_one_when_a_trial_moves(self) -> None:
        history = History()
        history.add({"x": 0.1})
        history.add({"x": 0.2})
        history.add({"x": 0.3})
        before = history.version

        history.transition(0, TrialState.completed, observation=observed())
        assert history.version == before + 1
        history.transition(1, TrialState.failed, reason="r")
        assert history.version == before + 2
        history.transition(2, TrialState.abandoned)
        assert history.version == before + 3

    def test_a_trial_made_in_a_terminal_state_counts_as_one_change(self) -> None:
        history = History()

        history.add({"x": 0.1}, state=TrialState.completed, observation=observed())

        assert history.version == 1

    def test_nothing_that_only_reads_changes_it(self) -> None:
        history = History()
        history.add({"x": 0.1})
        history.add({"x": 0.2})
        version = history.version

        history.trials()
        history.get(0)
        history.get(1)
        len(history)
        _ = history.version

        assert history.version == version

    def test_a_refused_change_leaves_it_as_it_was(self) -> None:
        history = History()
        history.add({"x": 0.1})
        history.transition(0, TrialState.abandoned)
        version = history.version

        with pytest.raises(TrialStateError):
            history.transition(0, TrialState.completed, observation=observed())
        with pytest.raises(TrialStateError):
            history.transition(5, TrialState.abandoned)
        with pytest.raises(TrialStateError):
            history.get(5)
        with pytest.raises(ValueError, match="observation"):
            history.add({"x": 0.2}, state=TrialState.completed)

        assert history.version == version

    def test_two_readings_with_one_version_show_the_same_trials(self) -> None:
        history = History()
        history.add({"x": 0.1})
        first = history.trials()
        history.get(0)
        second = history.trials()

        assert history.version == 1
        assert first == second

    def test_two_histories_have_versions_of_their_own(self) -> None:
        first, second = History(), History()
        first.add({"x": 0.1})

        assert (first.version, second.version) == (1, 0)


class TestAppendOnly:
    def test_what_was_handed_out_is_never_rewritten(self) -> None:
        history = History()
        history.add({"x": 0.1})
        history.add({"x": 0.2})
        taken = history.trials()

        history.transition(0, TrialState.completed, observation=observed())
        history.add({"x": 0.3})

        assert [trial.state for trial in taken] == [TrialState.pending, TrialState.pending]
        assert len(taken) == 2

    def test_the_copy_does_not_follow_the_history(self) -> None:
        history = History()
        taken = history.trials()

        history.add({"x": 0.1})

        assert taken == ()
        assert len(history.trials()) == 1

    def test_the_list_only_grows_and_keeps_its_order_through_any_sequence_of_changes(
        self,
    ) -> None:
        history = History()
        lengths = []
        for index in range(8):
            history.add({"x": index / 10})
            if index % 3 == 0:
                history.transition(index, TrialState.abandoned)
            lengths.append(len(history))

        assert lengths == sorted(lengths)
        assert [trial.id for trial in history.trials()] == list(range(8))
        assert [dict(trial.parameters)["x"] for trial in history.trials()] == [
            index / 10 for index in range(8)
        ]
