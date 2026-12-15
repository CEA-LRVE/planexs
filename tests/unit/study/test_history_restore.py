"""Unit tests for `History.restore` (roadmap task P8-07, spec 5.11; ADR-0014 decision 3).

What is tested: a history rebuilt from the trials and the version of another is that history,
and goes on from there (the next trial has the next id and the next change the next version);
it holds a list of its own; the ids must be the positions of the trials; and the version must
be one that a history of these trials can have, at both ends of its range.
"""

from __future__ import annotations

import pytest

from planexs.core.ConfigError import ConfigError
from planexs.domain.Observation import Observation
from planexs.domain.Outcome import Outcome
from planexs.domain.TrialState import TrialState
from planexs.study.History import History

OUTCOMES = [Outcome(name="y", type="continuous")]


def observed(value: float = 1.0) -> Observation:
    """An observation of the one outcome."""
    return Observation.create(OUTCOMES, {"y": value})


def livedIn() -> History:
    """A history in which every state of a trial has happened.

    Trial 0 was added and told (two changes), trial 1 added and failed (two), trial 2 added and
    abandoned (two), trial 3 attached as completed (one) and trial 4 is pending (one): the
    version is 8.
    """
    history = History()
    history.add({"x": 0.1})
    history.transition(0, TrialState.completed, observation=observed(1.0))
    history.add({"x": 0.2})
    history.transition(1, TrialState.failed, reason="broke")
    history.add({"x": 0.3})
    history.transition(2, TrialState.abandoned)
    history.add({"x": 0.4}, state=TrialState.completed, observation=observed(2.0))
    history.add({"x": 0.5})
    return history


class TestARestoredHistory:
    """It is the history it was made from."""

    def test_it_holds_the_same_trials_and_the_same_version(self) -> None:
        original = livedIn()
        assert original.version == 8
        restored = History.restore(original.trials(), original.version)
        assert restored.trials() == original.trials()
        assert restored.version == 8
        assert len(restored) == 5

    def test_every_trial_can_be_looked_up_by_its_id(self) -> None:
        original = livedIn()
        restored = History.restore(original.trials(), original.version)
        assert [restored.get(i) for i in range(5)] == list(original.trials())

    def test_an_empty_history_is_restored_at_version_zero(self) -> None:
        restored = History.restore([], 0)
        assert restored.trials() == ()
        assert restored.version == 0
        assert restored.add({"x": 0.5}).id == 0

    def test_the_next_trial_has_the_next_id_and_raises_the_version(self) -> None:
        original = livedIn()
        restored = History.restore(original.trials(), original.version)
        assert restored.add({"x": 0.9}).id == 5
        assert restored.version == 9

    def test_a_pending_trial_can_still_be_moved_and_raises_the_version(self) -> None:
        original = livedIn()
        restored = History.restore(original.trials(), original.version)
        moved = restored.transition(4, TrialState.completed, observation=observed(3.0))
        assert moved.state is TrialState.completed
        assert restored.version == 9
        assert restored.get(4) == moved

    def test_a_settled_trial_stays_settled(self) -> None:
        from planexs.core.TrialStateError import TrialStateError

        original = livedIn()
        restored = History.restore(original.trials(), original.version)
        with pytest.raises(TrialStateError):
            restored.transition(0, TrialState.abandoned)

    def test_it_holds_a_list_of_its_own(self) -> None:
        trials = list(livedIn().trials())
        restored = History.restore(trials, 8)
        trials.clear()
        assert len(restored) == 5

    def test_the_original_is_not_changed_by_the_restored_one(self) -> None:
        original = livedIn()
        restored = History.restore(original.trials(), original.version)
        restored.add({"x": 0.9})
        assert len(original) == 5
        assert original.version == 8


class TestTheIds:
    """An id is the position of its trial."""

    def test_ids_that_start_above_zero_are_refused(self) -> None:
        trials = livedIn().trials()[1:]
        with pytest.raises(ConfigError) as caught:
            History.restore(trials, 8)
        assert caught.value.field_path == "trials"
        assert "position 0 has the id 1" in str(caught.value)

    def test_ids_with_a_gap_are_refused(self) -> None:
        trials = livedIn().trials()
        with pytest.raises(ConfigError, match="position 2 has the id 3"):
            History.restore([*trials[:2], *trials[3:]], 8)

    def test_trials_out_of_order_are_refused(self) -> None:
        trials = livedIn().trials()
        with pytest.raises(ConfigError, match="position 0 has the id 1"):
            History.restore([trials[1], trials[0], *trials[2:]], 8)


class TestTheVersion:
    """The version is one that a history of these trials can have."""

    def test_the_lowest_version_is_the_number_of_trials(self) -> None:
        # Every trial was added and none was moved: the case of a study that attached trials
        # all of them completed, or of one that has only asked.
        assert History.restore(livedIn().trials(), 5).version == 5

    def test_the_highest_version_is_the_trials_plus_those_that_are_not_pending(self) -> None:
        # Four of the five trials are not pending.
        assert History.restore(livedIn().trials(), 9).version == 9

    def test_a_version_below_the_number_of_trials_is_refused(self) -> None:
        with pytest.raises(ConfigError) as caught:
            History.restore(livedIn().trials(), 4)
        assert caught.value.field_path == "history_version"
        assert "between 5 and 9" in str(caught.value)

    def test_a_version_above_the_range_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="between 5 and 9"):
            History.restore(livedIn().trials(), 10)

    def test_a_history_of_pending_trials_has_one_version_for_each(self) -> None:
        history = History()
        history.add({"x": 0.1})
        history.add({"x": 0.2})
        assert History.restore(history.trials(), 2).version == 2
        with pytest.raises(ConfigError, match="between 2 and 2"):
            History.restore(history.trials(), 3)

    def test_a_negative_version_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="history_version"):
            History.restore([], -1)

    @pytest.mark.parametrize("bad", [True, 5.0, "5", None])
    def test_a_version_that_is_not_an_integer_is_refused(self, bad: object) -> None:
        with pytest.raises(ConfigError, match="history_version"):
            History.restore(livedIn().trials(), bad)  # type: ignore[arg-type]

    def test_a_boolean_is_not_a_version_even_when_it_equals_one_that_fits(self) -> None:
        # `True` is 1 and `False` is 0 in Python, and a history of one pending trial has the
        # version 1 and an empty one the version 0: the booleans fit the range and are still
        # not versions.
        one = History()
        one.add({"x": 0.1})
        with pytest.raises(ConfigError, match="history_version"):
            History.restore(one.trials(), True)
        with pytest.raises(ConfigError, match="history_version"):
            History.restore([], False)
