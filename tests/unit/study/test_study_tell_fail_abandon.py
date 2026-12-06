"""Unit tests for `Study.tell`, `Study.fail` and `Study.abandon` (roadmap task P6-11,
specification 5.4, FR23; ADR-0012).

What is tested: what each operation records and returns; that an observation is checked against
the outcomes of the problem; every illegal move the three operations can ask for, and unknown
ids; that a refused call changes nothing; and what the policy is told, in which order.

A study cannot make a pending trial yet (ask is task P6-10), so `pendingTrials` adds them to
the history of the study through its private attribute. Everything else goes through the study.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from study_fakes import composed, continuous, maximize, problemOf

from planexs.core.ConfigError import ConfigError
from planexs.core.PlanexsError import PlanexsError
from planexs.core.TrialStateError import TrialStateError
from planexs.domain.Observation import Observation
from planexs.domain.ObservationError import ObservationError
from planexs.domain.Outcome import Outcome
from planexs.domain.outcome_kinds.OutcomeValueError import OutcomeValueError
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.study.Study import Study

RANDOM = {"type": "random_policy_v1", "design": {"type": "sobol_v1", "n_points": 4}}

REASON = "the furnace tripped"

Operation = Callable[[Study, Any], Trial]

#: The three operations, each with a payload that is valid for a problem with one outcome `y`.
OPERATIONS: dict[str, Operation] = {
    "tell": lambda study, trial_id: study.tell(trial_id, {"y": 0.5}),
    "fail": lambda study, trial_id: study.fail(trial_id, REASON),
    "abandon": lambda study, trial_id: study.abandon(trial_id),
}

#: The same, each with a payload that is wrong as well (abandon takes none).
BAD_OPERATIONS: dict[str, Operation] = {
    "tell": lambda study, trial_id: study.tell(trial_id, {"nonsense": math.nan}),
    "fail": lambda study, trial_id: study.fail(trial_id, "   "),
    "abandon": lambda study, trial_id: study.abandon(trial_id),
}

TARGETS = {
    "tell": TrialState.completed,
    "fail": TrialState.failed,
    "abandon": TrialState.abandoned,
}


def pendingTrials(study: Study, count: int = 1) -> list[Trial]:
    """Adds pending trials to a study, as an ask will (task P6-10)."""
    return [study._history.add({"x": (index + 1) / (count + 1)}) for index in range(count)]


def studyWith(count: int = 1, problem: Problem | None = None) -> Study:
    """A study with `count` pending trials, whose ids are 0 to `count - 1`."""
    study = Study(problem or problemOf(), maximize(), policy=RANDOM, seed=1)
    pendingTrials(study, count)
    return study


def listen(study: Study, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Records every notification of the policy of a study, with what the study showed at the
    moment of it.
    """
    heard: list[dict[str, Any]] = []

    def trialChanged(trial: Trial, previous_state: TrialState | None) -> None:
        heard.append(
            {
                "trial": trial,
                "previous": previous_state,
                "version": study.history_version,
                "in_study": study.trials()[trial.id],
            }
        )

    monkeypatch.setattr(study.policy, "trialChanged", trialChanged)
    return heard


def snapshot(study: Study) -> tuple[int, tuple[Trial, ...]]:
    """What a refused call must leave as it was."""
    return study.history_version, study.trials()


class TestTell:
    def test_it_completes_the_trial_with_the_observation(self) -> None:
        study = studyWith()

        told = study.tell(0, {"y": 3})

        assert told.state is TrialState.completed
        assert told.observation == Observation(values={"y": 3.0})
        assert told.reason is None
        assert study.trials() == (told,)

    def test_the_trial_keeps_its_id_parameters_and_metadata(self) -> None:
        study = studyWith(0)
        before = study._history.add({"x": 0.25}, metadata={"phase": "design"})

        told = study.tell(before.id, {"y": 1.0})

        assert (told.id, told.parameters, told.metadata) == (
            before.id,
            before.parameters,
            before.metadata,
        )

    def test_it_raises_the_version_by_one(self) -> None:
        study = studyWith()
        before = study.history_version

        study.tell(0, {"y": 1.0})

        assert study.history_version == before + 1

    def test_the_known_noise_is_stored_and_the_unknown_left_out(self) -> None:
        study = studyWith(problem=problemOf(*continuous("y", "z")))

        told = study.tell(0, {"y": 1.0, "z": 2.0}, noise_std={"y": 0.1})

        assert told.observation == Observation(
            values={"y": 1.0, "z": 2.0}, noise_std={"y": 0.1}
        )

    @pytest.mark.parametrize(("label", "stored"), [(True, 1.0), (False, 0.0), (1, 1.0)])
    def test_a_value_is_stored_as_the_kind_of_its_outcome_returns_it(
        self, label: object, stored: float
    ) -> None:
        study = studyWith(
            problem=problemOf(*continuous("y"), Outcome(name="phase", type="binary"))
        )

        told = study.tell(0, {"y": 1.0, "phase": label})

        assert told.observation is not None
        assert told.observation.values["phase"] == stored

    def test_pending_trials_can_be_told_in_any_order_and_the_others_stay_pending(
        self,
    ) -> None:
        study = studyWith(3)

        study.tell(2, {"y": 2.0})
        study.tell(0, {"y": 0.0})

        assert [trial.state for trial in study.trials()] == [
            TrialState.completed,
            TrialState.pending,
            TrialState.completed,
        ]
        assert study.trials()[2].observation == Observation(values={"y": 2.0})

    def test_a_tuple_given_out_earlier_still_shows_the_trial_pending(self) -> None:
        study = studyWith()
        before = study.trials()

        study.tell(0, {"y": 1.0})

        assert before[0].state is TrialState.pending

    def test_the_caller_who_changes_the_values_afterwards_does_not_change_the_trial(
        self,
    ) -> None:
        study = studyWith()
        values = {"y": 1.0}
        noise = {"y": 0.5}

        study.tell(0, values, noise_std=noise)
        values["y"] = noise["y"] = 9.0

        assert study.trials()[0].observation == Observation(
            values={"y": 1.0}, noise_std={"y": 0.5}
        )


class TestTellChecksTheObservationAgainstTheOutcomes:
    @pytest.mark.parametrize(
        ("values", "noise_std", "error", "match"),
        [
            pytest.param(
                {"y": 1.0}, None, ObservationError, "no value for 'phase'", id="missing"
            ),
            pytest.param(
                {"y": 1.0, "phase": 1, "z": 2.0},
                None,
                ObservationError,
                "'z', which is no outcome",
                id="unknown name",
            ),
            pytest.param(
                {"y": math.nan, "phase": 1}, None, OutcomeValueError, "finite", id="nan"
            ),
            pytest.param(
                {"y": math.inf, "phase": 1}, None, OutcomeValueError, "finite", id="inf"
            ),
            pytest.param({"y": "1", "phase": 1}, None, OutcomeValueError, "'y'", id="text"),
            pytest.param(
                {"y": 1.0, "phase": 2}, None, OutcomeValueError, "phase", id="bad label"
            ),
            pytest.param(
                {"y": 1.0, "phase": 1},
                {"y": -0.1},
                ObservationError,
                "negative",
                id="negative noise",
            ),
            pytest.param(
                {"y": 1.0, "phase": 1},
                {"y": math.nan},
                ObservationError,
                "not finite",
                id="nan noise",
            ),
            pytest.param(
                {"y": 1.0, "phase": 1},
                {"z": 0.1},
                ObservationError,
                "no outcome",
                id="noise of an unknown name",
            ),
            pytest.param(
                {"y": 1.0, "phase": 1},
                {"phase": 0.1},
                ObservationError,
                "has none",
                id="noise of a label",
            ),
        ],
    )
    def test_a_bad_observation_is_refused_and_the_trial_stays_pending(
        self,
        values: dict[str, Any],
        noise_std: dict[str, Any] | None,
        error: type[PlanexsError],
        match: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        study = studyWith(
            problem=problemOf(*continuous("y"), Outcome(name="phase", type="binary"))
        )
        heard = listen(study, monkeypatch)
        before = snapshot(study)

        with pytest.raises(error, match=match):
            study.tell(0, values, noise_std=noise_std)

        assert snapshot(study) == before
        assert heard == []
        assert study.tell(0, {"y": 1.0, "phase": 0}).state is TrialState.completed

    @pytest.mark.parametrize(
        "values",
        [0.5, None, [0.5], "y", Observation(values={"y": 0.5})],
        ids=["number", "none", "list", "text", "observation"],
    )
    def test_values_that_are_not_a_mapping_are_refused(self, values: Any) -> None:
        study = studyWith()
        before = snapshot(study)

        with pytest.raises(ObservationError, match="mapping") as raised:
            study.tell(0, values)

        assert raised.value.field_path == "values"
        assert snapshot(study) == before

    @pytest.mark.parametrize("noise_std", [0.1, 0, [], "", [("y", 0.1)]])
    def test_noise_that_is_not_a_mapping_is_refused_and_never_dropped(
        self, noise_std: Any
    ) -> None:
        study = studyWith()
        before = snapshot(study)

        with pytest.raises(ObservationError, match="mapping") as raised:
            study.tell(0, {"y": 1.0}, noise_std=noise_std)

        assert raised.value.field_path == "noise_std"
        assert snapshot(study) == before


class TestFail:
    def test_it_records_the_reason_as_written(self) -> None:
        study = studyWith()

        failed = study.fail(0, f"  {REASON}\n")

        assert failed.state is TrialState.failed
        assert failed.reason == f"  {REASON}\n"
        assert failed.observation is None
        assert study.trials() == (failed,)

    def test_it_raises_the_version_by_one(self) -> None:
        study = studyWith()
        before = study.history_version

        study.fail(0, REASON)

        assert study.history_version == before + 1

    def test_the_other_trials_stay_pending(self) -> None:
        study = studyWith(2)

        study.fail(1, REASON)

        assert [trial.state for trial in study.trials()] == [
            TrialState.pending,
            TrialState.failed,
        ]

    @pytest.mark.parametrize("bad", ["", "  ", "\n\t", None, 3, b"tripped", ["tripped"]])
    def test_a_reason_that_is_blank_or_not_a_string_is_refused(
        self, bad: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = studyWith()
        heard = listen(study, monkeypatch)
        before = snapshot(study)

        with pytest.raises(ConfigError, match="reason") as raised:
            study.fail(0, bad)

        assert raised.value.field_path == "reason"
        assert snapshot(study) == before
        assert heard == []


class TestAbandon:
    def test_it_withdraws_the_trial_and_keeps_it_in_the_history(self) -> None:
        study = studyWith()

        abandoned = study.abandon(0)

        assert abandoned.state is TrialState.abandoned
        assert abandoned.observation is None
        assert abandoned.reason is None
        assert study.trials() == (abandoned,)

    def test_it_raises_the_version_by_one(self) -> None:
        study = studyWith()
        before = study.history_version

        study.abandon(0)

        assert study.history_version == before + 1

    def test_the_other_trials_stay_pending(self) -> None:
        study = studyWith(2)

        study.abandon(0)

        assert [trial.state for trial in study.trials()] == [
            TrialState.abandoned,
            TrialState.pending,
        ]


class TestTheTrialThatIsNamed:
    @pytest.mark.parametrize("operation", list(OPERATIONS))
    def test_it_alone_is_moved_and_its_new_record_is_returned(self, operation: str) -> None:
        study = studyWith(3)
        before = study.trials()

        moved = OPERATIONS[operation](study, 1)

        assert (moved.id, moved.state) == (1, TARGETS[operation])
        assert study.trials() == (before[0], moved, before[2])

    @pytest.mark.parametrize("operation", list(OPERATIONS))
    def test_a_numpy_integer_names_it_too(self, operation: str) -> None:
        study = studyWith(3)

        moved = OPERATIONS[operation](study, np.int64(1))

        assert (moved.id, moved.state) == (1, TARGETS[operation])
        assert study.trials()[1] is moved


class TestIllegalMoves:
    @pytest.mark.parametrize("second", list(OPERATIONS))
    @pytest.mark.parametrize("first", list(OPERATIONS))
    def test_no_operation_moves_a_trial_that_has_ended(
        self, first: str, second: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = studyWith()
        OPERATIONS[first](study, 0)
        heard = listen(study, monkeypatch)
        before = snapshot(study)

        with pytest.raises(TrialStateError) as raised:
            OPERATIONS[second](study, 0)

        message = raised.value.message
        assert (
            f"is {TARGETS[first].value} and cannot become {TARGETS[second].value}" in message
        )
        assert snapshot(study) == before
        assert heard == []

    @pytest.mark.parametrize("second", list(BAD_OPERATIONS))
    @pytest.mark.parametrize("first", list(OPERATIONS))
    def test_the_move_is_reported_as_illegal_whatever_else_is_wrong(
        self, first: str, second: str
    ) -> None:
        study = studyWith()
        OPERATIONS[first](study, 0)
        before = snapshot(study)

        with pytest.raises(TrialStateError):
            BAD_OPERATIONS[second](study, 0)

        assert snapshot(study) == before

    @pytest.mark.parametrize("bad_id", [-1, 1, 99, True, False, 0.0, "0", None])
    @pytest.mark.parametrize("operation", list(OPERATIONS))
    def test_an_unknown_id_is_refused(
        self, operation: str, bad_id: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = studyWith()
        heard = listen(study, monkeypatch)
        before = snapshot(study)

        with pytest.raises(TrialStateError, match="no trial with the id"):
            OPERATIONS[operation](study, bad_id)

        assert snapshot(study) == before
        assert heard == []

    @pytest.mark.parametrize("operation", list(BAD_OPERATIONS))
    def test_an_unknown_id_is_reported_whatever_else_is_wrong(self, operation: str) -> None:
        with pytest.raises(TrialStateError, match="no trial with the id"):
            BAD_OPERATIONS[operation](studyWith(), 5)

    @pytest.mark.parametrize("operation", list(OPERATIONS))
    def test_a_study_with_no_trial_knows_no_id(self, operation: str) -> None:
        study = studyWith(0)

        with pytest.raises(TrialStateError, match="no trial yet"):
            OPERATIONS[operation](study, 0)

        assert snapshot(study) == (0, ())


class TestThePolicyIsTold:
    @pytest.mark.parametrize("operation", list(OPERATIONS))
    def test_once_with_the_new_record_and_the_state_it_left(
        self, operation: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = studyWith()
        heard = listen(study, monkeypatch)

        moved = OPERATIONS[operation](study, 0)

        (call,) = heard
        assert call["trial"] is moved
        assert call["trial"].state is TARGETS[operation]
        assert call["previous"] is TrialState.pending

    @pytest.mark.parametrize("operation", list(OPERATIONS))
    def test_after_the_history_holds_the_change(
        self, operation: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = studyWith()
        heard = listen(study, monkeypatch)
        before = study.history_version

        moved = OPERATIONS[operation](study, 0)

        (call,) = heard
        assert call["version"] == before + 1
        assert call["in_study"] is moved

    def test_of_every_change_in_the_order_the_changes_are_made(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = studyWith(4)
        heard = listen(study, monkeypatch)
        before = study.history_version

        study.abandon(2)
        study.tell(3, {"y": 1.0})
        with pytest.raises(TrialStateError):
            study.fail(2, REASON)
        study.fail(0, REASON)
        study.tell(1, {"y": 2.0})

        assert [(call["trial"].id, call["trial"].state) for call in heard] == [
            (2, TrialState.abandoned),
            (3, TrialState.completed),
            (0, TrialState.failed),
            (1, TrialState.completed),
        ]
        assert [call["version"] for call in heard] == [before + step for step in range(1, 5)]

    def test_and_if_it_raises_the_change_stays_recorded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = studyWith()
        before = study.history_version

        def trialChanged(trial: Trial, previous_state: TrialState | None) -> None:
            raise RuntimeError("the client is gone")

        monkeypatch.setattr(study.policy, "trialChanged", trialChanged)

        with pytest.raises(RuntimeError, match="the client is gone"):
            study.tell(0, {"y": 1.0})

        assert study.trials()[0].state is TrialState.completed
        assert study.history_version == before + 1


class TestWithTheBuiltInPolicies:
    @pytest.mark.parametrize(
        "policy", [None, composed(), RANDOM], ids=["recipe", "composed", "random"]
    )
    def test_the_three_operations_work_with_the_notification_they_inherit(
        self, policy: dict[str, Any] | None
    ) -> None:
        study = Study(problemOf(), maximize(), policy=policy)
        pendingTrials(study, 3)

        study.tell(0, {"y": 1.0})
        study.fail(1, REASON)
        study.abandon(2)

        assert [trial.state for trial in study.trials()] == [
            TrialState.completed,
            TrialState.failed,
            TrialState.abandoned,
        ]
        assert study.history_version == 6
