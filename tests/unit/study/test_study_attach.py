"""Unit tests for `Study.attach` and `Study.findPending` (roadmap task P6-12, specification
5.2, 5.4, FR3; ADR-0012).

What is tested: data gathered outside the study enters as a new completed or failed trial;
the parameterization is checked against the problem, with the tolerances of the study, and the
observation against the outcomes; a refused call changes nothing and uses no id; replicates
are trials of their own; the lookup of a pending trial by its exact parameters; and what the
policy is told.

A pending trial with chosen parameters is made with `Study.ask` (roadmap task P6-10):
`pending` has the policy of the study suggest exactly those parameters, and the study checks
them, records them and tells the policy as it does for any ask. Nothing here reaches into the
history.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from study_fakes import composed, maximize, problemOf

from planexs import (
    Boolean,
    Categorical,
    Derived,
    Fixed,
    Integer,
    LinearConstraint,
    Real,
    SearchSpace,
)
from planexs.core.ConfigError import ConfigError
from planexs.core.PlanexsError import PlanexsError
from planexs.core.TrialStateError import TrialStateError
from planexs.domain.Observation import Observation
from planexs.domain.ObservationError import ObservationError
from planexs.domain.Outcome import Outcome
from planexs.domain.outcome_kinds.OutcomeValueError import OutcomeValueError
from planexs.domain.ParameterizationError import ParameterizationError
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.policies.Suggestion import Suggestion
from planexs.study.Study import Study

RANDOM = {"type": "random_policy_v1", "design": {"type": "sobol_v1", "n_points": 4}}

REASON = "the furnace tripped"

#: A legal parameterization of `mixedProblem`: the branch of `tree`, without the derived value.
LEGAL: dict[str, Any] = {
    "x": 0.2,
    "y": 0.3,
    "ratio": 0.3,
    "cycles": 2,
    "stirred": True,
    "model": "tree",
    "depth": 4,
    "scale": 3,
}

MEASURED: dict[str, Any] = {"yield": 0.5, "phase": 1}


def mixedProblem() -> Problem:
    """Range, stepped, integer, boolean, conditional, fixed and derived parameters with one
    constraint, and a continuous and a binary outcome."""
    return Problem(
        search_space=SearchSpace(
            [
                Real("x", 0.0, 1.0),
                Real("y", 0.0, 1.0),
                Real("ratio", 0.0, 1.0, step_size=0.1),
                Integer("cycles", 1, 10),
                Boolean("stirred"),
                Categorical(
                    "model", ["linear", "tree"], dependent_parameters={"tree": ["depth"]}
                ),
                Integer("depth", 1, 8),
                Fixed("scale", 3),
                Derived("total", "x + y", "float"),
            ],
            [LinearConstraint({"x": 1.0, "y": 1.0}, bound=1.0, comparator="<=")],
        ),
        outcomes=[
            Outcome(name="yield", type="continuous"),
            Outcome(name="phase", type="binary"),
        ],
    )


def mixedStudy(**settings: Any) -> Study:
    """A study of the mixed problem with random search."""
    return Study(mixedProblem(), maximize("yield"), policy=RANDOM, seed=1, **settings)


def changed(**changes: Any) -> dict[str, Any]:
    """The legal parameterization with some values replaced or added."""
    return {**LEGAL, **changes}


def without(name: str) -> dict[str, Any]:
    """The legal parameterization without one parameter."""
    return {key: value for key, value in LEGAL.items() if key != name}


def pending(study: Study, parameters: dict[str, Any]) -> Trial:
    """Makes a pending trial with exactly these parameters, with a real ask.

    The policy of this one study is made to suggest them (the replacement is on the instance,
    so it reaches no other study): the study then does with them what it does with any ask.
    """
    study.policy.suggest = lambda view, n: [  # type: ignore[method-assign]
        Suggestion(parameters=parameters)
    ]
    (trial,) = study.ask(1)
    return trial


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


def assertRefused(
    study: Study,
    monkeypatch: pytest.MonkeyPatch,
    error: type[PlanexsError],
    *args: Any,
    **kwargs: Any,
) -> PlanexsError:
    """Checks that an attach is refused, that nothing changed, that the policy heard nothing
    and that no id was used.

    Returns:
        The error, for further checks.
    """
    heard = listen(study, monkeypatch)
    before = (study.history_version, study.trials())

    with pytest.raises(error) as raised:
        study.attach(*args, **kwargs)

    assert (study.history_version, study.trials()) == before
    assert heard == []
    assert study.attach(LEGAL, MEASURED).id == len(before[1])
    return raised.value


class TestAttachingAMeasurement:
    def test_it_enters_as_a_new_completed_trial(self) -> None:
        study = mixedStudy()

        trial = study.attach(LEGAL, MEASURED)

        assert trial.id == 0
        assert trial.state is TrialState.completed
        assert trial.parameters == LEGAL
        assert trial.observation == Observation(values={"yield": 0.5, "phase": 1.0})
        assert trial.reason is None
        assert trial.metadata == {}
        assert study.trials() == (trial,)
        assert study.history_version == 1

    def test_the_known_noise_is_stored(self) -> None:
        trial = mixedStudy().attach(LEGAL, MEASURED, noise_std={"yield": 0.1})

        assert trial.observation is not None
        assert trial.observation.noise_std == {"yield": 0.1}

    def test_a_label_is_stored_as_its_kind_returns_it(self) -> None:
        trial = mixedStudy().attach(LEGAL, {"yield": 2, "phase": False})

        assert trial.observation is not None
        assert trial.observation.values == {"yield": 2.0, "phase": 0.0}

    def test_the_ids_go_on_from_the_trials_there_are_and_they_stay_as_they_were(
        self,
    ) -> None:
        study = mixedStudy()
        waiting = pending(study, LEGAL)

        trial = study.attach(changed(x=0.1), MEASURED)

        assert trial.id == 1
        assert study.trials() == (waiting, trial)

    def test_it_has_ended_and_cannot_be_reported_again(self) -> None:
        study = mixedStudy()
        trial = study.attach(LEGAL, MEASURED)

        with pytest.raises(TrialStateError):
            study.tell(trial.id, MEASURED)

    def test_changing_the_dictionaries_afterwards_does_not_change_the_trial(self) -> None:
        study = mixedStudy()
        parameters, values = dict(LEGAL), dict(MEASURED)

        study.attach(parameters, values)
        parameters["x"] = 0.9
        values["yield"] = 99.0

        (trial,) = study.trials()
        assert trial.parameters == LEGAL
        assert trial.observation == Observation(values={"yield": 0.5, "phase": 1.0})

    def test_the_parameters_of_a_branch_that_is_off_are_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assertRefused(
            mixedStudy(),
            monkeypatch,
            ParameterizationError,
            changed(model="linear"),
            MEASURED,
        )

    @pytest.mark.parametrize(
        "parameters",
        [
            pytest.param(without("depth") | {"model": "linear"}, id="branch off"),
            pytest.param(changed(total=0.5), id="derived given"),
            pytest.param(changed(x=1, y=0, cycles=2.0), id="whole numbers"),
            pytest.param(changed(x=np.float64(0.2)), id="a numpy float"),
        ],
    )
    def test_every_legal_form_of_a_parameterization_is_accepted_and_stored_as_given(
        self, parameters: dict[str, Any]
    ) -> None:
        trial = mixedStudy().attach(parameters, MEASURED)

        assert trial.parameters == parameters

    def test_a_derived_value_that_is_left_out_is_not_filled_in(self) -> None:
        trial = mixedStudy().attach(LEGAL, MEASURED)

        assert "total" not in trial.parameters


class TestAttachingAFailure:
    def test_it_enters_as_a_new_failed_trial_with_the_reason_as_written(self) -> None:
        study = mixedStudy()

        trial = study.attach(LEGAL, reason=f"  {REASON}\n")

        assert trial.state is TrialState.failed
        assert trial.reason == f"  {REASON}\n"
        assert trial.observation is None
        assert trial.parameters == LEGAL
        assert study.trials() == (trial,)
        assert study.history_version == 1


class TestInvalidData:
    @pytest.mark.parametrize(
        "report", [{"values": MEASURED}, {"reason": REASON}], ids=["measured", "failed"]
    )
    @pytest.mark.parametrize(
        ("parameters", "match"),
        [
            pytest.param(changed(z=1.0), "'z' is not a parameter", id="unknown name"),
            pytest.param(without("cycles"), "'cycles' has no value", id="missing"),
            pytest.param(without("depth"), "'depth' has no value", id="missing in branch"),
            pytest.param(changed(x=1.5), "outside the bounds", id="out of bounds"),
            pytest.param(changed(x=math.nan), "finite", id="nan"),
            pytest.param(changed(x="0.2"), "'x'", id="text for a number"),
            pytest.param(changed(cycles=2.5), "whole number", id="not whole"),
            pytest.param(changed(cycles=np.int64(2)), "'cycles'", id="a numpy integer"),
            pytest.param(changed(ratio=0.35), "grid", id="off the grid"),
            pytest.param(changed(stirred=1), "'stirred'", id="1 for a boolean"),
            pytest.param(changed(model="forest"), "not one of its values", id="no level"),
            pytest.param(changed(scale=4), "'scale'", id="not the fixed value"),
            pytest.param(changed(total="much"), "'total'", id="derived of a wrong type"),
            pytest.param(changed(x=0.8, y=0.3), "does not hold", id="constraint"),
            pytest.param({}, "has no value", id="empty"),
            pytest.param([("x", 0.2)], "must be a mapping", id="not a mapping"),
            pytest.param(None, "must be a mapping", id="none"),
        ],
    )
    def test_an_illegal_parameterization_is_refused(
        self,
        parameters: Any,
        match: str,
        report: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        study = mixedStudy()

        error = assertRefused(study, monkeypatch, ParameterizationError, parameters, **report)

        assert match in error.message

    @pytest.mark.parametrize(
        ("values", "noise_std", "error", "match"),
        [
            pytest.param(
                {"yield": 1.0}, None, ObservationError, "no value for 'phase'", id="missing"
            ),
            pytest.param(
                {**MEASURED, "z": 1.0}, None, ObservationError, "no outcome", id="unknown"
            ),
            pytest.param(
                {**MEASURED, "yield": math.nan}, None, OutcomeValueError, "finite", id="nan"
            ),
            pytest.param(
                {**MEASURED, "phase": 2}, None, OutcomeValueError, "phase", id="bad label"
            ),
            pytest.param(0.5, None, ObservationError, "mapping", id="values a number"),
            pytest.param(MEASURED, 0, ObservationError, "mapping", id="noise a number"),
            pytest.param(
                MEASURED, {"yield": -1.0}, ObservationError, "negative", id="negative noise"
            ),
            pytest.param(
                MEASURED, {"phase": 0.1}, ObservationError, "has none", id="noise of a label"
            ),
        ],
    )
    def test_a_bad_observation_is_refused(
        self,
        values: Any,
        noise_std: Any,
        error: type[PlanexsError],
        match: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        raised = assertRefused(
            mixedStudy(), monkeypatch, error, LEGAL, values, noise_std=noise_std
        )

        assert match in raised.message

    @pytest.mark.parametrize("bad", ["", "  ", 3, ["tripped"]])
    def test_a_reason_that_is_blank_or_not_a_string_is_refused(
        self, bad: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raised = assertRefused(mixedStudy(), monkeypatch, ConfigError, LEGAL, reason=bad)

        assert raised.field_path == "reason"

    @pytest.mark.parametrize(
        ("report", "field", "match"),
        [
            pytest.param({}, "values", "got neither", id="neither"),
            pytest.param(
                {"values": MEASURED, "reason": REASON}, "values", "got both", id="both"
            ),
            pytest.param(
                {"noise_std": {"yield": 0.1}}, "values", "got neither", id="noise alone"
            ),
            pytest.param(
                {"reason": REASON, "noise_std": {"yield": 0.1}},
                "noise_std",
                "has none",
                id="noise of a failure",
            ),
        ],
    )
    def test_it_takes_values_or_a_reason_and_noise_only_with_values(
        self,
        report: dict[str, Any],
        field: str,
        match: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        raised = assertRefused(mixedStudy(), monkeypatch, ConfigError, LEGAL, **report)

        assert raised.field_path == field
        assert match in raised.message

    def test_the_shape_of_the_call_is_checked_before_the_parameterization(self) -> None:
        with pytest.raises(ConfigError):
            mixedStudy().attach(changed(z=1.0), MEASURED, reason=REASON)

    def test_the_parameterization_is_checked_before_what_was_reported(self) -> None:
        with pytest.raises(ParameterizationError):
            mixedStudy().attach(changed(z=1.0), {"nonsense": math.nan})
        with pytest.raises(ParameterizationError):
            mixedStudy().attach(changed(z=1.0), reason="  ")


class TestTheTolerancesOfTheStudy:
    @pytest.mark.parametrize(
        ("parameters", "settings"),
        [
            pytest.param(
                changed(x=0.7, y=0.301), {"constraint_tolerance": 0.01}, id="constraint"
            ),
            pytest.param(changed(ratio=0.301), {"grid_tolerance": 0.05}, id="grid"),
        ],
    )
    def test_they_decide_what_attach_and_findPending_accept(
        self, parameters: dict[str, Any], settings: dict[str, float]
    ) -> None:
        strict = mixedStudy()
        loose = mixedStudy(parameterization_check=settings)

        with pytest.raises(ParameterizationError):
            strict.attach(parameters, MEASURED)
        with pytest.raises(ParameterizationError):
            strict.findPending(parameters)

        assert loose.findPending(parameters) is None
        assert loose.attach(parameters, MEASURED).parameters == parameters


class TestReplicates:
    def test_the_same_parameterization_can_be_attached_again_and_again(self) -> None:
        study = mixedStudy()

        first = study.attach(LEGAL, {"yield": 1.0, "phase": 0})
        second = study.attach(LEGAL, {"yield": 2.0, "phase": 1})
        third = study.attach(LEGAL, reason=REASON)

        assert [trial.id for trial in study.trials()] == [0, 1, 2]
        assert study.trials() == (first, second, third)
        assert first.parameters == second.parameters == third.parameters
        assert first.observation != second.observation
        assert study.history_version == 3

    def test_the_very_same_measurement_is_a_trial_of_its_own(self) -> None:
        study = mixedStudy()

        study.attach(LEGAL, MEASURED)
        study.attach(LEGAL, MEASURED)

        assert len(study.trials()) == 2

    def test_the_parameters_of_an_earlier_trial_can_be_given_back(self) -> None:
        study = mixedStudy()
        first = study.attach(LEGAL, MEASURED)

        again = study.attach(first.parameters, MEASURED)

        assert again.parameters == first.parameters

    def test_attaching_the_parameters_of_a_pending_trial_leaves_it_pending(self) -> None:
        study = mixedStudy()
        waiting = pending(study, LEGAL)

        study.attach(LEGAL, MEASURED)

        assert study.trials()[0] is waiting
        assert waiting.state is TrialState.pending
        assert study.findPending(LEGAL) is waiting


class TestFindPending:
    def test_it_gives_the_pending_trial_with_these_parameters(self) -> None:
        study = mixedStudy()
        pending(study, changed(x=0.1))
        wanted = pending(study, LEGAL)

        assert study.findPending(dict(LEGAL)) is wanted

    def test_a_caller_who_lost_the_id_can_report_with_it(self) -> None:
        study = mixedStudy()
        pending(study, LEGAL)

        found = study.findPending(LEGAL)
        assert found is not None
        told = study.tell(found.id, MEASURED)

        assert told.state is TrialState.completed
        assert len(study.trials()) == 1

    def test_the_order_of_the_names_does_not_matter(self) -> None:
        study = mixedStudy()
        wanted = pending(study, LEGAL)

        assert study.findPending(dict(reversed(LEGAL.items()))) is wanted

    def test_equal_numbers_of_other_types_are_equal(self) -> None:
        study = mixedStudy()
        wanted = pending(study, changed(x=1, y=0))

        assert study.findPending(changed(x=1.0, y=np.float64(0.0), cycles=2.0)) is wanted

    @pytest.mark.parametrize(
        "other",
        [
            pytest.param(changed(x=0.2 + 1e-12), id="a number a little off"),
            pytest.param(changed(cycles=3), id="another integer"),
            pytest.param(changed(stirred=False), id="another level"),
            pytest.param(without("depth") | {"model": "linear"}, id="another branch"),
        ],
    )
    def test_nothing_is_found_unless_every_value_is_the_same(
        self, other: dict[str, Any]
    ) -> None:
        study = mixedStudy()
        pending(study, LEGAL)

        assert study.findPending(other) is None

    def test_a_derived_value_that_the_trial_holds_must_be_given(self) -> None:
        study = mixedStudy()
        wanted = pending(study, changed(total=0.5))

        assert study.findPending(LEGAL) is None
        assert study.findPending(changed(total=0.5)) is wanted

    def test_a_derived_value_that_the_trial_does_not_hold_must_be_left_out(self) -> None:
        study = mixedStudy()
        pending(study, LEGAL)

        assert study.findPending(changed(total=0.5)) is None

    @pytest.mark.parametrize("end", ["tell", "fail", "abandon", "attach"])
    def test_a_trial_that_has_ended_is_not_found(self, end: str) -> None:
        study = mixedStudy()
        if end == "attach":
            study.attach(LEGAL, MEASURED)
        else:
            trial = pending(study, LEGAL)
            if end == "tell":
                study.tell(trial.id, MEASURED)
            elif end == "fail":
                study.fail(trial.id, REASON)
            else:
                study.abandon(trial.id)

        assert study.findPending(LEGAL) is None

    def test_of_several_it_gives_the_oldest_and_then_the_next(self) -> None:
        study = mixedStudy()
        first = pending(study, LEGAL)
        second = pending(study, LEGAL)

        assert study.findPending(LEGAL) is first
        study.abandon(first.id)
        assert study.findPending(LEGAL) is second

    def test_a_study_with_no_trial_has_none(self) -> None:
        assert mixedStudy().findPending(LEGAL) is None

    @pytest.mark.parametrize(
        "bad",
        [changed(z=1.0), without("x"), changed(stirred=1), [("x", 0.2)], None],
        ids=["unknown name", "missing", "1 for a boolean", "not a mapping", "none"],
    )
    def test_an_illegal_parameterization_is_an_error_and_not_a_miss(self, bad: Any) -> None:
        study = mixedStudy()
        pending(study, LEGAL)

        with pytest.raises(ParameterizationError):
            study.findPending(bad)

    def test_it_changes_nothing_and_tells_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = mixedStudy()
        pending(study, LEGAL)
        heard = listen(study, monkeypatch)
        before = (study.history_version, study.trials())

        study.findPending(LEGAL)
        study.findPending(changed(x=0.1))

        assert (study.history_version, study.trials()) == before
        assert heard == []


class TestThePolicyIsTold:
    @pytest.mark.parametrize(
        ("report", "state"),
        [
            ({"values": MEASURED}, TrialState.completed),
            ({"reason": REASON}, TrialState.failed),
        ],
        ids=["measured", "failed"],
    )
    def test_once_of_a_new_trial_after_the_history_holds_it(
        self, report: dict[str, Any], state: TrialState, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = mixedStudy()
        heard = listen(study, monkeypatch)

        trial = study.attach(LEGAL, **report)

        (call,) = heard
        assert call["trial"] is trial
        assert call["trial"].state is state
        assert call["previous"] is None
        assert call["version"] == 1
        assert call["in_study"] is trial

    def test_in_the_order_of_the_calls_among_the_other_operations(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = mixedStudy()
        pending(study, LEGAL)
        heard = listen(study, monkeypatch)

        study.attach(LEGAL, MEASURED)
        study.tell(0, MEASURED)
        study.attach(LEGAL, reason=REASON)

        assert [(call["trial"].id, call["previous"]) for call in heard] == [
            (1, None),
            (0, TrialState.pending),
            (2, None),
        ]

    def test_and_if_it_raises_the_trial_stays_recorded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = mixedStudy()

        def trialChanged(trial: Trial, previous_state: TrialState | None) -> None:
            raise RuntimeError("the client is gone")

        monkeypatch.setattr(study.policy, "trialChanged", trialChanged)

        with pytest.raises(RuntimeError, match="the client is gone"):
            study.attach(LEGAL, MEASURED)

        assert len(study.trials()) == 1
        assert study.history_version == 1


class TestWithTheBuiltInPolicies:
    @pytest.mark.parametrize(
        "policy", [None, composed(), RANDOM], ids=["recipe", "composed", "random"]
    )
    def test_data_can_be_attached_with_the_notification_they_inherit(
        self, policy: dict[str, Any] | None
    ) -> None:
        study = Study(problemOf(), maximize(), policy=policy)

        study.attach({"x": 0.25}, {"y": 1.0})
        study.attach({"x": 0.75}, reason=REASON)

        assert [trial.state for trial in study.trials()] == [
            TrialState.completed,
            TrialState.failed,
        ]
        assert study.history_version == 2
