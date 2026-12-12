"""Unit tests for `Study.ask` (roadmap task P6-10, specification 5.2, FR10, FR23; ADR-0012,
ADR-0013).

What is tested, with a fake policy that records what the study gives it and answers as a test
says, and with the real default policy of the study (the composed policy of the first recipe):

- what the policy is given: a read-only view of the study with every trial in every state, the
  index of the ask and the problem, the goal and the random sources of the study;
- what the study records: one pending trial for each suggestion, with the next id and the
  metadata of the suggestion, in order; batches; two asks with no tell between them, whose
  pending trials are in the next view;
- the check of what the policy returned: a batch of the wrong size, a result that is not a list
  of suggestions, and a parameterization that the problem refuses (with the tolerances of the
  study) are `PolicyError`s that name the policy, and nothing is recorded, counted or told;
- the order of effects, and what an error of the policy itself does;
- the argument `n`;
- an ask on an empty history uses the design phase, and the model phase begins when enough
  trials are completed.

The numbers that are asserted for the real policy were measured: on the hill of `hill` below,
with eight completed trials, three single asks in a row gave 0.5202, 0.4836 and 0.5102 (the
closest pair, 0.0100 apart), and a batch of three gave 0.5202, 0.4834 and 0.5096 (the closest
pair, 0.0106 apart). `DISTINCT` is half the smaller of the two.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from study_fakes import (
    composed,
    defineScriptedPolicy,
    levelSet,
    maximize,
    problemOf,
    scriptedOf,
)

from planexs import Categorical, LinearConstraint, Real, SearchSpace
from planexs.core.ConfigError import ConfigError
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.core.PlanexsError import PlanexsError
from planexs.core.RngTree import RngTree
from planexs.domain.Outcome import Outcome
from planexs.domain.ParameterizationError import ParameterizationError
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.policies.PolicyError import PolicyError
from planexs.policies.StudyStateView import StudyStateView
from planexs.policies.Suggestion import Suggestion
from planexs.study.Study import Study

SCRIPTED = {"type": "scripted_v1"}
LABEL = "policy 'scripted_v1'"

#: How far apart two points that the real policy suggests together must be. Measured: 0.0100 at
#: the closest, so this is half of it.
DISTINCT = 0.005


def hill(x: float) -> float:
    """The function the history is observed from: a hill with its top at 0.5."""
    return -((x - 0.5) ** 2)


def xOf(trial: Trial) -> float:
    """The `x` of a trial of the one-parameter problem."""
    return float(trial.parameters["x"])


def scripted(*, problem: Problem | None = None, **settings: Any) -> Study:
    """A study with the scripted policy. The test uses `isolatedPolicyKind`, so that the
    policy it registers never reaches the real registry."""
    defineScriptedPolicy()
    return Study(problem or problemOf(), maximize("y"), policy=SCRIPTED, seed=7, **settings)


def realStudy(n_completed: int = 0, *, seed: int = 3, **settings: Any) -> Study:
    """A study over one real `x` with the composed policy over real components and
    `n_completed` completed trials, attached at `x = 0.1, 0.2, ...` with the value `hill(x)`.
    """
    study = Study(problemOf(), maximize("y"), policy=composed(), seed=seed, **settings)
    for i in range(1, n_completed + 1):
        study.attach({"x": i / 10}, {"y": hill(i / 10)})
    return study


def suggesting(
    *parameters: dict[str, Any], **metadata: Any
) -> Callable[..., list[Suggestion]]:
    """An `answer` for the scripted policy: these parameterizations, whatever is asked."""
    return lambda view, n: [Suggestion(parameters=p, metadata=metadata) for p in parameters]


#: The classes that use the scripted policy register it, so they run on an isolated `policy`
#: kind (a registered name is permanent). The classes of the real policy do not: they need the
#: real `composed_v1` and `random_policy_v1`.
isolated = pytest.mark.usefixtures("isolatedPolicyKind")


@isolated
class TestWhatTheStudyRecords:
    def test_one_pending_trial_for_each_suggestion_with_the_next_ids(self) -> None:
        study = scripted()

        trials = study.ask(3)

        assert [trial.id for trial in trials] == [0, 1, 2]
        assert [trial.state for trial in trials] == [TrialState.pending] * 3
        assert [xOf(trial) for trial in trials] == [0.01, 0.02, 0.03]
        assert all(trial.observation is None and trial.reason is None for trial in trials)

    def test_the_trials_are_the_ones_the_history_holds_in_the_same_order(self) -> None:
        study = scripted()

        trials = study.ask(4)

        assert study.trials() == tuple(trials)

    def test_the_default_is_one_point(self) -> None:
        study = scripted()

        (trial,) = study.ask()

        assert trial.id == 0
        assert scriptedOf(study).asked == [1]

    def test_the_metadata_of_a_suggestion_is_kept_with_its_trial(self) -> None:
        study = scripted()
        scriptedOf(study).answer = lambda view, n: [
            Suggestion(parameters={"x": 0.1}, metadata={"phase": "design", "note": [1, 2]}),
            Suggestion(parameters={"x": 0.2}),
        ]

        first, second = study.ask(2)

        assert first.metadata == {"phase": "design", "note": (1, 2)}
        assert second.metadata == {}
        assert study.trials()[0].metadata == first.metadata

    def test_the_parameters_are_stored_as_suggested(self) -> None:
        study = scripted(problem=problemOf(categorical=True))
        scriptedOf(study).answer = suggesting({"x": 0.25, "kind": "b"})

        (trial,) = study.ask()

        assert dict(trial.parameters) == {"x": 0.25, "kind": "b"}

    def test_the_history_version_grows_by_one_for_each_new_trial(self) -> None:
        study = scripted()
        assert study.history_version == 0

        study.ask(3)
        assert study.history_version == 3

        study.ask(2)
        assert study.history_version == 5

    def test_ids_are_never_reused_across_asks(self) -> None:
        study = scripted()

        first = study.ask(2)
        second = study.ask(3)

        assert [trial.id for trial in first + second] == [0, 1, 2, 3, 4]

    def test_the_returned_list_belongs_to_the_caller(self) -> None:
        study = scripted()
        trials = study.ask(2)

        trials.clear()

        assert len(study.trials()) == 2
        assert len(study.ask(1)) == 1

    def test_equal_suggestions_are_recorded_as_replicates(self) -> None:
        # The study has no opinion about repeats: whether a point may be suggested twice is the
        # policy's rule (specification 5.4 allows replicates).
        study = scripted()
        scriptedOf(study).answer = suggesting({"x": 0.4}, {"x": 0.4})

        first, second = study.ask(2)

        assert (first.id, second.id) == (0, 1)
        assert dict(first.parameters) == dict(second.parameters)

    def test_a_tuple_of_suggestions_is_as_good_as_a_list(self) -> None:
        study = scripted()
        scriptedOf(study).answer = lambda view, n: (Suggestion(parameters={"x": 0.3}),)

        (trial,) = study.ask()

        assert xOf(trial) == 0.3


@isolated
class TestWhatThePolicyIsGiven:
    def test_a_read_only_view_of_the_study(self) -> None:
        study = scripted()

        study.ask(2)

        (view,) = scriptedOf(study).views
        assert isinstance(view, StudyStateView)
        assert view.problem is study.problem
        assert view.goal is study.goal
        assert view.parameterization_check is study.parameterization_check
        with pytest.raises(AttributeError):
            view.ask_index = 9  # type: ignore[misc]

    def test_the_random_sources_are_those_of_the_study_seed(self) -> None:
        study = scripted()

        study.ask()

        (view,) = scriptedOf(study).views
        assert view.random_sources.entropy == study.seed == 7
        assert view.seedFor("policy.design") == RngTree(7).seed(0, "policy.design")

    def test_the_view_of_the_first_ask_is_empty(self) -> None:
        study = scripted()

        study.ask(2)

        (view,) = scriptedOf(study).views
        assert (view.trials, view.history_version, view.ask_index) == ((), 0, 0)

    def test_the_number_asked_for_is_a_python_int(self) -> None:
        study = scripted()

        study.ask(np.int64(2))

        assert scriptedOf(study).asked == [2]
        assert type(scriptedOf(study).asked[0]) is int

    def test_the_view_is_a_snapshot_that_does_not_follow_the_study(self) -> None:
        study = scripted()
        study.ask(2)
        study.ask(1)

        first, second = scriptedOf(study).views

        assert len(first.trials) == 0
        assert len(second.trials) == 2
        assert len(study.trials()) == 3


@isolated
class TestTwoAsksWithoutATell:
    def test_the_pending_trials_of_the_first_are_in_the_view_of_the_second(self) -> None:
        study = scripted()
        first = study.ask(3)

        study.ask(2)

        second_view = scriptedOf(study).views[1]
        assert second_view.trialsIn(TrialState.pending) == tuple(first)
        assert second_view.history_version == 3

    def test_pending_trials_are_in_the_view_with_every_other_state(self) -> None:
        study = scripted()
        a, b, c, d = study.ask(4)
        study.tell(a.id, {"y": 1.0})
        study.fail(b.id, "the furnace tripped")
        study.abandon(c.id)
        study.attach({"x": 0.9}, {"y": 2.0})

        study.ask(1)

        view = scriptedOf(study).views[-1]
        assert [trial.state for trial in view.trials] == [
            TrialState.completed,
            TrialState.failed,
            TrialState.abandoned,
            TrialState.pending,
            TrialState.completed,
        ]
        assert view.trialsIn(TrialState.pending) == (d,)
        assert view.history_version == study.history_version - 1

    def test_the_ids_go_on_and_every_trial_stays_pending(self) -> None:
        study = scripted()

        first = study.ask(2)
        second = study.ask(2)

        assert [trial.id for trial in first + second] == [0, 1, 2, 3]
        assert {trial.state for trial in study.trials()} == {TrialState.pending}

    def test_trials_of_the_first_ask_can_be_told_after_the_second(self) -> None:
        study = scripted()
        first = study.ask(1)
        study.ask(1)

        told = study.tell(first[0].id, {"y": 0.5})

        assert told.state is TrialState.completed
        assert [trial.state for trial in study.trials()] == [
            TrialState.completed,
            TrialState.pending,
        ]


@isolated
class TestTheAskCounter:
    def test_it_starts_at_zero(self) -> None:
        assert scripted().ask_count == 0

    def test_it_grows_by_one_for_each_ask_and_not_for_each_trial(self) -> None:
        study = scripted()

        study.ask(5)
        assert study.ask_count == 1

        study.ask(1)
        assert study.ask_count == 2

    def test_the_view_of_an_ask_carries_the_number_of_asks_before_it(self) -> None:
        study = scripted()

        for _ in range(3):
            study.ask(2)

        assert [view.ask_index for view in scriptedOf(study).views] == [0, 1, 2]

    def test_tell_fail_abandon_and_attach_do_not_count(self) -> None:
        study = scripted()
        a, b, c = study.ask(3)

        study.tell(a.id, {"y": 1.0})
        study.fail(b.id, "no power")
        study.abandon(c.id)
        study.attach({"x": 0.9}, {"y": 2.0})

        assert study.ask_count == 1


@isolated
class TestWhatThePolicyHears:
    def test_it_is_told_of_each_new_trial_in_order_with_no_previous_state(self) -> None:
        study = scripted()

        trials = study.ask(3)

        assert scriptedOf(study).heard == [(trial, None) for trial in trials]

    def test_it_hears_after_the_history_holds_the_trials_and_the_ask_is_counted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = scripted()
        seen: list[dict[str, Any]] = []

        def trialChanged(trial: Trial, previous_state: TrialState | None) -> None:
            seen.append(
                {
                    "trial": trial,
                    "version": study.history_version,
                    "held": study.trials()[trial.id],
                    "count": study.ask_count,
                }
            )

        monkeypatch.setattr(study.policy, "trialChanged", trialChanged)

        trials = study.ask(2)

        # The whole batch is in the history, and counted, when the first one is announced.
        assert [(s["version"], s["count"]) for s in seen] == [(2, 1), (2, 1)]
        assert [s["held"] for s in seen] == trials == [s["trial"] for s in seen]

    def test_it_is_not_asked_again_after_the_notifications(self) -> None:
        study = scripted()

        study.ask(2)

        assert scriptedOf(study).asked == [2]

    def test_a_policy_that_raises_when_told_leaves_the_trials_recorded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Its contract forbids it. The history is never rewritten, so what was recorded stays.
        study = scripted()

        def trialChanged(trial: Trial, previous_state: TrialState | None) -> None:
            raise RuntimeError("the policy cannot take it")

        monkeypatch.setattr(study.policy, "trialChanged", trialChanged)

        with pytest.raises(RuntimeError, match="cannot take it"):
            study.ask(2)

        assert [trial.id for trial in study.trials()] == [0, 1]
        assert study.ask_count == 1


@isolated
class TestAnIllegalSuggestion:
    def test_it_is_a_policy_error_that_names_the_policy(self) -> None:
        study = scripted()
        scriptedOf(study).answer = suggesting({"x": 7.0})

        with pytest.raises(PolicyError) as caught:
            study.ask()

        error = caught.value
        assert LABEL in error.message
        assert error.component == LABEL
        assert error.field_path == "suggestions[0]"
        assert "'x'" in error.message and "7.0" in error.message
        assert LABEL in str(error) and "Suggestion:" in str(error)

    def test_the_error_that_explains_the_point_is_its_cause(self) -> None:
        study = scripted()
        scriptedOf(study).answer = suggesting({"x": 7.0})

        with pytest.raises(PolicyError) as caught:
            study.ask()

        assert isinstance(caught.value.__cause__, ParameterizationError)
        assert caught.value.__cause__.message in caught.value.message

    def test_it_is_a_planexs_error_and_not_a_parameterization_error(self) -> None:
        # The caller did nothing wrong, so the error is not the one that a bad `attach` gives.
        study = scripted()
        scriptedOf(study).answer = suggesting({"x": 7.0})

        with pytest.raises(PlanexsError) as caught:
            study.ask()

        assert isinstance(caught.value, PolicyError)
        assert not isinstance(caught.value, ParameterizationError | ValueError)

    @pytest.mark.parametrize(
        "bad",
        [
            pytest.param({"x": -0.1}, id="below the bounds"),
            pytest.param({"x": 1.5}, id="above the bounds"),
            pytest.param({"nope": 0.5}, id="unknown parameter"),
            pytest.param({"x": 0.5, "extra": 1.0}, id="extra parameter"),
            pytest.param({}, id="missing parameter"),
            pytest.param({"x": "high"}, id="wrong type"),
        ],
    )
    def test_each_way_to_be_illegal_is_refused(self, bad: dict[str, Any]) -> None:
        study = scripted()
        scriptedOf(study).answer = suggesting(bad)

        with pytest.raises(PolicyError, match="scripted_v1"):
            study.ask()

        assert study.trials() == ()

    def test_a_violated_constraint_is_refused(self) -> None:
        problem = Problem(
            search_space=SearchSpace(
                [Real("x", 0.0, 1.0), Real("z", 0.0, 1.0)],
                [LinearConstraint({"x": 1.0, "z": 1.0}, bound=1.0, comparator="<=")],
            ),
            outcomes=[Outcome(name="y", type="continuous")],
        )
        study = scripted(problem=problem)
        scriptedOf(study).answer = suggesting({"x": 0.4, "z": 0.4}, {"x": 0.8, "z": 0.8})

        with pytest.raises(PolicyError) as caught:
            study.ask(2)

        assert caught.value.field_path == "suggestions[1]"
        assert "suggestion 1 of 2" in caught.value.message

    def test_a_choice_that_is_not_one_of_the_values_is_refused(self) -> None:
        study = scripted(problem=problemOf(categorical=True))
        scriptedOf(study).answer = suggesting({"x": 0.5, "kind": "z"})

        with pytest.raises(PolicyError, match="kind"):
            study.ask()

    def test_the_error_says_which_suggestion_of_the_batch_is_at_fault(self) -> None:
        study = scripted()
        scriptedOf(study).answer = suggesting({"x": 0.1}, {"x": 0.2}, {"x": 9.0}, {"x": 0.4})

        with pytest.raises(PolicyError) as caught:
            study.ask(4)

        assert caught.value.field_path == "suggestions[2]"
        assert "suggestion 2 of 4" in caught.value.message

    def test_nothing_of_the_batch_is_recorded_counted_or_told(self) -> None:
        # The fault is in the last suggestion: the three legal ones before it leave nothing.
        study = scripted()
        scriptedOf(study).answer = suggesting({"x": 0.1}, {"x": 0.2}, {"x": 0.3}, {"x": 9.0})

        with pytest.raises(PolicyError):
            study.ask(4)

        assert study.trials() == ()
        assert study.history_version == 0
        assert study.ask_count == 0
        assert scriptedOf(study).heard == []

    def test_a_refused_ask_uses_no_id_and_the_next_one_is_the_same_ask(self) -> None:
        study = scripted()
        policy = scriptedOf(study)
        policy.answer = suggesting({"x": 9.0})
        with pytest.raises(PolicyError):
            study.ask()

        policy.answer = suggesting({"x": 0.5})
        (trial,) = study.ask()

        assert trial.id == 0
        assert [view.ask_index for view in policy.views] == [0, 0]
        assert study.ask_count == 1

    def test_it_leaves_earlier_trials_as_they_were(self) -> None:
        study = scripted()
        before = study.ask(2)
        version = study.history_version
        scriptedOf(study).answer = suggesting({"x": 9.0})

        with pytest.raises(PolicyError):
            study.ask()

        assert study.trials() == tuple(before)
        assert study.history_version == version
        assert study.ask_count == 1


@isolated
class TestTheToleranceOfTheStudy:
    """A point is checked with the tolerances of the study's own parameterization check."""

    OFF_GRID = 0.3 + 3e-5  # 3e-5 off the grid 0, 0.1, ..., 1; the default tolerance is 1e-9

    def stepped(self, **settings: Any) -> Study:
        problem = Problem(
            search_space=SearchSpace([Real("x", 0.0, 1.0, step_size=0.1)]),
            outcomes=[Outcome(name="y", type="continuous")],
        )
        study = scripted(problem=problem, **settings)
        scriptedOf(study).answer = suggesting({"x": self.OFF_GRID})
        return study

    def test_the_defaults_refuse_a_point_off_the_grid(self) -> None:
        with pytest.raises(PolicyError, match="scripted_v1"):
            self.stepped().ask()

    def test_a_looser_grid_tolerance_accepts_it(self) -> None:
        study = self.stepped(parameterization_check={"grid_tolerance": 1e-3})

        (trial,) = study.ask()

        assert xOf(trial) == self.OFF_GRID


@isolated
class TestWhatIsWrongWithTheResult:
    @pytest.mark.parametrize("returned", [0, 1, 2, 4, 9])
    def test_a_batch_of_the_wrong_size_is_refused(self, returned: int) -> None:
        study = scripted()
        scriptedOf(study).answer = lambda view, n: [
            Suggestion(parameters={"x": (i + 1) / 20}) for i in range(returned)
        ]

        with pytest.raises(PolicyError) as caught:
            study.ask(3)

        assert LABEL in caught.value.message
        assert f"{returned} suggestion(s) for an ask of 3" in caught.value.message
        assert caught.value.field_path == "suggestions"
        assert study.trials() == () and study.ask_count == 0

    @pytest.mark.parametrize(
        "result",
        [
            pytest.param({"x": 0.5}, id="a dict"),
            pytest.param(None, id="None"),
            pytest.param("x", id="a string"),
            pytest.param(Suggestion(parameters={"x": 0.5}), id="a lone suggestion"),
            pytest.param(iter([Suggestion(parameters={"x": 0.5})]), id="an iterator"),
        ],
    )
    def test_a_result_that_is_not_a_list_of_suggestions_is_refused(self, result: Any) -> None:
        study = scripted()
        scriptedOf(study).answer = lambda view, n: result

        with pytest.raises(PolicyError) as caught:
            study.ask(1)

        assert LABEL in caught.value.message
        assert caught.value.field_path == "suggestions"
        assert study.trials() == ()

    @pytest.mark.parametrize(
        "entry",
        [
            pytest.param({"x": 0.5}, id="a bare parameterization"),
            pytest.param(("x", 0.5), id="a tuple"),
            pytest.param(None, id="None"),
        ],
    )
    def test_an_entry_that_is_not_a_suggestion_is_refused(self, entry: Any) -> None:
        study = scripted()
        scriptedOf(study).answer = lambda view, n: [Suggestion(parameters={"x": 0.2}), entry]

        with pytest.raises(PolicyError) as caught:
            study.ask(2)

        assert LABEL in caught.value.message
        assert caught.value.field_path == "suggestions[1]"
        assert "must be a `Suggestion`" in caught.value.message
        assert study.trials() == () and study.ask_count == 0

    def test_a_list_that_the_policy_changes_afterwards_changes_nothing(self) -> None:
        study = scripted()
        kept: list[Suggestion] = []

        def answer(view: StudyStateView, n: int) -> list[Suggestion]:
            kept.extend(Suggestion(parameters={"x": (i + 1) / 10}) for i in range(n))
            return kept

        scriptedOf(study).answer = answer

        trials = study.ask(2)
        kept.clear()

        assert [xOf(trial) for trial in trials] == [0.1, 0.2]
        assert len(study.trials()) == 2


@isolated
class TestWhatThePolicyRaisesItself:
    @pytest.mark.parametrize(
        "error",
        [
            RuntimeError("the design leaves no feasible point"),
            ModelNotReadyError("too few completed trials"),
            ConfigError("a setting is wrong"),
        ],
    )
    def test_it_reaches_the_caller_unchanged_and_nothing_is_recorded(
        self, error: Exception
    ) -> None:
        study = scripted()

        def answer(view: StudyStateView, n: int) -> list[Suggestion]:
            raise error

        scriptedOf(study).answer = answer

        with pytest.raises(type(error)) as caught:
            study.ask(2)

        assert caught.value is error
        assert study.trials() == ()
        assert study.history_version == 0
        assert study.ask_count == 0
        assert scriptedOf(study).heard == []


@isolated
class TestTheNumberOfPoints:
    @pytest.mark.parametrize(
        "bad",
        [
            0,
            -1,
            True,
            False,
            1.0,
            2.5,
            "2",
            None,
            [1],
            np.float64(2.0),
            np.array([2]),
        ],
    )
    def test_anything_but_a_whole_number_of_one_or_more_is_refused(self, bad: Any) -> None:
        study = scripted()

        with pytest.raises(ConfigError) as caught:
            study.ask(bad)

        assert caught.value.field_path == "n"
        assert caught.value.component == "study"
        assert scriptedOf(study).views == []  # refused before the policy was asked
        assert study.trials() == () and study.ask_count == 0

    @pytest.mark.parametrize("n", [1, 2, 7, np.int32(3), np.int64(4)])
    def test_a_whole_number_of_one_or_more_is_accepted(self, n: Any) -> None:
        study = scripted()

        assert len(study.ask(n)) == int(n)


class TestTheRealDefaultPolicy:
    """The study as a caller meets it: no policy given, so the first recipe of the goal."""

    def test_an_ask_on_an_empty_history_uses_the_design_phase(self) -> None:
        study = Study(problemOf(), maximize("y"), seed=3)
        assert study.history_version == 0

        trials = study.ask(3)

        assert [trial.metadata["phase"] for trial in trials] == ["design"] * 3
        assert [trial.metadata["design"] for trial in trials] == ["sobol_v1"] * 3
        assert [trial.id for trial in trials] == [0, 1, 2]
        assert {trial.state for trial in trials} == {TrialState.pending}

    def test_the_default_recipe_is_the_policy_that_answered(self) -> None:
        study = Study(problemOf(), maximize("y"), seed=3)

        study.ask(1)

        described = study.describe()["policy"]
        assert (described["origin"], described["type"]) == ("recipe", "composed_v1")

    def test_the_points_are_legal_for_the_problem_and_the_metadata_is_json(self) -> None:
        problem = problemOf(categorical=True)
        study = Study(problem, maximize("y"), seed=3)

        trials = study.ask(6)

        for trial in trials:
            problem.validateParameterization(trial.parameters)
            json.dumps(dict(trial.metadata))

    def test_a_batch_has_no_repeats(self) -> None:
        study = Study(problemOf(), maximize("y"), seed=3)

        trials = study.ask(5)

        assert len({xOf(trial) for trial in trials}) == 5

    def test_two_asks_without_a_tell_do_not_repeat_a_pending_point(self) -> None:
        study = Study(problemOf(), maximize("y"), seed=3)

        first = study.ask(2)
        second = study.ask(2)

        points = [xOf(trial) for trial in first + second]
        assert len(set(points)) == 4
        assert [trial.id for trial in first + second] == [0, 1, 2, 3]
        assert {trial.state for trial in study.trials()} == {TrialState.pending}
        assert study.ask_count == 2

    def test_the_pending_trials_are_in_the_view_that_the_real_policy_gets(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = Study(problemOf(), maximize("y"), seed=3)
        views: list[StudyStateView] = []
        real = study.policy.suggest

        def spy(view: StudyStateView, n: int) -> list[Suggestion]:
            views.append(view)
            return real(view, n)

        monkeypatch.setattr(study.policy, "suggest", spy)
        first = study.ask(2)
        study.ask(1)

        assert views[1].trialsIn(TrialState.pending) == tuple(first)
        assert [view.ask_index for view in views] == [0, 1]

    def test_the_random_policy_is_asked_like_any_other(self) -> None:
        study = Study(
            problemOf(),
            maximize("y"),
            policy={"type": "random_policy_v1", "design": {"type": "sobol_v1", "n_points": 4}},
            seed=3,
        )

        trials = study.ask(3)

        assert [trial.metadata["phase"] for trial in trials] == ["design"] * 3
        assert len({xOf(trial) for trial in trials}) == 3

    def test_every_goal_type_asks_with_its_own_recipe(self) -> None:
        problem = problemOf()
        study = Study(problem, levelSet("y", 0.5), seed=3)

        trials = study.ask(2)

        assert [trial.metadata["phase"] for trial in trials] == ["design", "design"]
        for trial in trials:
            problem.validateParameterization(trial.parameters)

    def test_a_categorical_space_gets_legal_points_in_the_design_phase(self) -> None:
        space = SearchSpace([Real("x", 0.0, 1.0), Categorical("kind", ["a", "b", "c"])])
        problem = Problem(search_space=space, outcomes=[Outcome(name="y", type="continuous")])
        study = Study(problem, maximize("y"), seed=3)

        trials = study.ask(4)

        assert {trial.parameters["kind"] for trial in trials} <= {"a", "b", "c"}


class TestTheModelPhaseOfTheRealPolicy:
    def test_the_phase_switches_when_enough_trials_are_completed(self) -> None:
        study = realStudy(n_completed=0)  # the design has 8 points
        assert study.ask(1)[0].metadata["phase"] == "design"
        for i in range(1, 8):
            study.attach({"x": i / 10}, {"y": hill(i / 10)})
        assert study.ask(1)[0].metadata["phase"] == "design"  # 7 completed: still the design

        study.attach({"x": 0.8}, {"y": hill(0.8)})  # the eighth completed trial

        assert study.ask(1)[0].metadata["phase"] == "model"

    def test_pending_trials_do_not_count_towards_the_switch(self) -> None:
        study = realStudy(n_completed=0)

        study.ask(8)

        assert study.ask(1)[0].metadata["phase"] == "design"

    def test_an_ask_in_the_model_phase_gives_a_legal_point_near_the_top(self) -> None:
        study = realStudy(n_completed=8)

        (trial,) = study.ask(1)

        assert trial.metadata["phase"] == "model"
        study.problem.validateParameterization(trial.parameters)
        assert abs(xOf(trial) - 0.5) < 0.1  # the hill's top; measured 0.5202

    def test_asks_in_a_row_without_a_tell_do_not_repeat_each_other(self) -> None:
        study = realStudy(n_completed=8)

        points = [xOf(study.ask(1)[0]) for _ in range(3)]

        assert [t.metadata["phase"] for t in study.trials()[8:]] == ["model"] * 3
        pairs = [abs(a - b) for i, a in enumerate(points) for b in points[i + 1 :]]
        assert min(pairs) > DISTINCT  # measured 0.0100

    def test_a_batch_of_the_model_phase_has_no_repeats(self) -> None:
        study = realStudy(n_completed=8)

        trials = study.ask(3)

        points = [xOf(trial) for trial in trials]
        pairs = [abs(a - b) for i, a in enumerate(points) for b in points[i + 1 :]]
        assert min(pairs) > DISTINCT  # measured 0.0106
        assert [t.id for t in trials] == [8, 9, 10]

    def test_telling_the_pending_trials_goes_on_as_usual(self) -> None:
        study = realStudy(n_completed=8)
        trials = study.ask(2)

        for trial in trials:
            study.tell(trial.id, {"y": hill(xOf(trial))})
        (next_trial,) = study.ask(1)

        assert next_trial.id == 10
        assert len(study.trials()) == 11


class TestTheSurrogateAfterAnAsk:
    """What `Study.surrogate()` gives once real asks have recorded trials (roadmap task
    P6-10; the guarantee of task P6-14).

    An ask records its points as pending trials, which raises the history version, and the
    cache of the surrogate is keyed by the history version. So the study's surrogate after an
    ask is fitted anew, to the same completed trials; it is the one that the next ask will use
    if nothing changes in between.
    """

    def test_the_next_ask_reuses_the_surrogate_the_study_gave(self) -> None:
        study = realStudy(n_completed=8)
        study.ask(1)
        study.surrogate()
        cache = study.policy.surrogate_cache  # type: ignore[attr-defined]
        hits, misses = cache.hits, cache.misses

        study.ask(1)

        assert (cache.hits, cache.misses) == (hits + 1, misses)  # the ask fitted nothing

    def test_two_reads_between_asks_are_one_object(self) -> None:
        study = realStudy(n_completed=8)
        study.ask(1)

        assert study.surrogate() is study.surrogate()


class TestARunOfTheDefaultRecipe:
    """Ask and tell in a loop, on a constrained two-dimensional problem with no policy given:
    every point the study hands out is legal and feasible, in the design phase and then in the
    model phase (the default recipe has five design points for two parameters: two for each
    parameter, but not fewer than five)."""

    @staticmethod
    def problem() -> Problem:
        return Problem(
            search_space=SearchSpace(
                [Real("a", 0.0, 1.0), Real("b", 0.0, 1.0)],
                [LinearConstraint({"a": 1.0, "b": 1.0}, bound=1.2, comparator="<=")],
            ),
            outcomes=[Outcome(name="y", type="continuous")],
        )

    def test_every_point_is_legal_and_feasible_and_the_phases_follow_the_data(self) -> None:
        problem = self.problem()
        study = Study(problem, maximize("y"), seed=5)
        phases: list[str] = []

        for batch in (5, 2, 2, 2):
            trials = study.ask(batch)
            for trial in trials:
                problem.validateParameterization(trial.parameters)
                assert trial.parameters["a"] + trial.parameters["b"] <= 1.2 + 1e-6
                phases.append(str(trial.metadata["phase"]))
                a, b = trial.parameters["a"], trial.parameters["b"]
                study.tell(trial.id, {"y": -((a - 0.5) ** 2) - (b - 0.5) ** 2})

        assert phases == ["design"] * 5 + ["model"] * 6
        assert [trial.id for trial in study.trials()] == list(range(11))
        assert study.ask_count == 4
        assert study.history_version == 22  # 11 trials made, 11 told
