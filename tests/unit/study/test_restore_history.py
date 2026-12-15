"""Unit tests for `restoreHistory` (roadmap task P8-07, spec 5.11; ADR-0014 decision 3).

What is tested: trials that fit the problem become a history that is exactly what was saved;
a trial whose parameterization the problem refuses, in any state, is named with its id and the
path of the field; an observation that does not match the outcomes is named; the first fault is
the one reported; and the checks use the tolerances that were given.
"""

from __future__ import annotations

import pytest
from study_fakes import problemOf

from planexs.core.ConfigError import ConfigError
from planexs.domain.Observation import Observation
from planexs.domain.Outcome import Outcome
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.study.restoreHistory import restoreHistory

WHERE = "memory repository"
CHECK = ParameterizationCheckConfig()


def completed(trial_id: int, x: float, **values: float) -> Trial:
    """A completed trial at `x`, with the given values (`y = 1.0` unless given)."""
    return Trial(
        id=trial_id,
        parameters={"x": x},
        state=TrialState.completed,
        observation=Observation(values=values or {"y": 1.0}),
    )


def restore(trials: list[Trial], version: int | None = None, **kwargs: object) -> object:
    """Restores with the default problem, the default check and a fixed medium name."""
    arguments: dict[str, object] = {
        "problem": problemOf(),
        "check": CHECK,
        "where": WHERE,
    }
    arguments.update(kwargs)
    return restoreHistory(
        trials,
        len(trials) if version is None else version,
        **arguments,  # type: ignore[arg-type]
    )


class TestTrialsThatFit:
    """What is saved is what is restored."""

    def test_every_state_is_restored_as_it_was(self) -> None:
        trials = [
            completed(0, 0.1),
            Trial(id=1, parameters={"x": 0.2}, state=TrialState.pending),
            Trial(id=2, parameters={"x": 0.3}, state=TrialState.failed, reason="broke"),
            Trial(id=3, parameters={"x": 0.4}, state=TrialState.abandoned),
        ]
        history = restore(trials, 6)
        assert history.trials() == tuple(trials)  # type: ignore[attr-defined]
        assert history.version == 6  # type: ignore[attr-defined]

    def test_no_trial_is_a_history_at_version_zero(self) -> None:
        history = restore([], 0)
        assert history.trials() == ()  # type: ignore[attr-defined]

    def test_the_noise_of_a_continuous_outcome_is_fine(self) -> None:
        trial = Trial(
            id=0,
            parameters={"x": 0.5},
            state=TrialState.completed,
            observation=Observation(values={"y": 1.0}, noise_std={"y": 0.1}),
        )
        assert restore([trial]).trials() == (trial,)  # type: ignore[attr-defined]

    def test_a_binary_label_in_its_stored_form_is_fine(self) -> None:
        # A label is stored as 1.0, which a kind does not accept as a reported value: the
        # stored form is not judged a second time.
        problem = problemOf(Outcome(name="phase", type="binary"))
        trial = Trial(
            id=0,
            parameters={"x": 0.5},
            state=TrialState.completed,
            observation=Observation(values={"phase": 1.0}),
        )
        assert restore([trial], problem=problem).trials() == (trial,)  # type: ignore[attr-defined]


class TestAParameterizationTheProblemRefuses:
    """The trial is named, with the path of its field."""

    def test_a_value_outside_the_bounds_is_named_with_the_trial_and_the_medium(self) -> None:
        with pytest.raises(ConfigError) as caught:
            restore([completed(0, 0.1), completed(1, 7.5)])
        assert caught.value.field_path == "trials[1].parameters"
        assert "The trial 1 in memory repository does not fit the problem." in str(
            caught.value
        )
        assert caught.value.component == "snapshot"

    def test_a_trial_that_failed_is_checked_too(self) -> None:
        bad = Trial(id=0, parameters={"x": 9.0}, state=TrialState.failed, reason="broke")
        with pytest.raises(ConfigError, match="trials\\[0\\]\\.parameters"):
            restore([bad])

    def test_a_pending_trial_is_checked_too(self) -> None:
        bad = Trial(id=0, parameters={"x": -3.0}, state=TrialState.pending)
        with pytest.raises(ConfigError, match="trials\\[0\\]\\.parameters"):
            restore([bad])

    def test_a_missing_parameter_is_named(self) -> None:
        bad = Trial(id=0, parameters={"other": 0.5}, state=TrialState.pending)
        with pytest.raises(ConfigError) as caught:
            restore([bad])
        assert "The name 'other' is not a parameter of the search space ['x']" in str(
            caught.value
        )

    def test_the_first_fault_is_the_one_reported(self) -> None:
        with pytest.raises(ConfigError) as caught:
            restore([completed(0, 5.0), completed(1, 6.0)])
        assert caught.value.field_path == "trials[0].parameters"

    def test_the_tolerances_given_are_the_ones_used(self) -> None:
        # 0.1 is on the grid of a stepped range only within a tolerance.
        from planexs.domain.parameters.Integer import Integer
        from planexs.domain.Problem import Problem
        from planexs.domain.SearchSpace import SearchSpace

        problem = Problem(
            search_space=SearchSpace([Integer("n", 0, 10)]),
            outcomes=[Outcome(name="y", type="continuous")],
        )
        trial = Trial(id=0, parameters={"n": 3}, state=TrialState.pending)
        assert restore([trial], problem=problem).trials() == (trial,)  # type: ignore[attr-defined]
        off_grid = Trial(id=0, parameters={"n": 3.5}, state=TrialState.pending)
        with pytest.raises(ConfigError, match="trials\\[0\\]\\.parameters"):
            restore([off_grid], problem=problem)


class TestAnObservationThatDoesNotMatch:
    """The names of the outcomes are checked."""

    def test_a_missing_outcome_is_named(self) -> None:
        problem = problemOf(
            Outcome(name="a", type="continuous"), Outcome(name="b", type="continuous")
        )
        with pytest.raises(ConfigError) as caught:
            restore([completed(0, 0.5, a=1.0)], problem=problem)
        assert caught.value.field_path == "trials[0].observation"
        assert "no value for ['b']" in str(caught.value)
        assert "['a', 'b']" in str(caught.value)

    def test_a_value_for_a_stranger_is_named(self) -> None:
        with pytest.raises(ConfigError, match="a value for \\['z'\\], which is no outcome"):
            restore([completed(0, 0.5, y=1.0, z=2.0)])

    def test_both_faults_are_reported_together(self) -> None:
        with pytest.raises(ConfigError) as caught:
            restore([completed(0, 0.5, z=2.0)])
        assert "no value for ['y']" in str(caught.value)
        assert "a value for ['z']" in str(caught.value)

    def test_a_noise_for_a_stranger_is_named(self) -> None:
        trial = Trial(
            id=0,
            parameters={"x": 0.5},
            state=TrialState.completed,
            observation=Observation(values={"y": 1.0, "q": 2.0}, noise_std={"q": 0.1}),
        )
        with pytest.raises(ConfigError) as caught:
            restore([trial])
        assert "a noise standard deviation for 'q', which is no outcome" in str(caught.value)

    def test_a_noise_for_an_outcome_whose_kind_has_none_is_named(self) -> None:
        problem = problemOf(Outcome(name="phase", type="binary"))
        trial = Trial(
            id=0,
            parameters={"x": 0.5},
            state=TrialState.completed,
            observation=Observation(values={"phase": 1.0}, noise_std={"phase": 0.1}),
        )
        with pytest.raises(ConfigError, match="whose kind 'binary' has none"):
            restore([trial], problem=problem)


class TestTheHistoryItselfIsChecked:
    """The ids and the version are the history's own checks."""

    def test_ids_that_are_not_positions_are_refused(self) -> None:
        with pytest.raises(ConfigError, match="position 0 has the id 4"):
            restore([completed(4, 0.5)], 1)

    def test_a_version_that_the_trials_cannot_have_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="history_version"):
            restore([completed(0, 0.5)], 7)
