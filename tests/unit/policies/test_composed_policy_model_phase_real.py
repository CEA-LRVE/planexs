"""The model phase of `ComposedPolicy` with the real default components (roadmap task P6-04).

Nothing here is a fake: the design is `sobol_v1`, the surrogate is the exact GP
(`single_task_gp_v1`), the acquisition is `qlog_nei_v1` (the first recipe of an optimize
goal, roadmap task P6-07) or another real one, and the optimizer is `botorch_mixed_v1` or
`botorch_relaxed_v1`. The problems are two-dimensional, with a linear and a nonlinear
constraint that the answer must satisfy, and a mixed space with an integer and a categorical.

What the unit tests cannot show is shown here: the points that come back are legal and
feasible for the problem, the batch complements itself, the pending points change the answer,
the surrogate the policy used is a fitted GP of the history, and the same seed gives the same
points. The numbers that are asserted were measured (see the comment on each), and the others
are properties.
"""

from __future__ import annotations

import itertools
import logging
import math
from typing import Any

import pytest
from composed_policy_fakes import constrainedProblem, trialIn

import planexs.acquisition
import planexs.designs
import planexs.optimizers
import planexs.policies
import planexs.surrogates  # noqa: F401
from planexs import LinearConstraint, NonlinearConstraint, Real, SearchSpace
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RngTree import RngTree
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Observation import Observation
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.optimizers.OptimizerError import OptimizerError
from planexs.policies.ComposedPolicy import ComposedPolicy
from planexs.policies.policyRegistry import policyRegistry
from planexs.policies.StudyStateView import StudyStateView
from planexs.surrogates.Surrogate import Surrogate

#: How far apart the points of the batch of three are at least. Measured: the closest pair is
#: 0.033 apart; a batch that did not complement itself would repeat one point, 0 apart. 0.005
#: is a sixth of what was measured.
MIN_SPREAD = 0.005

#: How far the next suggestion must move when the previous one is made pending. Measured:
#: 0.036. 0.01 is under a third of it, and far from the 3e-4 that two asks of the same
#: history differ by when nothing is pending.
MIN_MOVE_FOR_A_PENDING_POINT = 0.01

#: How far the surrogate's mean may be from the observed values at the trials it was fitted to.
#: Measured: 0.0008 at worst over eight trials of a smooth function; 0.01 is twelve times that.
FIT_ERROR = 0.01

#: Slack for the constraints worked out by hand, which the problem checks with a tolerance.
SLACK = 1e-6

GOAL = OptimizeGoal.fromConfig(OptimizeGoalConfig(outcomes={"yield": "maximize"}))


def plane() -> Problem:
    """Two reals in `[0, 1]` with `x0 + x1 <= 1.4` and `x0 * x1 >= 0.05`."""
    return Problem(
        search_space=SearchSpace(
            [Real("x0", 0.0, 1.0), Real("x1", 0.0, 1.0)],
            [
                LinearConstraint({"x0": 1.0, "x1": 1.0}, 1.4, "<="),
                NonlinearConstraint("x0 * x1", ">=", 0.05),
            ],
        ),
        outcomes=[Outcome(name="yield", type="continuous")],
    )


def smooth(x0: float, x1: float) -> float:
    """The function the history was observed from: a hill with its top at (0.5, 0.5)."""
    return -((x0 - 0.5) ** 2) - (x1 - 0.5) ** 2


POINTS = [
    (0.3, 0.4),
    (0.6, 0.5),
    (0.2, 0.7),
    (0.7, 0.3),
    (0.5, 0.6),
    (0.8, 0.6),
    (0.4, 0.3),
    (0.65, 0.65),
]


def history() -> list[Trial]:
    """Eight completed trials of the smooth function, all feasible."""
    return [
        Trial(
            id=i,
            parameters={"x0": a, "x1": b},
            state=TrialState.completed,
            observation=Observation(values={"yield": smooth(a, b)}),
        )
        for i, (a, b) in enumerate(POINTS)
    ]


def viewOver(
    problem: Problem,
    trials: list[Trial],
    *,
    history_version: int = 8,
    ask_index: int = 8,
    seed: int = 7,
) -> StudyStateView:
    """A view with an optimize goal, which the real acquisitions need."""
    return StudyStateView(
        problem=problem,
        goal=GOAL,
        trials=trials,
        history_version=history_version,
        ask_index=ask_index,
        random_sources=RngTree(seed),
    )


def policyFor(problem: Problem, **changes: Any) -> ComposedPolicy:
    """The composed policy of the default recipe for one objective, as a study builds it."""
    data: dict[str, Any] = {
        "type": "composed_v1",
        "design": {"type": "sobol_v1", "n_points": 6},
        "surrogate": {"type": "single_task_gp_v1"},
        "acquisition": {"type": "qlog_nei_v1"},
        "acquisition_optimizer": {"type": "botorch_mixed_v1"},
    }
    data.update(changes)
    resolved = resolveComponent(policyRegistry(), data)
    policy = resolved.entry.builder(
        resolved.config, problem=problem, goal=GOAL, runtime=RuntimeConfig()
    )
    assert isinstance(policy, ComposedPolicy)
    return policy


def pairs(suggestions: list[Any]) -> list[tuple[float, float]]:
    """The two coordinates of each suggestion."""
    return [(s.parameters["x0"], s.parameters["x1"]) for s in suggestions]


@pytest.fixture(scope="module")
def ask() -> tuple[ComposedPolicy, StudyStateView, list[Any]]:
    """One ask of three points from the default components, made once for the whole module."""
    problem = plane()
    policy = policyFor(problem)
    view = viewOver(problem, history())
    return policy, view, policy.suggest(view, 3)


class TestTheDefaultComponentsOnATwoDimensionalProblem:
    """The card's integration test: legal, feasible points from the real default components."""

    def test_it_returns_the_number_asked_for_from_the_model(self, ask: Any) -> None:
        _, _, suggestions = ask

        assert len(suggestions) == 3
        assert [s.phase for s in suggestions] == ["model"] * 3
        assert suggestions[0].metadata == {
            "phase": "model",
            "surrogate": "single_task_gp_v1",
            "acquisition": "qlog_nei_v1",
            "acquisition_optimizer": "botorch_mixed_v1",
        }

    def test_every_point_is_legal_for_the_problem(self, ask: Any) -> None:
        _, _, suggestions = ask

        for suggestion in suggestions:
            plane().validateParameterization(suggestion.parameters)

    def test_every_point_is_feasible_worked_out_by_hand(self, ask: Any) -> None:
        _, _, suggestions = ask

        for x0, x1 in pairs(suggestions):
            assert 0.0 <= x0 <= 1.0 and 0.0 <= x1 <= 1.0  # the bounds
            assert x0 + x1 <= 1.4 + SLACK  # the linear constraint
            assert x0 * x1 >= 0.05 - SLACK  # the nonlinear constraint

    def test_the_points_of_the_batch_complement_each_other(self, ask: Any) -> None:
        _, _, suggestions = ask

        distances = [math.dist(a, b) for a, b in itertools.combinations(pairs(suggestions), 2)]

        assert min(distances) > MIN_SPREAD

    def test_the_points_are_not_trials_that_were_already_observed(self, ask: Any) -> None:
        _, _, suggestions = ask

        assert not set(pairs(suggestions)) & set(POINTS)

    def test_the_same_seed_and_history_give_the_same_points_to_the_last_bit(
        self, ask: Any
    ) -> None:
        _, view, suggestions = ask

        again = policyFor(plane()).suggest(view, 3)

        assert pairs(again) == pairs(suggestions)

    def test_another_study_seed_gives_other_points(self, ask: Any) -> None:
        _, _, suggestions = ask

        other = policyFor(plane()).suggest(viewOver(plane(), history(), seed=8), 3)

        assert pairs(other) != pairs(suggestions)

    def test_the_policy_used_a_gaussian_process_fitted_to_the_history(self, ask: Any) -> None:
        policy, view, _ = ask

        surrogate = policy.surrogate(view)

        assert isinstance(surrogate, Surrogate)
        assert type(surrogate.model).__name__ == "SingleTaskGP"
        assert surrogate.status.n_observations == 8
        predicted = surrogate.predict([{"x0": a, "x1": b} for a, b in POINTS]).mean["yield"]
        errors = [abs(m - smooth(a, b)) for m, (a, b) in zip(predicted, POINTS, strict=True)]
        assert max(errors) < FIT_ERROR

    def test_the_surrogate_the_policy_gives_back_is_the_one_it_fitted_for_the_ask(
        self, ask: Any
    ) -> None:
        policy, view, _ = ask

        assert policy.surrogate(view) is policy.surrogate(view)
        assert (
            policy.surrogate_cache.misses == 1
        )  # the ask fitted it, and nothing fitted again
        assert policy.surrogate_cache.hits >= 1


class TestAPendingPointChangesTheAnswer:
    def test_the_next_point_is_not_the_one_that_is_being_evaluated(self) -> None:
        problem = plane()
        alone = policyFor(problem).suggest(viewOver(problem, history(), ask_index=9), 1)[0]
        pending = Trial(id=98, parameters=dict(alone.parameters), state=TrialState.pending)

        after = policyFor(problem).suggest(
            viewOver(problem, [*history(), pending], history_version=9, ask_index=9), 1
        )[0]

        move = math.dist(pairs([alone])[0], pairs([after])[0])
        assert move > MIN_MOVE_FOR_A_PENDING_POINT


class TestAnAcquisitionThatCannotUsePendingPoints:
    """The warning, with the real analytic acquisitions, and what the optimizer then does."""

    def policy(self, name: str) -> ComposedPolicy:
        return policyFor(
            plane(),
            acquisition={"type": name},
            acquisition_optimizer={"type": "botorch_relaxed_v1"},
        )

    @pytest.mark.parametrize("name", ["ucb_v1", "log_ei_v1"])
    def test_one_point_with_a_pending_trial_warns_and_returns_a_point(
        self, name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = plane()
        pending = Trial(id=98, parameters={"x0": 0.5, "x1": 0.5}, state=TrialState.pending)

        with caplog.at_level(logging.WARNING, logger="planexs"):
            (suggestion,) = self.policy(name).suggest(
                viewOver(problem, [*history(), pending], history_version=9), 1
            )

        problem.validateParameterization(suggestion.parameters)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert f"'{name}' does not support pending points" in warnings[0].getMessage()
        assert "1 trial(s) are pending" in warnings[0].getMessage()

    def test_a_batch_warns_and_then_the_optimizer_refuses_a_batch_it_cannot_build(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # The policy warns before it builds anything. Whether a batch can be built is the
        # optimizer's to say (roadmap task P5-12), and the relaxed optimizer says it cannot
        # without pending support, so the warning is followed by an error and not by points.
        with (
            caplog.at_level(logging.WARNING, logger="planexs"),
            pytest.raises(OptimizerError) as caught,
        ):
            self.policy("ucb_v1").suggest(viewOver(plane(), history()), 2)

        assert "2 points are asked for" in caplog.records[0].getMessage()
        assert "batch of more than one point cannot be built" in caught.value.message

    def test_a_single_point_with_nothing_pending_is_silent(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="planexs"):
            self.policy("ucb_v1").suggest(viewOver(plane(), history()), 1)

        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


class TestAnAcquisitionThatNeedsAReferenceSet:
    def test_the_set_is_drawn_and_the_points_are_legal_and_feasible(self) -> None:
        problem = plane()
        policy = policyFor(
            problem,
            acquisition={
                "type": "exploration_exploitation_v1",
                "alpha": 0.5,
                "n_reference_points": 64,
            },
            acquisition_optimizer={
                "type": "botorch_relaxed_v1",
                "num_restarts": 3,
                "raw_samples": 32,
            },
        )

        suggestions = policy.suggest(viewOver(problem, history()), 2)

        assert [s.phase for s in suggestions] == ["model", "model"]
        for suggestion in suggestions:
            problem.validateParameterization(suggestion.parameters)
        for x0, x1 in pairs(suggestions):
            assert x0 + x1 <= 1.4 + SLACK and x0 * x1 >= 0.05 - SLACK


class TestAMixedSpace:
    """An integer on a grid and an unordered categorical, with both kinds of constraint."""

    def test_the_points_are_legal_feasible_and_of_the_right_types(self) -> None:
        problem = constrainedProblem()  # x + y <= 12, x * y >= 4, n in 1..9, kind in a, b, c
        trials = [
            trialIn(
                TrialState.completed,
                i,
                None,
                x=2.0 + 0.4 * i,
                y=3.0,
                n=1 + i,
                kind="abc"[i % 3],
            )
            for i in range(6)
        ]
        policy = policyFor(
            problem,
            acquisition_optimizer={
                "type": "botorch_mixed_v1",
                "num_restarts": 2,
                "raw_samples": 16,
            },
        )

        suggestions = policy.suggest(
            viewOver(problem, trials, history_version=6, ask_index=6), 2
        )

        assert [s.phase for s in suggestions] == ["model", "model"]
        for suggestion in suggestions:
            problem.validateParameterization(suggestion.parameters)
            x, y = suggestion.parameters["x"], suggestion.parameters["y"]
            assert x + y <= 12.0 + SLACK and x * y >= 4.0 - SLACK
            assert type(suggestion.parameters["n"]) is int
            assert suggestion.parameters["kind"] in {"a", "b", "c"}
