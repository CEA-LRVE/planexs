"""Unit tests for the model phase of `ComposedPolicy` (roadmap task P6-04, specification 5.9,
FR10).

The policy is tested with a fake surrogate, a fake acquisition and a fake optimizer, registered
in the test (see `model_phase_fakes`), so that what is under test is the orchestration: the
order of the calls, what each component is handed, the switch to the model at
`model_phase_start`, the fallback to the design when the surrogate is not ready, and the
warning for an acquisition that cannot use pending points. The real components are in
`test_composed_policy_model_phase_real`.

The expectations are worked out from the problem, the view and the encoder (the columns of a
pending trial are checked against hand-computed unit coordinates) and never read back from the
policy. Every test uses `isolatedPolicyKind`: a registered name is permanent.
"""

from __future__ import annotations

import logging
import random
from typing import Any

import numpy as np
import pytest
import torch
from composed_policy_fakes import constrainedProblem, trialIn, viewOf
from model_phase_fakes import (
    ACQUISITION_CONTEXTS,
    ACQUISITIONS,
    BLIND,
    EVENTS,
    LIAR,
    LIAR_POINTS,
    OPTIMIZER_CALLS,
    REFERENCE,
    SCORE,
    SEARCH,
    SURROGATE,
    SURROGATE_CONTEXTS,
    defineModelFakes,
)

import planexs.acquisition
import planexs.designs
import planexs.optimizers
import planexs.policies
import planexs.surrogates  # noqa: F401
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.optimizers.OptimizerError import OptimizerError
from planexs.policies.ComposedPolicy import ComposedPolicy
from planexs.policies.ComposedPolicyConfig import ComposedPolicyConfig
from planexs.policies.policyRegistry import policyRegistry
from planexs.policies.registerPolicy import registerPolicy
from planexs.policies.StudyStateView import StudyStateView
from planexs.surrogates.Surrogate import Surrogate

NAME = "composed_v1"
POLICY_LOGGER = "planexs.policies.ComposedPolicy"
PHASE_LOGGER = "planexs.policies.ModelPhase"


@pytest.fixture
def kinds(isolatedPolicyKind: KindTable) -> KindTable:
    """The swapped kind table, with the fakes and the policy under test registered in it."""
    defineModelFakes()
    registerPolicy(
        NAME, config=ComposedPolicyConfig, description="A design, then a surrogate."
    )(ComposedPolicy)
    return isolatedPolicyKind


def mapping(**changes: Any) -> dict[str, Any]:
    """The configuration of a composed policy over the real sobol design and the fakes."""
    data: dict[str, Any] = {
        "type": NAME,
        "design": {"type": "sobol_v1", "n_points": 6},
        "surrogate": {"type": SURROGATE},
        "acquisition": {"type": SCORE},
        "acquisition_optimizer": {"type": SEARCH},
    }
    data.update(changes)
    return data


def build(
    problem: Problem, runtime: RuntimeConfig | None = None, **changes: Any
) -> ComposedPolicy:
    """Builds the policy the way a study does: resolve the mapping, then call the builder."""
    resolved = resolveComponent(policyRegistry(), mapping(**changes))
    policy = resolved.entry.builder(
        resolved.config,
        problem=problem,
        goal=viewOf(problem).goal,
        runtime=RuntimeConfig() if runtime is None else runtime,
    )
    assert isinstance(policy, ComposedPolicy)
    return policy


def completed(count: int, first_id: int = 0) -> list[Trial]:
    """`count` completed trials, each a different feasible point of the constrained problem
    (`x + y <= 12`, `x * y >= 4`).
    """
    return [
        trialIn(
            TrialState.completed, first_id + i, None, x=2.0 + 0.4 * i, y=3.0, n=3, kind="a"
        )
        for i in range(count)
    ]


def encoderOf(problem: Problem) -> SearchSpaceEncoder:
    """An encoder over the problem, as the policy makes its own."""
    return SearchSpaceEncoder(problem.search_space, RuntimeConfig())


def seeds(view: StudyStateView) -> dict[str, int]:
    """The seed that the view gives to each stream of the model phase."""
    return {
        path: view.seedFor(path)
        for path in (
            "policy.surrogate",
            "policy.acquisition",
            "policy.acquisition.reference_points",
            "policy.acquisition_optimizer",
        )
    }


# --------------------------------------------------------------------------------------------
# The switch at model_phase_start
# --------------------------------------------------------------------------------------------


class TestTheSwitchAtModelPhaseStart:
    """From `model_phase_start` completed trials on, the points come from the model."""

    def test_below_it_the_phase_is_design_and_no_model_component_is_touched(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        suggestions = build(problem, model_phase_start=4).suggest(
            viewOf(problem, completed(3)), 2
        )

        assert [s.phase for s in suggestions] == ["design", "design"]
        assert EVENTS == []

    def test_at_it_the_phase_is_model(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        suggestions = build(problem, model_phase_start=4).suggest(
            viewOf(problem, completed(4)), 2
        )

        assert [s.phase for s in suggestions] == ["model", "model"]
        assert EVENTS == ["surrogate", "acquisition", "optimizer"]

    def test_above_it_the_phase_is_model(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        suggestions = build(problem, model_phase_start=4).suggest(
            viewOf(problem, completed(9)), 1
        )

        assert [s.phase for s in suggestions] == ["model"]

    def test_the_default_start_is_the_number_of_points_of_the_design(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        policy = build(problem)  # the design has 6 points

        below = policy.suggest(viewOf(problem, completed(5)), 1)
        at = policy.suggest(viewOf(problem, completed(6), history_version=1), 1)

        assert (below[0].phase, at[0].phase) == ("design", "model")

    def test_a_start_of_one_means_the_model_from_the_first_observation(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        # A surrogate that can fit one observation, so that the start decides and not the fit.
        policy = build(
            problem, model_phase_start=1, surrogate={"type": SURROGATE, "min_observations": 1}
        )

        empty = policy.suggest(viewOf(problem), 1)
        one = policy.suggest(viewOf(problem, completed(1), history_version=1), 1)

        assert (empty[0].phase, one[0].phase) == ("design", "model")

    @pytest.mark.parametrize(
        "state", [TrialState.pending, TrialState.failed, TrialState.abandoned]
    )
    def test_a_trial_that_is_not_completed_does_not_count_towards_the_switch(
        self, kinds: KindTable, state: TrialState
    ) -> None:
        problem = constrainedProblem()
        others = [
            trialIn(state, 50 + i, None, x=5.0 + i, y=1.0, n=2, kind="b") for i in range(6)
        ]

        suggestions = build(problem, model_phase_start=4).suggest(
            viewOf(problem, completed(3) + others), 1
        )

        assert suggestions[0].phase == "design"
        assert EVENTS == []

    def test_data_that_was_attached_from_outside_counts_like_any_completed_trial(
        self, kinds: KindTable
    ) -> None:
        # A warm start (FR3): the history holds completed trials before the first ask, so the
        # very first ask is already in the model phase.
        problem = constrainedProblem()

        suggestions = build(problem, model_phase_start=5).suggest(
            viewOf(problem, completed(7), ask_index=0), 1
        )

        assert suggestions[0].phase == "model"

    def test_the_policy_goes_back_to_the_design_if_the_history_shrinks(
        self, kinds: KindTable
    ) -> None:
        # It decides from the view, and keeps no memory of an earlier phase.
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=4)

        later = policy.suggest(viewOf(problem, completed(5)), 1)
        earlier = policy.suggest(viewOf(problem, completed(2), history_version=9), 1)

        assert (later[0].phase, earlier[0].phase) == ("model", "design")


class TestEachSuggestionSaysWhichPhaseMadeIt:
    def test_a_model_suggestion_names_the_phase_and_the_three_components(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        (suggestion,) = build(problem, model_phase_start=3).suggest(
            viewOf(problem, completed(3)), 1
        )

        assert suggestion.metadata == {
            "phase": "model",
            "surrogate": SURROGATE,
            "acquisition": SCORE,
            "acquisition_optimizer": SEARCH,
        }
        assert suggestion.phase == "model"

    def test_a_design_suggestion_still_names_the_phase_and_the_design(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        (suggestion,) = build(problem, model_phase_start=3).suggest(
            viewOf(problem, completed(1)), 1
        )

        assert suggestion.metadata == {"phase": "design", "design": "sobol_v1"}


# --------------------------------------------------------------------------------------------
# The orchestration: order, and what each component is handed
# --------------------------------------------------------------------------------------------


class TestTheOrderOfTheCalls:
    def test_the_surrogate_is_fitted_then_the_acquisition_built_then_the_optimizer_run(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3)), 2)

        assert EVENTS == ["surrogate", "acquisition", "optimizer"]

    def test_each_component_is_called_once_for_an_ask_whatever_its_size(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3)), 5)

        assert (
            len(SURROGATE_CONTEXTS) == len(ACQUISITION_CONTEXTS) == len(OPTIMIZER_CALLS) == 1
        )

    def test_the_optimizer_is_asked_for_the_number_of_points_the_caller_asked_for(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        suggestions = build(problem, model_phase_start=3).suggest(
            viewOf(problem, completed(3)), 4
        )

        assert len(suggestions) == 4
        assert OPTIMIZER_CALLS[0][1] == 4

    def test_the_acquisition_is_built_on_the_surrogate_that_was_fitted(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3)), 1)

        surrogate = ACQUISITION_CONTEXTS[0].surrogate
        assert isinstance(surrogate, Surrogate)
        assert surrogate.status.n_observations == 3

    def test_the_optimizer_maximizes_the_very_acquisition_the_builder_returned(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3)), 1)

        assert OPTIMIZER_CALLS[0][0].acquisition is ACQUISITIONS[0]


class TestWhatTheSurrogateIsFittedOn:
    def test_it_is_fitted_on_the_completed_trials_only_in_the_order_of_the_history(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        trials = [
            *completed(2),
            trialIn(TrialState.failed, 10, None, x=6.0, y=1.0, n=2, kind="c"),
            trialIn(TrialState.pending, 11, None, x=7.0, y=1.0, n=2, kind="c"),
            *completed(2, first_id=20),
            trialIn(TrialState.abandoned, 12, None, x=8.0, y=1.0, n=2, kind="c"),
        ]

        build(problem, model_phase_start=4).suggest(viewOf(problem, trials), 1)

        (context,) = SURROGATE_CONTEXTS
        encoder = encoderOf(problem)
        expected = torch.stack(
            [
                encoder.encodeParameters(t.parameters)
                for t in trials
                if t.observation is not None
            ]
        )
        assert context.n_observations == 4
        assert torch.equal(context.train_inputs, expected)

    def test_the_outcomes_are_those_of_the_problem_in_its_order(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3)), 1)

        (context,) = SURROGATE_CONTEXTS
        assert list(context.outcome_names) == [o.name for o in problem.outcomes]
        assert context.train_outcomes.flatten().tolist() == [0.0, 1.0, 2.0]  # yield = trial id

    def test_the_fit_is_made_with_the_precision_of_the_study(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        runtime = RuntimeConfig(dtype="float32")

        build(problem, runtime, model_phase_start=3).suggest(viewOf(problem, completed(3)), 1)

        assert SURROGATE_CONTEXTS[0].train_inputs.dtype == torch.float32


class TestPendingPointsArePassedThrough:
    """FR10: the points being evaluated reach the acquisition and the optimizer."""

    def pending(self) -> list[Trial]:
        return [
            trialIn(TrialState.pending, 30, None, x=4.0, y=3.0, n=3, kind="a"),
            trialIn(TrialState.pending, 31, None, x=6.0, y=2.0, n=5, kind="c"),
        ]

    def test_the_acquisition_is_given_the_pending_trials_encoded(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        pending = self.pending()

        build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3) + pending), 1)

        encoder = encoderOf(problem)
        expected = torch.stack([encoder.encodeParameters(t.parameters) for t in pending])
        given = ACQUISITION_CONTEXTS[0].pending_points
        assert given is not None
        assert torch.equal(given, expected)

    def test_the_encoding_is_the_unit_coordinates_of_the_trial_worked_out_by_hand(
        self, kinds: KindTable
    ) -> None:
        # x = 4 of [0, 10], y = 3 of [0, 10], n = 3 of the integers 1..9, kind a of a, b, c.
        problem = constrainedProblem()
        pending = [trialIn(TrialState.pending, 30, None, x=4.0, y=3.0, n=3, kind="a")]

        build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3) + pending), 1)

        row = ACQUISITION_CONTEXTS[0].pending_points
        assert row is not None
        encoder = encoderOf(problem)
        column = {e.name: e.column for e in encoder.encodings}
        assert row.shape == (1, encoder.n_columns)
        assert row[0, column["x"]].item() == pytest.approx(0.4)
        assert row[0, column["y"]].item() == pytest.approx(0.3)
        assert row[0, column["n"]].item() == pytest.approx(0.25)

    def test_the_optimizer_is_given_the_same_pending_points(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        build(problem, model_phase_start=3).suggest(
            viewOf(problem, completed(3) + self.pending()), 2
        )

        given = ACQUISITION_CONTEXTS[0].pending_points
        passed = OPTIMIZER_CALLS[0][0].pending_points
        assert given is not None and passed is not None
        assert torch.equal(given, passed)

    def test_the_pending_points_are_in_the_order_the_trials_were_made(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        pending = self.pending()

        build(problem, model_phase_start=3).suggest(
            viewOf(problem, completed(3) + pending[::-1]), 1
        )

        # The view lists trials in the order of the history, as it was given.
        given = ACQUISITION_CONTEXTS[0].pending_points
        encoder = encoderOf(problem)
        assert given is not None
        assert torch.equal(
            given, torch.stack([encoder.encodeParameters(t.parameters) for t in pending[::-1]])
        )

    def test_nothing_pending_means_none_and_not_an_empty_tensor(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3)), 1)

        assert ACQUISITION_CONTEXTS[0].pending_points is None
        assert OPTIMIZER_CALLS[0][0].pending_points is None

    @pytest.mark.parametrize(
        "state", [TrialState.failed, TrialState.abandoned, TrialState.completed]
    )
    def test_a_trial_that_is_not_pending_is_not_passed_as_pending(
        self, kinds: KindTable, state: TrialState
    ) -> None:
        problem = constrainedProblem()
        other = trialIn(state, 40, None, x=6.0, y=2.0, n=5, kind="c")

        build(problem, model_phase_start=3).suggest(viewOf(problem, [*completed(3), other]), 1)

        assert ACQUISITION_CONTEXTS[0].pending_points is None

    def test_a_pending_point_with_a_conditional_gap_or_a_derived_value_still_encodes(
        self, kinds: KindTable
    ) -> None:
        # The parameterization of a trial is what a decode gave: it holds every parameter.
        problem = constrainedProblem()
        encoder = encoderOf(problem)
        decoded = encoder.decode(encoder.encodeParameters(self.pending()[0].parameters))
        pending = [trialIn(TrialState.pending, 30, None, **decoded)]

        build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3) + pending), 1)

        assert ACQUISITION_CONTEXTS[0].pending_points is not None


class TestTheGoalAndTheConstraintsReachTheComponents:
    def test_the_acquisition_is_built_for_the_goal_of_the_view(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        view = viewOf(problem, completed(3))

        build(problem, model_phase_start=3).suggest(view, 1)

        assert ACQUISITION_CONTEXTS[0].goal is view.goal

    def test_the_optimizer_gets_the_encoder_and_the_constraints_of_the_problem(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3)), 1)

        context = OPTIMIZER_CALLS[0][0]
        encoder = encoderOf(problem)
        assert context.encoder.n_columns == encoder.n_columns
        assert context.constraints.has_constraints
        # x + y <= 12 and x * y >= 4: a point that satisfies both is feasible on the encoding,
        # and a point that breaks either is not.
        inside = encoder.encodeParameters({"x": 4.0, "y": 3.0, "n": 3, "kind": "a"})
        too_big = encoder.encodeParameters({"x": 9.0, "y": 9.0, "n": 3, "kind": "a"})
        too_small = encoder.encodeParameters({"x": 0.5, "y": 0.5, "n": 3, "kind": "a"})
        assert bool(context.constraints.isFeasible(inside.unsqueeze(0)).all())
        assert not bool(context.constraints.isFeasible(too_big.unsqueeze(0)).any())
        assert not bool(context.constraints.isFeasible(too_small.unsqueeze(0)).any())


class TestTheReferenceSet:
    """An acquisition that asks for a reference set is given one, drawn with the feasible
    sampler; one that does not is given none.
    """

    def test_one_that_asks_for_it_gets_a_set_of_the_size_its_configuration_gives(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        policy = build(
            problem,
            model_phase_start=3,
            acquisition={"type": REFERENCE, "n_reference_points": 12},
        )

        policy.suggest(viewOf(problem, completed(3)), 1)

        reference = ACQUISITION_CONTEXTS[0].reference_points
        assert reference is not None
        assert reference.shape == (12, encoderOf(problem).n_columns)

    def test_every_point_of_the_set_is_in_the_unit_cube_and_satisfies_the_constraints(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        policy = build(
            problem,
            model_phase_start=3,
            acquisition={"type": REFERENCE, "n_reference_points": 20},
        )

        policy.suggest(viewOf(problem, completed(3)), 1)

        reference = ACQUISITION_CONTEXTS[0].reference_points
        assert reference is not None
        assert bool(((reference >= 0.0) & (reference <= 1.0)).all())
        encoder = encoderOf(problem)
        for row in reference:
            problem.validateParameterization(encoder.decode(row))  # feasible on natural values

    def test_one_that_does_not_ask_for_it_is_given_none(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3)), 1)

        assert ACQUISITION_CONTEXTS[0].reference_points is None

    def test_the_set_is_the_same_for_the_same_ask_and_changes_with_the_ask(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        policy = build(
            problem,
            model_phase_start=3,
            acquisition={"type": REFERENCE, "n_reference_points": 8},
        )

        policy.suggest(viewOf(problem, completed(3), ask_index=4), 1)
        policy.suggest(viewOf(problem, completed(3), ask_index=4), 1)
        policy.suggest(viewOf(problem, completed(3), ask_index=5), 1)

        first, again, other = (c.reference_points for c in ACQUISITION_CONTEXTS)
        assert first is not None and again is not None and other is not None
        assert torch.equal(first, again)
        assert not torch.equal(first, other)


# --------------------------------------------------------------------------------------------
# What comes back
# --------------------------------------------------------------------------------------------


class TestTheSuggestions:
    def test_they_are_the_decoded_points_of_the_optimizer_in_its_order(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        encoder = encoderOf(problem)

        suggestions = build(problem, model_phase_start=3).suggest(
            viewOf(problem, completed(3)), 4
        )

        # What the fake optimizer returned is not recorded, but it draws feasible snapped
        # points, so decoding then encoding then decoding is the identity on each.
        for suggestion in suggestions:
            assert encoder.decode(encoder.encodeParameters(suggestion.parameters)) == (
                suggestion.parameters
            )

    def test_every_one_is_legal_and_feasible_for_the_problem(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3)

        for ask in range(6):
            for suggestion in policy.suggest(viewOf(problem, completed(3), ask_index=ask), 3):
                problem.validateParameterization(suggestion.parameters)
                x, y = suggestion.parameters["x"], suggestion.parameters["y"]
                assert x + y <= 12.0 + 1e-6  # the linear constraint, worked out by hand
                assert x * y >= 4.0 - 1e-6  # the nonlinear one

    def test_the_integer_and_the_categorical_come_back_as_their_own_types(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        suggestions = build(problem, model_phase_start=3).suggest(
            viewOf(problem, completed(3)), 6
        )

        assert all(type(s.parameters["n"]) is int for s in suggestions)
        assert all(s.parameters["kind"] in {"a", "b", "c"} for s in suggestions)

    def test_the_list_has_the_number_asked_for(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3)

        for n in (1, 2, 7):
            assert (
                len(policy.suggest(viewOf(problem, completed(3), history_version=n), n)) == n
            )


class TestAPointTheProblemRefusesIsNotReturned:
    """The phase checks what the optimizer returns against the problem."""

    def liar(self, problem: Problem, **parameters: Any) -> ComposedPolicy:
        encoder = encoderOf(problem)
        LIAR_POINTS.clear()
        LIAR_POINTS.append(encoder.encodeParameters(parameters))
        return build(problem, model_phase_start=3, acquisition_optimizer={"type": LIAR})

    def test_a_point_that_breaks_a_constraint_is_an_error_that_names_the_optimizer(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        policy = self.liar(problem, x=9.0, y=9.0, n=3, kind="a")  # x + y = 18 > 12

        with pytest.raises(OptimizerError) as caught:
            policy.suggest(viewOf(problem, completed(3)), 1)

        assert LIAR in caught.value.message
        assert "the problem refuses it" in caught.value.message
        assert caught.value.component == f"acquisition_optimizer '{LIAR}'"
        assert caught.value.field_path == "points"

    def test_the_error_says_which_point_it_was(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        encoder = encoderOf(problem)
        policy = build(problem, model_phase_start=3, acquisition_optimizer={"type": LIAR})
        LIAR_POINTS.clear()
        LIAR_POINTS.extend(
            [
                encoder.encodeParameters({"x": 4.0, "y": 3.0, "n": 3, "kind": "a"}),
                encoder.encodeParameters({"x": 0.5, "y": 0.5, "n": 3, "kind": "a"}),  # x*y < 4
            ]
        )

        with pytest.raises(OptimizerError, match="returned the point 1"):
            policy.suggest(viewOf(problem, completed(3)), 2)

    def test_a_point_that_the_problem_accepts_is_returned(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = self.liar(problem, x=4.0, y=3.0, n=3, kind="a")

        (suggestion,) = policy.suggest(viewOf(problem, completed(3)), 1)

        assert suggestion.parameters["x"] == pytest.approx(4.0)
        assert suggestion.parameters["kind"] == "a"


# --------------------------------------------------------------------------------------------
# The cache
# --------------------------------------------------------------------------------------------


class TestTheSurrogateComesThroughTheCache:
    def test_asking_again_for_an_unchanged_history_does_not_fit_again(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3)
        trials = completed(3)

        policy.suggest(viewOf(problem, trials, ask_index=0, history_version=5), 1)
        policy.suggest(viewOf(problem, trials, ask_index=1, history_version=5), 1)
        policy.suggest(viewOf(problem, trials, ask_index=2, history_version=5), 2)

        assert len(SURROGATE_CONTEXTS) == 1
        assert len(ACQUISITION_CONTEXTS) == len(OPTIMIZER_CALLS) == 3  # these are per ask
        assert (policy.surrogate_cache.hits, policy.surrogate_cache.misses) == (2, 1)

    def test_a_changed_history_is_fitted_again(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3)

        policy.suggest(viewOf(problem, completed(3), history_version=1), 1)
        policy.suggest(viewOf(problem, completed(4), history_version=2), 1)

        assert [c.n_observations for c in SURROGATE_CONTEXTS] == [3, 4]

    def test_the_acquisition_of_each_ask_is_built_on_the_cached_surrogate(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3)
        trials = completed(3)

        policy.suggest(viewOf(problem, trials, ask_index=0, history_version=5), 1)
        policy.suggest(viewOf(problem, trials, ask_index=1, history_version=5), 1)

        first, second = (c.surrogate for c in ACQUISITION_CONTEXTS)
        assert first is second

    def test_the_policy_gives_back_the_very_surrogate_it_used(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3)
        view = viewOf(problem, completed(3), history_version=5)

        policy.suggest(view, 1)

        assert policy.surrogate(view) is ACQUISITION_CONTEXTS[0].surrogate
        assert len(SURROGATE_CONTEXTS) == 1  # asking for it did not fit again

    def test_each_policy_has_a_cache_of_its_own(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        first = build(problem, model_phase_start=3)
        second = build(problem, model_phase_start=3)

        assert first.surrogate_cache is not second.surrogate_cache

    def test_a_surrogate_that_was_not_ready_is_not_stored(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = build(
            problem, model_phase_start=2, surrogate={"type": SURROGATE, "min_observations": 4}
        )

        policy.suggest(viewOf(problem, completed(3), history_version=1), 1)  # not ready
        later = policy.suggest(viewOf(problem, completed(4), history_version=2), 1)

        assert later[0].phase == "model"
        assert [c.n_observations for c in SURROGATE_CONTEXTS] == [3, 4]


class TestTheSurrogateOfThePolicy:
    """`ComposedPolicy.surrogate`: how a caller reaches the model the policy uses (5.13)."""

    def test_it_is_a_surrogate_fitted_to_the_history_of_the_view(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        surrogate = build(problem).surrogate(viewOf(problem, completed(3)))

        assert isinstance(surrogate, Surrogate)
        assert surrogate.status.n_observations == 3

    def test_it_does_not_look_at_model_phase_start(self, kinds: KindTable) -> None:
        # The design phase would still apply for 2 completed trials of 6, but the surrogate can
        # be fitted, and a caller who asks for the model gets it.
        problem = constrainedProblem()

        surrogate = build(problem, model_phase_start=6).surrogate(
            viewOf(problem, completed(2))
        )

        assert surrogate.status.n_observations == 2

    def test_a_history_that_is_too_short_raises_model_not_ready(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        policy = build(problem, surrogate={"type": SURROGATE, "min_observations": 5})

        with pytest.raises(ModelNotReadyError):
            policy.surrogate(viewOf(problem, completed(3)))


# --------------------------------------------------------------------------------------------
# The fallback to the design
# --------------------------------------------------------------------------------------------


class TestWhenTheSurrogateIsNotReady:
    """A surrogate that needs more observations than `model_phase_start` gives it."""

    def policy(self, problem: Problem, **changes: Any) -> ComposedPolicy:
        return build(
            problem,
            model_phase_start=3,
            surrogate={"type": SURROGATE, "min_observations": 5},
            **changes,
        )

    def test_the_points_come_from_the_design_and_say_so(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        suggestions = self.policy(problem).suggest(viewOf(problem, completed(4)), 3)

        assert [s.phase for s in suggestions] == ["design"] * 3
        assert [s.metadata["design"] for s in suggestions] == ["sobol_v1"] * 3

    def test_the_acquisition_and_the_optimizer_are_not_touched(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        self.policy(problem).suggest(viewOf(problem, completed(4)), 3)

        assert EVENTS == ["surrogate"]  # it was asked, said it was not ready, and that was all

    def test_the_fallback_points_are_legal_and_feasible(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        suggestions = self.policy(problem).suggest(viewOf(problem, completed(4)), 5)

        for suggestion in suggestions:
            problem.validateParameterization(suggestion.parameters)

    def test_the_fallback_is_logged_as_a_warning_that_says_why(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()

        with caplog.at_level(logging.INFO, logger="planexs"):
            self.policy(problem).suggest(viewOf(problem, completed(4), ask_index=7), 3)

        (record,) = [
            r
            for r in caplog.records
            if r.name == POLICY_LOGGER and r.levelno == logging.WARNING
        ]
        message = record.getMessage()
        assert "policy 'composed_v1'" in message
        assert "ask 7" in message
        assert "4 completed trial(s)" in message
        assert "model_phase_start=3" in message
        assert f"'{SURROGATE}' is not ready" in message
        assert "needs 5 observations and was given 4" in message  # what the surrogate said
        assert "'sobol_v1'" in message

    def test_the_ask_is_still_logged_at_info_as_a_design_phase_ask(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()

        with caplog.at_level(logging.INFO, logger="planexs"):
            self.policy(problem).suggest(viewOf(problem, completed(4)), 3)

        (info,) = [
            r for r in caplog.records if r.name == POLICY_LOGGER and r.levelno == logging.INFO
        ]
        assert "phase design" in info.getMessage()

    def test_with_enough_data_the_next_ask_is_in_the_model_phase(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        policy = self.policy(problem)

        before = policy.suggest(viewOf(problem, completed(4), history_version=1), 1)
        after = policy.suggest(viewOf(problem, completed(5), history_version=2), 1)

        assert (before[0].phase, after[0].phase) == ("design", "model")

    def test_below_model_phase_start_nothing_is_warned_about(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()

        with caplog.at_level(logging.INFO, logger="planexs"):
            self.policy(problem).suggest(viewOf(problem, completed(2)), 1)

        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert EVENTS == []  # the surrogate was not even asked

    def test_the_fallback_still_avoids_the_trials_the_design_phase_avoids(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        pending = [trialIn(TrialState.pending, 30, None, x=4.0, y=3.0, n=3, kind="a")]
        policy = self.policy(problem)

        suggestions = policy.suggest(viewOf(problem, completed(4) + pending), 4)

        assert all(
            s.parameters
            != {"x": 4.0, "y": 3.0, "n": 3, "kind": "a", **{}}  # the pending parameterization
            for s in suggestions
        )


class TestOnlyTheSurrogateNotBeingReadyIsAFallback:
    """`ModelNotReadyError` from the surrogate is "not yet". Anything else is a failure."""

    def test_the_same_error_from_the_acquisition_is_not_swallowed(
        self, kinds: KindTable
    ) -> None:
        from model_phase_fakes import schema

        from planexs.acquisition.AbstractAcquisitionBuilder import AbstractAcquisitionBuilder
        from planexs.acquisition.registerAcquisition import registerAcquisition

        @registerAcquisition("raising_v1", config=schema("raising_v1"), description="Raises.")
        class Raising(AbstractAcquisitionBuilder[Any]):
            def build(self, context: Any) -> Any:
                raise ModelNotReadyError("this one is not the surrogate")

        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3, acquisition={"type": "raising_v1"})

        with pytest.raises(ModelNotReadyError, match="not the surrogate"):
            policy.suggest(viewOf(problem, completed(3)), 1)

    def test_another_error_from_the_surrogate_is_not_swallowed(self, kinds: KindTable) -> None:
        from model_phase_fakes import schema

        from planexs.surrogates.AbstractSurrogateBuilder import AbstractSurrogateBuilder
        from planexs.surrogates.registerSurrogate import registerSurrogate

        @registerSurrogate("broken_v1", config=schema("broken_v1"), description="Fails.")
        class Broken(AbstractSurrogateBuilder[Any]):
            def build(self, context: Any) -> Any:
                raise RuntimeError("the fit diverged")

        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3, surrogate={"type": "broken_v1"})

        with pytest.raises(RuntimeError, match="the fit diverged"):
            policy.suggest(viewOf(problem, completed(3)), 1)

    def test_an_error_from_the_optimizer_is_not_swallowed(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3, acquisition_optimizer={"type": LIAR})
        # no points set: the liar fails with its own error, which is not a fallback either

        with pytest.raises(Exception) as caught:
            policy.suggest(viewOf(problem, completed(3)), 1)

        assert not isinstance(caught.value, ModelNotReadyError)


# --------------------------------------------------------------------------------------------
# The warning for an acquisition that cannot use pending points
# --------------------------------------------------------------------------------------------


class TestAnAcquisitionThatCannotUsePendingPoints:
    """The tag `pending:supported` is what an acquisition declares; without it the points that
    are being evaluated, or chosen earlier in the batch, are not in the score of the next.
    """

    def blind(self, problem: Problem) -> ComposedPolicy:
        return build(problem, model_phase_start=3, acquisition={"type": BLIND})

    def warnings(self, caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
        return [
            r
            for r in caplog.records
            if r.name == PHASE_LOGGER and r.levelno == logging.WARNING
        ]

    def pending(self, count: int = 2) -> list[Trial]:
        return [
            trialIn(TrialState.pending, 30 + i, None, x=4.0 + i, y=3.0, n=3, kind="a")
            for i in range(count)
        ]

    def test_pending_trials_make_it_warn(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()

        with caplog.at_level(logging.INFO, logger="planexs"):
            self.blind(problem).suggest(
                viewOf(problem, completed(3) + self.pending(2), ask_index=6), 1
            )

        (record,) = self.warnings(caplog)
        message = record.getMessage()
        assert "policy 'composed_v1'" in message
        assert "ask 6" in message
        assert f"'{BLIND}' does not support pending points" in message
        assert "2 trial(s) are pending" in message
        assert "points are asked for" not in message

    def test_a_batch_makes_it_warn_even_with_nothing_pending(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()

        with caplog.at_level(logging.INFO, logger="planexs"):
            self.blind(problem).suggest(viewOf(problem, completed(3)), 3)

        (record,) = self.warnings(caplog)
        message = record.getMessage()
        assert "3 points are asked for" in message
        assert "pending" in message and "are pending" not in message

    def test_both_reasons_are_given_in_one_warning(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()

        with caplog.at_level(logging.INFO, logger="planexs"):
            self.blind(problem).suggest(viewOf(problem, completed(3) + self.pending(1)), 4)

        (record,) = self.warnings(caplog)
        assert "1 trial(s) are pending and 4 points are asked for" in record.getMessage()

    def test_one_point_with_nothing_pending_is_not_a_problem(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()

        with caplog.at_level(logging.INFO, logger="planexs"):
            self.blind(problem).suggest(viewOf(problem, completed(3)), 1)

        assert self.warnings(caplog) == []

    def test_it_goes_on_and_returns_the_suggestions(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        suggestions = self.blind(problem).suggest(
            viewOf(problem, completed(3) + self.pending(2)), 3
        )

        assert [s.phase for s in suggestions] == ["model"] * 3
        assert EVENTS == ["surrogate", "acquisition", "optimizer"]

    def test_the_pending_points_are_passed_to_the_builder_all_the_same(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        self.blind(problem).suggest(viewOf(problem, completed(3) + self.pending(2)), 1)

        pending = ACQUISITION_CONTEXTS[0].pending_points
        assert pending is not None and pending.shape[0] == 2

    def test_one_that_supports_them_never_warns(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3, acquisition={"type": SCORE})

        with caplog.at_level(logging.INFO, logger="planexs"):
            policy.suggest(viewOf(problem, completed(3) + self.pending(3)), 5)

        assert self.warnings(caplog) == []

    def test_the_warning_is_once_for_each_ask(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()
        policy = self.blind(problem)

        with caplog.at_level(logging.INFO, logger="planexs"):
            for ask in range(3):
                policy.suggest(
                    viewOf(problem, completed(3), ask_index=ask, history_version=1), 2
                )

        assert len(self.warnings(caplog)) == 3

    def test_the_design_phase_does_not_warn_about_an_acquisition_it_does_not_use(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()

        with caplog.at_level(logging.INFO, logger="planexs"):
            self.blind(problem).suggest(viewOf(problem, completed(1) + self.pending(2)), 3)

        assert self.warnings(caplog) == []

    def test_the_declaration_is_the_one_in_the_registry_entry(self, kinds: KindTable) -> None:
        from planexs.acquisition.acquisitionRegistry import acquisitionRegistry

        registry = acquisitionRegistry()

        assert "pending:supported" in registry.lookup(SCORE).supports
        assert "pending:supported" not in registry.lookup(BLIND).supports


# --------------------------------------------------------------------------------------------
# Randomness
# --------------------------------------------------------------------------------------------


def globalRandomState() -> tuple[Any, ...]:
    """A snapshot of the three global random states."""
    return (random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state().clone())


class TestEveryComponentHasAStreamOfItsOwn:
    def test_each_generator_is_seeded_from_the_view_for_the_path_of_its_component(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        view = viewOf(problem, completed(3), ask_index=4, seed=11)

        build(problem, model_phase_start=3).suggest(view, 1)

        expected = seeds(view)
        assert SURROGATE_CONTEXTS[0].generator.initial_seed() == expected["policy.surrogate"]
        assert (
            ACQUISITION_CONTEXTS[0].generator.initial_seed() == expected["policy.acquisition"]
        )
        assert (
            OPTIMIZER_CALLS[0][0].generator.initial_seed()
            == expected["policy.acquisition_optimizer"]
        )

    def test_the_reference_set_is_drawn_from_a_stream_of_its_own(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        view = viewOf(problem, completed(3), ask_index=4, seed=11)
        policy = build(
            problem,
            model_phase_start=3,
            acquisition={"type": REFERENCE, "n_reference_points": 8},
        )
        policy.suggest(view, 1)
        from planexs.encoding.EncodedConstraints import EncodedConstraints
        from planexs.encoding.sampleFeasibleEncoded import sampleFeasibleEncoded

        encoder = encoderOf(problem)
        constraints = EncodedConstraints(problem.search_space, encoder)

        expected = sampleFeasibleEncoded(
            encoder, constraints, 8, seed=view.seedFor("policy.acquisition.reference_points")
        )

        reference = ACQUISITION_CONTEXTS[0].reference_points
        assert reference is not None
        assert torch.equal(reference, expected)

    def test_the_four_streams_are_four_different_seeds(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        view = viewOf(problem, completed(3), ask_index=4, seed=11)

        assert len(set(seeds(view).values())) == 4

    def test_a_different_ask_gives_the_acquisition_and_the_optimizer_other_streams(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3)

        policy.suggest(viewOf(problem, completed(3), ask_index=1, history_version=1), 1)
        policy.suggest(viewOf(problem, completed(3), ask_index=2, history_version=1), 1)

        first, second = ACQUISITION_CONTEXTS
        assert first.generator.initial_seed() != second.generator.initial_seed()
        a, b = OPTIMIZER_CALLS
        assert a[0].generator.initial_seed() != b[0].generator.initial_seed()

    def test_a_cached_fit_was_made_on_the_stream_of_the_ask_that_built_it(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3)
        first = viewOf(problem, completed(3), ask_index=1, history_version=1)

        policy.suggest(first, 1)
        policy.suggest(viewOf(problem, completed(3), ask_index=2, history_version=1), 1)

        (context,) = SURROGATE_CONTEXTS  # fitted once, at the first ask
        assert context.generator.initial_seed() == first.seedFor("policy.surrogate")


class TestDeterminism:
    def test_the_same_study_seed_history_and_ask_give_the_same_suggestions(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        first = build(problem, model_phase_start=3).suggest(
            viewOf(problem, completed(3), ask_index=2, seed=5), 4
        )
        second = build(problem, model_phase_start=3).suggest(
            viewOf(problem, completed(3), ask_index=2, seed=5), 4
        )

        assert [s.parameters for s in first] == [s.parameters for s in second]

    def test_another_seed_gives_other_suggestions(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        first = build(problem, model_phase_start=3).suggest(
            viewOf(problem, completed(3), seed=5), 4
        )
        second = build(problem, model_phase_start=3).suggest(
            viewOf(problem, completed(3), seed=6), 4
        )

        assert [s.parameters for s in first] != [s.parameters for s in second]

    def test_no_global_random_state_is_read_or_moved(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3)
        before = globalRandomState()

        policy.suggest(
            viewOf(
                problem,
                [
                    *completed(3),
                    trialIn(TrialState.pending, 30, None, x=4.0, y=3.0, n=3, kind="a"),
                ],
            ),
            3,
        )

        after = globalRandomState()
        assert after[0] == before[0]
        assert np.array_equal(after[1], before[1])
        assert torch.equal(after[2], before[2])

    def test_the_result_does_not_depend_on_the_global_random_state(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        torch.manual_seed(1)
        random.seed(1)
        first = build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3)), 3)
        torch.manual_seed(999)
        random.seed(999)
        second = build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3)), 3)

        assert [s.parameters for s in first] == [s.parameters for s in second]


# --------------------------------------------------------------------------------------------
# Logging, state, and the registry
# --------------------------------------------------------------------------------------------


class TestLogging:
    def test_a_model_ask_logs_the_phase_and_the_three_components_at_info(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3)

        with caplog.at_level(logging.INFO, logger="planexs"):
            policy.suggest(viewOf(problem, completed(3), ask_index=3), 4)

        (record,) = [r for r in caplog.records if r.name == POLICY_LOGGER]
        assert record.levelno == logging.INFO
        message = record.getMessage()
        assert "policy 'composed_v1'" in message
        assert "ask 3" in message
        assert "phase model" in message
        assert f"surrogate '{SURROGATE}'" in message
        assert f"acquisition '{SCORE}'" in message
        assert f"acquisition_optimizer '{SEARCH}'" in message
        assert "4 suggestion(s)" in message

    def test_a_clean_model_ask_logs_no_warning(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()

        with caplog.at_level(logging.INFO, logger="planexs"):
            build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3)), 1)

        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    def test_a_refused_number_logs_nothing_and_touches_no_component(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()

        with caplog.at_level(logging.INFO, logger="planexs"), pytest.raises(ConfigError):
            build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3)), 0)

        assert not [r for r in caplog.records if r.name.startswith(POLICY_LOGGER)]
        assert EVENTS == []


class TestTheStateOfThePolicy:
    def test_a_model_ask_leaves_no_state_to_export(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3)

        policy.suggest(viewOf(problem, completed(3)), 2)

        assert policy.exportState() == {}

    def test_importing_the_empty_state_still_works(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = build(problem, model_phase_start=3)

        policy.importState({})
        suggestions = policy.suggest(viewOf(problem, completed(3)), 1)

        assert suggestions[0].phase == "model"


class TestTheComponentsComeFromTheRegistries:
    """No concrete component is imported to make a choice (specification 3.3)."""

    def test_the_surrogate_acquisition_and_optimizer_are_the_registered_ones(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        build(problem, model_phase_start=3).suggest(viewOf(problem, completed(3)), 1)

        # Only entries registered by name in the test can have recorded anything.
        assert EVENTS == ["surrogate", "acquisition", "optimizer"]

    def test_another_registered_name_changes_what_is_called(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = build(
            problem,
            model_phase_start=3,
            acquisition={"type": REFERENCE, "n_reference_points": 4},
        )

        policy.suggest(viewOf(problem, completed(3)), 1)

        assert ACQUISITION_CONTEXTS[0].reference_points is not None  # the other builder ran
