"""Unit tests for the design phase of `ComposedPolicy` (roadmap task P6-03, specification 5.9).

The policy is tested with the real `sobol_v1` design wherever the card asks for it, and with a
recording design that stands for a plugin's where the test is about what the policy asks of its
design. The other three components of the configuration are real (a surrogate, an acquisition)
or a fake (no optimizer is registered before roadmap task P5-12); the design phase uses none of
them. Every test that registers something uses `isolatedPolicyKind`.
"""

from __future__ import annotations

import logging
import random
from typing import Any

import numpy as np
import pytest
import torch
from composed_policy_fakes import (
    CALLS,
    constrainedProblem,
    defineFakeOptimizer,
    definePlugDesign,
    finiteProblem,
    goal,
    levelsOf,
    problemOver,
    tinyRegionProblem,
    trialIn,
    viewOf,
)

import planexs.acquisition
import planexs.designs
import planexs.optimizers
import planexs.policies
import planexs.surrogates  # noqa: F401
from planexs import Categorical, Real, SearchSpace
from planexs.core.checkCompatibility import checkCompatibility
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Problem import Problem
from planexs.domain.TrialState import TrialState
from planexs.encoding.EncodedConstraints import EncodedConstraints
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.policies.AbstractPolicy import AbstractPolicy
from planexs.policies.ComposedPolicy import ComposedPolicy
from planexs.policies.ComposedPolicyConfig import ComposedPolicyConfig
from planexs.policies.policyRegistry import policyRegistry
from planexs.policies.registerPolicy import registerPolicy
from planexs.policies.Suggestion import Suggestion

NAME = "composed_v1"
ALL = ["pending", "completed", "failed", "abandoned"]


@pytest.fixture
def kinds(isolatedPolicyKind: KindTable) -> KindTable:
    """The swapped kind table, with a fake optimizer, the recording design and the policy.

    The swapped table holds the policy kind empty, so the policy under test is registered in it
    again, as the real tree has it, and the registry can build it.
    """
    defineFakeOptimizer("fake_search_v1")
    definePlugDesign()
    registerPolicy(
        NAME, config=ComposedPolicyConfig, description="A design, then a surrogate."
    )(ComposedPolicy)
    return isolatedPolicyKind


def mapping(**changes: Any) -> dict[str, Any]:
    """The configuration of a composed policy over the real sobol design, as a mapping."""
    data: dict[str, Any] = {
        "type": NAME,
        "design": {"type": "sobol_v1", "n_points": 6},
        "surrogate": {"type": "single_task_gp_v1"},
        "acquisition": {"type": "ucb_v1"},
        "acquisition_optimizer": {"type": "fake_search_v1"},
    }
    data.update(changes)
    return data


#: The budget of redraws that the tests give the policy unless a test is about the budget.
#: In a finite space that is nearly full, the default of 10 can run out by chance (finding the
#: one free level of five takes about five draws, and ten redraws miss it one time in ten),
#: which is what the error is for, and not something a test should depend on the seed for.
ROOMY = 300


def build(
    problem: Problem, runtime: RuntimeConfig | None = None, **changes: Any
) -> ComposedPolicy:
    """Builds the policy the way a study does: resolve the mapping, then call the builder.

    The duplicate rule that a test gives is completed with a generous budget of redraws (see
    `ROOMY`), unless the test says what the budget is.
    """
    duplicates = {"max_redraws": ROOMY, **changes.pop("duplicates", {})}
    resolved = resolveComponent(policyRegistry(), mapping(duplicates=duplicates, **changes))
    policy = resolved.entry.builder(
        resolved.config,
        problem=problem,
        goal=goal(),
        runtime=RuntimeConfig() if runtime is None else runtime,
    )
    assert isinstance(policy, ComposedPolicy)
    return policy


def stateOfGlobalRandom() -> tuple[Any, ...]:
    """What the global random generators hold, to see that a call moved none of them."""
    return (
        random.getstate(),
        np.random.get_state()[1].tolist(),
        torch.get_rng_state().tolist(),
    )


# --------------------------------------------------------------------------------------------
# The card: the real sobol_v1
# --------------------------------------------------------------------------------------------


class TestPointsAreLegalAndFeasible:
    """Whatever the design draws, what the policy suggests could be recorded as a trial."""

    def test_every_suggestion_is_a_legal_parameterization_of_the_problem(
        self, kinds: KindTable
    ) -> None:
        # Values in range, inactive parameters absent, every constraint satisfied on the
        # natural values: the check the study makes before it records a trial.
        problem = constrainedProblem()

        suggestions = build(problem).suggest(viewOf(problem), 25)

        for suggestion in suggestions:
            problem.validateParameterization(suggestion.parameters)

    def test_every_suggestion_is_feasible_in_the_encoded_space(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        space = problem.search_space
        encoder = SearchSpaceEncoder(space, RuntimeConfig())
        constraints = EncodedConstraints(space, encoder)

        suggestions = build(problem).suggest(viewOf(problem), 25)

        encoded = torch.stack([encoder.encodeParameters(s.parameters) for s in suggestions])
        assert bool(constraints.isFeasible(encoded).all())

    def test_the_suggestions_of_other_asks_and_seeds_are_legal_too(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        policy = build(problem)

        for ask_index in range(3):
            for seed in (1, 2):
                view = viewOf(problem, ask_index=ask_index, seed=seed)
                for suggestion in policy.suggest(view, 8):
                    problem.validateParameterization(suggestion.parameters)

    def test_a_space_with_no_constraint_gives_legal_points_too(self, kinds: KindTable) -> None:
        problem = problemOver(SearchSpace([Real("a", -1.0, 1.0), Real("b", 0.0, 100.0)]))

        for suggestion in build(problem).suggest(viewOf(problem), 10):
            problem.validateParameterization(suggestion.parameters)

    def test_the_points_are_those_of_a_sobol_sequence_and_not_random_ones(
        self, kinds: KindTable
    ) -> None:
        # Sixteen scrambled Sobol points of a unit square put exactly one in each of the
        # sixteen cells of a 4 by 4 grid; independent uniform points almost never do.
        problem = problemOver(SearchSpace([Real("a", 0.0, 1.0), Real("b", 0.0, 1.0)]))

        suggestions = build(problem, design={"type": "sobol_v1", "n_points": 16}).suggest(
            viewOf(problem), 16
        )

        cells = {(int(s.parameters["a"] * 4), int(s.parameters["b"] * 4)) for s in suggestions}
        assert len(cells) == 16

    def test_the_policy_returns_exactly_the_number_asked_for(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = build(problem)

        for n in (1, 2, 7, 40):
            suggestions = policy.suggest(viewOf(problem), n)
            assert len(suggestions) == n
            assert all(isinstance(s, Suggestion) for s in suggestions)


class TestNoDuplicateOfAPendingPoint:
    """Whatever is being evaluated is not suggested again (specification 5.2, FR10, FR23)."""

    def test_a_pending_point_is_never_suggested_again(self, kinds: KindTable) -> None:
        problem = finiteProblem(3)
        pending = [trialIn(TrialState.pending, 0, "a"), trialIn(TrialState.pending, 1, "b")]

        for seed in range(25):
            suggestions = build(problem).suggest(viewOf(problem, pending, seed=seed), 1)

            assert levelsOf(suggestions) == ["c"], seed

    def test_the_points_of_one_batch_differ_from_each_other(self, kinds: KindTable) -> None:
        problem = finiteProblem(5)

        for seed in range(15):
            suggestions = build(problem).suggest(viewOf(problem, seed=seed), 5)

            assert sorted(levelsOf(suggestions)) == ["a", "b", "c", "d", "e"], seed

    def test_a_batch_that_asks_while_others_are_pending_gets_new_points_only(
        self, kinds: KindTable
    ) -> None:
        problem = finiteProblem(6)
        pending = [trialIn(TrialState.pending, i, level) for i, level in enumerate("abc")]

        for seed in range(15):
            suggestions = build(problem).suggest(viewOf(problem, pending, seed=seed), 3)

            assert sorted(levelsOf(suggestions)) == ["d", "e", "f"], seed

    def test_the_pending_points_of_a_continuous_space_change_nothing(
        self, kinds: KindTable
    ) -> None:
        # Two draws never coincide in a continuous space, so there is nothing to avoid.
        problem = constrainedProblem()
        pending = [trialIn(TrialState.pending, 0, None, x=5.0, y=5.0, n=3, kind="a")]

        without = build(problem).suggest(viewOf(problem), 4)
        with_pending = build(problem).suggest(viewOf(problem, pending), 4)

        assert with_pending == without

    def test_a_batch_larger_than_the_space_is_an_error_and_not_a_repeat(
        self, kinds: KindTable
    ) -> None:
        problem = finiteProblem(3)

        with pytest.raises(RuntimeError, match="found only 3 of the 4"):
            build(problem).suggest(viewOf(problem), 4)


class TestDeterministicGivenTheStudyRandomSource:
    """The same seed, ask index and history give the same suggestions (specification 3.7)."""

    def test_the_same_state_gives_the_same_suggestions(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        a = build(problem).suggest(viewOf(problem, ask_index=2, seed=9), 10)
        b = build(problem).suggest(viewOf(problem, ask_index=2, seed=9), 10)

        assert a == b

    def test_the_same_policy_asked_twice_gives_the_same_suggestions(
        self, kinds: KindTable
    ) -> None:
        # The policy keeps nothing between asks: what it gives is read from the view.
        problem = constrainedProblem()
        policy = build(problem)
        view = viewOf(problem, seed=4)

        assert policy.suggest(view, 6) == policy.suggest(view, 6)

    def test_another_seed_gives_other_suggestions(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        a = build(problem).suggest(viewOf(problem, seed=1), 6)
        b = build(problem).suggest(viewOf(problem, seed=2), 6)

        assert a != b

    def test_another_ask_gives_other_suggestions(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        a = build(problem).suggest(viewOf(problem, ask_index=0), 6)
        b = build(problem).suggest(viewOf(problem, ask_index=1), 6)

        assert a != b

    def test_the_redraws_are_deterministic_too(self, kinds: KindTable) -> None:
        problem = finiteProblem(6)
        pending = [trialIn(TrialState.pending, i, level) for i, level in enumerate("abcde")]

        a = build(problem).suggest(viewOf(problem, pending, seed=3), 1)
        b = build(problem).suggest(viewOf(problem, pending, seed=3), 1)

        assert a == b
        assert levelsOf(a) == ["f"]

    def test_the_global_random_state_is_neither_read_nor_moved(self, kinds: KindTable) -> None:
        problem = finiteProblem(5)
        policy = build(problem)
        torch.manual_seed(5)
        random.seed(5)
        np.random.seed(5)
        before = stateOfGlobalRandom()

        policy.suggest(viewOf(problem), 5)

        assert stateOfGlobalRandom() == before

    def test_the_stream_of_the_design_is_the_one_of_the_view_for_the_ask(
        self, kinds: KindTable
    ) -> None:
        problem = problemOver(SearchSpace([Real("a", 0.0, 1.0)]))
        policy = build(problem, design={"type": "plug_design_v1"})
        view = viewOf(problem, ask_index=4, seed=11)

        policy.suggest(view, 2)

        assert CALLS[0][1] == view.seedFor("policy.design")

    def test_the_policy_does_not_depend_on_the_number_of_asks_before(
        self, kinds: KindTable
    ) -> None:
        # The ask index is part of the stream, and nothing else of the policy's own is.
        problem = constrainedProblem()

        a = build(problem).suggest(viewOf(problem, ask_index=5, seed=2), 4)
        policy = build(problem)
        for ask_index in range(5):
            policy.suggest(viewOf(problem, ask_index=ask_index, seed=2), 4)
        b = policy.suggest(viewOf(problem, ask_index=5, seed=2), 4)

        assert a == b


class TestThePhaseTagIsDesign:
    """Each suggestion says which phase produced it, and with which design."""

    def test_each_suggestion_is_tagged_with_the_phase_design(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        suggestions = build(problem).suggest(viewOf(problem), 5)

        assert [s.phase for s in suggestions] == ["design"] * 5

    def test_the_metadata_names_the_design(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        suggestions = build(problem).suggest(viewOf(problem), 3)

        assert all(
            s.metadata == {"phase": "design", "design": "sobol_v1"} for s in suggestions
        )

    def test_the_name_is_that_of_the_design_in_the_configuration(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        suggestions = build(problem, design={"type": "random_v1", "n_points": 4}).suggest(
            viewOf(problem), 3
        )

        assert [s.metadata["design"] for s in suggestions] == ["random_v1"] * 3

    def test_below_model_phase_start_the_phase_is_design_whatever_else_the_history_holds(
        self, kinds: KindTable
    ) -> None:
        # Roadmap task P6-04 replaced the staged behaviour (the design whatever the history)
        # by the switch at `model_phase_start`: nine completed trials are still too few for a
        # start of ten, so the points still come from the design. The switch itself is tested
        # in `test_composed_policy_model_phase`.
        problem = constrainedProblem()
        completed = [
            trialIn(TrialState.completed, i, None, x=1.0 + i, y=5.0, n=3, kind="a")
            for i in range(9)
        ]

        suggestions = build(problem, model_phase_start=10).suggest(
            viewOf(problem, completed), 2
        )

        assert [s.phase for s in suggestions] == ["design", "design"]


# --------------------------------------------------------------------------------------------
# The duplicate rule
# --------------------------------------------------------------------------------------------


class TestEveryStateIsAvoidedByDefault:
    """By default a study never suggests the same experiment twice."""

    @pytest.mark.parametrize("state", list(TrialState))
    def test_a_trial_in_any_state_is_not_suggested_again(
        self, kinds: KindTable, state: TrialState
    ) -> None:
        problem = finiteProblem(3)
        trials = [trialIn(state, 0, "a")]

        for seed in range(15):
            suggestions = build(problem).suggest(viewOf(problem, trials, seed=seed), 2)

            assert sorted(levelsOf(suggestions)) == ["b", "c"], (state, seed)

    def test_a_space_that_is_used_up_is_an_error_that_says_so(self, kinds: KindTable) -> None:
        problem = finiteProblem(4)
        trials = [
            trialIn(state, i, level)
            for i, (state, level) in enumerate(zip(TrialState, "abcd", strict=True))
        ]

        with pytest.raises(RuntimeError) as caught:
            build(problem).suggest(viewOf(problem, trials), 1)

        text = str(caught.value)
        assert "policy 'composed_v1'" in text
        assert "found only 0 of the 1" in text
        assert "(pending, completed, failed, abandoned)" in text
        assert "design 'sobol_v1'" in text
        assert "duplicates.max_redraws" in text
        assert "duplicates.avoid_states" in text


class TestTheRuleCanBeNarrowed:
    """A caller who wants replicates, or no check at all, says so in the configuration."""

    def test_completed_trials_may_be_repeated_when_the_rule_leaves_them_out(
        self, kinds: KindTable
    ) -> None:
        # Two levels, one evaluated: asking for two points needs both, repeat included.
        problem = finiteProblem(2)
        trials = [trialIn(TrialState.completed, 0, "a")]
        duplicates = {"avoid_states": ["pending", "failed", "abandoned"]}

        suggestions = build(problem, duplicates=duplicates).suggest(viewOf(problem, trials), 2)

        assert sorted(levelsOf(suggestions)) == ["a", "b"]

    def test_the_same_request_is_an_error_by_default(self, kinds: KindTable) -> None:
        problem = finiteProblem(2)
        trials = [trialIn(TrialState.completed, 0, "a")]

        with pytest.raises(RuntimeError, match="found only 1 of the 2"):
            build(problem).suggest(viewOf(problem, trials), 2)

    def test_a_failed_trial_is_repeated_only_if_the_rule_allows_it(
        self, kinds: KindTable
    ) -> None:
        problem = finiteProblem(2)
        trials = [trialIn(TrialState.failed, 0, "a")]

        allowed = build(problem, duplicates={"avoid_states": ["pending"]}).suggest(
            viewOf(problem, trials), 2
        )

        assert sorted(levelsOf(allowed)) == ["a", "b"]
        with pytest.raises(RuntimeError, match="found only 1 of the 2"):
            build(problem, duplicates={"avoid_states": ["pending", "failed"]}).suggest(
                viewOf(problem, trials), 2
            )

    def test_with_no_state_to_avoid_every_draw_is_kept(self, kinds: KindTable) -> None:
        problem = finiteProblem(2)
        trials = [trialIn(TrialState.pending, 0, "a"), trialIn(TrialState.pending, 1, "b")]

        suggestions = build(problem, duplicates={"avoid_states": []}).suggest(
            viewOf(problem, trials), 12
        )

        assert len(suggestions) == 12
        assert set(levelsOf(suggestions)) == {"a", "b"}

    def test_the_points_of_a_batch_may_repeat_when_pending_is_not_avoided(
        self, kinds: KindTable
    ) -> None:
        # A point is pending from the moment it is chosen, so the batch differs from itself
        # exactly when pending trials are avoided: with two levels and twelve points it cannot.
        problem = finiteProblem(2)

        suggestions = build(problem, duplicates={"avoid_states": ["completed"]}).suggest(
            viewOf(problem), 12
        )

        assert len(suggestions) == 12
        assert len(set(levelsOf(suggestions))) <= 2

    def test_the_same_batch_with_pending_avoided_is_an_error(self, kinds: KindTable) -> None:
        problem = finiteProblem(2)

        with pytest.raises(RuntimeError, match="found only 2 of the 12"):
            build(problem, duplicates={"avoid_states": ["pending"]}).suggest(
                viewOf(problem), 12
            )


class TestRedraws:
    """A point that repeats an avoided trial is replaced by a new draw, up to a budget."""

    def occupied(self) -> list[Any]:
        return [trialIn(TrialState.pending, i, level) for i, level in enumerate("abc")]

    def test_ten_redraws_are_enough_while_half_of_the_space_is_free(
        self, kinds: KindTable
    ) -> None:
        # The default budget (10) is meant for this: with at most half of the space taken, a
        # point survives ten redraws as a repeat with a probability under 0.1 percent.
        problem = finiteProblem(10)
        taken = [trialIn(TrialState.pending, i, level) for i, level in enumerate("abcde")]

        for seed in range(30):
            policy = build(problem, duplicates={"max_redraws": 10})
            suggestions = policy.suggest(viewOf(problem, taken, seed=seed), 1)

            assert levelsOf(suggestions)[0] in "fghij", seed

    def test_a_larger_budget_finds_the_one_free_point(self, kinds: KindTable) -> None:
        problem = finiteProblem(4)

        for seed in range(30):
            suggestions = build(problem).suggest(
                viewOf(problem, self.occupied(), seed=seed), 1
            )

            assert levelsOf(suggestions) == ["d"], seed

    def test_without_redraws_the_first_draw_decides(self, kinds: KindTable) -> None:
        # Three of the four points are taken: the first draw is the free one a quarter of the
        # time. With no redraws the others raise, and with the default budget none does.
        problem = finiteProblem(4)
        outcomes = []
        for seed in range(30):
            policy = build(problem, duplicates={"max_redraws": 0})
            try:
                outcomes.append(
                    levelsOf(policy.suggest(viewOf(problem, self.occupied(), seed=seed), 1))
                )
            except RuntimeError as error:
                outcomes.append(str(error))

        returned = [o for o in outcomes if isinstance(o, list)]
        raised = [o for o in outcomes if isinstance(o, str)]
        assert returned and raised
        assert all(o == ["d"] for o in returned)
        assert all("after 0 redraws" in message for message in raised)

    def test_the_error_names_the_budget_that_ran_out(self, kinds: KindTable) -> None:
        problem = finiteProblem(3)
        trials = [trialIn(TrialState.pending, i, level) for i, level in enumerate("abc")]

        with pytest.raises(RuntimeError, match="after 2 redraws"):
            build(problem, duplicates={"max_redraws": 2}).suggest(viewOf(problem, trials), 1)

    def test_a_redraw_uses_a_stream_of_its_own(self, kinds: KindTable) -> None:
        # The first draw of the recording design is random: find an ask where it lands on
        # the pending point, which makes the policy draw again.
        problem = finiteProblem(2)
        trials = [trialIn(TrialState.pending, 0, "a")]
        policy = build(problem, design={"type": "plug_design_v1"})

        for seed in range(40):
            CALLS.clear()
            view = viewOf(problem, trials, seed=seed)
            suggestions = policy.suggest(view, 1)
            assert levelsOf(suggestions) == ["b"]
            if len(CALLS) > 1:
                break
        else:
            pytest.fail("no ask needed a redraw in 40 seeds")

        assert CALLS[0][1] == view.seedFor("policy.design")
        assert CALLS[1][1] == view.seedFor("policy.design.redraw.1")
        assert CALLS[0][1] != CALLS[1][1]

    def test_a_redraw_asks_only_for_the_points_still_missing(self, kinds: KindTable) -> None:
        # Two points are needed and the first draw keeps 0, 1 or 2 of them: whatever it kept
        # is not asked for again. Over a few asks the first draw keeps exactly one of them
        # at least once, and then the redraw asks for one point and not for two.
        problem = finiteProblem(5)
        pending = [trialIn(TrialState.pending, i, level) for i, level in enumerate("abc")]
        policy = build(problem, design={"type": "plug_design_v1"})
        second_calls: set[int] = set()

        for seed in range(60):
            CALLS.clear()
            suggestions = policy.suggest(viewOf(problem, pending, seed=seed), 2)
            assert sorted(levelsOf(suggestions)) == ["d", "e"], seed
            assert CALLS[0][0] == 2
            assert all(n <= 2 for n, _, _ in CALLS)
            if len(CALLS) > 1:
                second_calls.add(CALLS[1][0])

        assert second_calls == {1, 2}

    def test_the_design_is_asked_at_most_once_more_than_the_budget_of_redraws(
        self, kinds: KindTable
    ) -> None:
        # Every point is taken, so no draw can be kept and every redraw of the budget is made.
        problem = finiteProblem(3)
        pending = [trialIn(TrialState.pending, i, level) for i, level in enumerate("abc")]

        for budget in (0, 1, 3):
            CALLS.clear()
            policy = build(
                problem, design={"type": "plug_design_v1"}, duplicates={"max_redraws": budget}
            )
            with pytest.raises(RuntimeError, match=f"after {budget} redraws"):
                policy.suggest(viewOf(problem, pending), 1)

            assert len(CALLS) == budget + 1, budget

    def test_every_redraw_of_the_budget_has_a_stream_of_its_own(
        self, kinds: KindTable
    ) -> None:
        problem = finiteProblem(3)
        pending = [trialIn(TrialState.pending, i, level) for i, level in enumerate("abc")]
        policy = build(
            problem, design={"type": "plug_design_v1"}, duplicates={"max_redraws": 3}
        )
        view = viewOf(problem, pending, seed=5)

        with pytest.raises(RuntimeError):
            policy.suggest(view, 1)

        assert [seed for _, seed, _ in CALLS] == [
            view.seedFor("policy.design"),
            view.seedFor("policy.design.redraw.1"),
            view.seedFor("policy.design.redraw.2"),
            view.seedFor("policy.design.redraw.3"),
        ]

    def test_no_redraw_is_made_when_the_first_draw_is_enough(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = build(problem, design={"type": "plug_design_v1"})

        policy.suggest(viewOf(problem), 5)

        assert len(CALLS) == 1

    def test_no_redraw_is_made_when_nothing_is_avoided(self, kinds: KindTable) -> None:
        problem = finiteProblem(2)
        policy = build(
            problem, design={"type": "plug_design_v1"}, duplicates={"avoid_states": []}
        )

        policy.suggest(viewOf(problem, [trialIn(TrialState.pending, 0, "a")]), 9)

        assert len(CALLS) == 1


# --------------------------------------------------------------------------------------------
# What the policy asks of its design, and how it is built
# --------------------------------------------------------------------------------------------


class TestTheDesignIsAComponent:
    """The policy obtains its design through the registry and never names one."""

    def test_a_design_that_a_plugin_registered_works_in_the_policy(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()

        suggestions = build(problem, design={"type": "plug_design_v1"}).suggest(
            viewOf(problem), 4
        )

        assert len(suggestions) == 4
        assert all(s.metadata["design"] == "plug_design_v1" for s in suggestions)

    def test_the_design_is_asked_for_the_points_requested_and_not_for_its_own_size(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        policy = build(problem, design={"type": "plug_design_v1", "n_points": 2})

        policy.suggest(viewOf(problem), 7)

        assert CALLS[0][0] == 7

    def test_the_context_holds_the_problem_the_history_and_the_encoder_of_the_space(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        trials = [
            trialIn(TrialState.pending, 0, None, x=5.0, y=5.0, n=3, kind="a"),
            trialIn(TrialState.failed, 1, None, x=6.0, y=6.0, n=3, kind="a"),
        ]
        policy = build(problem, design={"type": "plug_design_v1"})

        policy.suggest(viewOf(problem, trials), 1)

        context = CALLS[0][2]
        assert context.problem is problem
        assert context.trials == tuple(trials)
        assert isinstance(context.encoder, SearchSpaceEncoder)
        assert isinstance(context.constraints, EncodedConstraints)
        assert context.constraints.has_constraints

    def test_building_the_policy_draws_nothing(self, kinds: KindTable) -> None:
        problem = constrainedProblem()

        build(problem, design={"type": "plug_design_v1"})

        assert CALLS == []

    def test_the_encoder_and_sampling_settings_of_the_configuration_reach_the_design(
        self, kinds: KindTable
    ) -> None:
        problem = constrainedProblem()
        policy = build(
            problem,
            design={"type": "plug_design_v1"},
            encoder={"max_ordinal_columns": 3},
            sampling={"max_rounds": 4},
        )

        policy.suggest(viewOf(problem), 1)

        context = CALLS[0][2]
        assert context.encoder.config.max_ordinal_columns == 3
        assert context.constraints.config.max_rounds == 4

    def test_the_sampling_settings_decide_whether_a_tiny_feasible_region_is_found(
        self, kinds: KindTable
    ) -> None:
        # A region of about 0.8% of the space: the default sampler finds points in it, and a
        # sampler that is allowed one small round does not.
        problem = tinyRegionProblem()

        found = build(problem).suggest(viewOf(problem), 4)
        starved = {"max_rounds": 1, "oversampling_factor": 1, "min_draw": 1}

        assert len(found) == 4
        with pytest.raises(RuntimeError):
            build(problem, sampling=starved).suggest(viewOf(problem), 4)

    def test_the_runtime_settings_reach_the_encoder_and_the_generator(
        self, kinds: KindTable
    ) -> None:
        problem = problemOver(SearchSpace([Real("a", 0.0, 1.0)]))
        policy = build(
            problem, RuntimeConfig(dtype="float32"), design={"type": "plug_design_v1"}
        )

        policy.suggest(viewOf(problem), 1)

        assert CALLS[0][2].encoder.dtype is torch.float32

    def test_a_goal_of_any_kind_builds_the_policy(self, kinds: KindTable) -> None:
        # The design phase does not read what the study is for.
        problem = constrainedProblem()

        assert isinstance(build(problem), ComposedPolicy)


# --------------------------------------------------------------------------------------------
# The contract of a policy, and the entry in the registry
# --------------------------------------------------------------------------------------------


class TestAsARegisteredPolicy:
    """What a study sees of the policy."""

    def test_the_policy_is_registered_in_the_real_registry(self) -> None:
        entry = policyRegistry().lookup(NAME)

        assert entry.name == NAME
        assert entry.builder == ComposedPolicy.fromConfig
        assert entry.config_schema is ComposedPolicyConfig
        assert entry.config_schema.model_fields["type"].default == NAME

    def test_the_entry_has_a_one_line_description_and_no_tag(self) -> None:
        entry = policyRegistry().lookup(NAME)

        assert entry.description.splitlines() == [entry.description]
        assert entry.needs == frozenset()
        assert entry.supports == frozenset()

    def test_it_is_a_policy_labelled_by_its_registered_name(self, kinds: KindTable) -> None:
        policy = build(constrainedProblem())

        assert isinstance(policy, AbstractPolicy)
        assert policy.label == "policy 'composed_v1'"
        assert policy.needs == frozenset()
        assert policy.supports == frozenset()

    def test_the_compatibility_check_accepts_it_beside_a_goal(self, kinds: KindTable) -> None:
        # The tags of its components are the business of the check that gathers them.
        checkCompatibility([goal(), build(constrainedProblem())])

    def test_the_configuration_is_kept(self, kinds: KindTable) -> None:
        policy = build(constrainedProblem(), model_phase_start=4)

        assert policy.config.model_phase_start == 4
        assert policy.config.design.type == "sobol_v1"


class TestTheNumberOfSuggestions:
    """The number asked for is a whole number of one or more."""

    @pytest.mark.parametrize("bad", [0, -1, 1.5, True, "2", None])
    def test_anything_else_is_refused_with_the_policy_and_the_field(
        self, kinds: KindTable, bad: Any
    ) -> None:
        problem = constrainedProblem()

        with pytest.raises(ConfigError) as caught:
            build(problem).suggest(viewOf(problem), bad)

        assert caught.value.component == "policy 'composed_v1'"
        assert caught.value.field_path == "n"
        assert "whole number of one or more" in str(caught.value)

    def test_a_refused_number_draws_nothing(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = build(problem, design={"type": "plug_design_v1"})

        with pytest.raises(ConfigError):
            policy.suggest(viewOf(problem), 0)

        assert CALLS == []


class TestState:
    """The policy keeps none, so persistence has nothing to carry (specification 5.11)."""

    def test_the_exported_state_is_empty_and_new_each_time(self, kinds: KindTable) -> None:
        policy = build(constrainedProblem())

        first = policy.exportState()
        first["changed"] = 1

        assert policy.exportState() == {}

    def test_an_empty_state_is_taken_back(self, kinds: KindTable) -> None:
        build(constrainedProblem()).importState({})

    def test_a_state_that_is_not_empty_was_not_made_by_this_policy(
        self, kinds: KindTable
    ) -> None:
        with pytest.raises(ConfigError) as caught:
            build(constrainedProblem()).importState({"counter": 3})

        assert "keeps no state" in str(caught.value)
        assert "counter" in str(caught.value)

    def test_asking_does_not_change_the_state(self, kinds: KindTable) -> None:
        problem = constrainedProblem()
        policy = build(problem)

        policy.suggest(viewOf(problem), 5)

        assert policy.exportState() == {}


class TestTheViewIsNotChanged:
    """The policy reads the state of the study and never writes it."""

    def test_the_trials_are_as_they_were(self, kinds: KindTable) -> None:
        problem = finiteProblem(5)
        trials = [trialIn(TrialState.pending, 0, "a"), trialIn(TrialState.completed, 1, "b")]
        view = viewOf(problem, trials)

        build(problem).suggest(view, 3)

        assert list(view.trials) == trials
        assert (view.history_version, view.ask_index) == (0, 0)


class TestLogging:
    """Each ask logs at INFO the phase and the components it used (specification 8)."""

    def test_an_ask_logs_the_phase_the_design_and_the_number(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()
        policy = build(problem)

        with caplog.at_level(logging.INFO, logger="planexs"):
            policy.suggest(viewOf(problem, ask_index=3), 4)

        (record,) = [r for r in caplog.records if r.name == "planexs.policies.ComposedPolicy"]
        assert record.levelno == logging.INFO
        message = record.getMessage()
        assert "policy 'composed_v1'" in message
        assert "ask 3" in message
        assert "phase design" in message
        assert "'sobol_v1'" in message
        assert "4 suggestion(s)" in message

    def test_a_refused_number_logs_nothing(
        self, kinds: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        problem = constrainedProblem()

        with caplog.at_level(logging.INFO, logger="planexs"), pytest.raises(ConfigError):
            build(problem).suggest(viewOf(problem), 0)

        assert not [r for r in caplog.records if r.name == "planexs.policies.ComposedPolicy"]


class TestAFiniteSpaceWithTheRealDesign:
    """The real design on a space where draws coincide, as the card's tests do."""

    def test_the_real_sobol_design_fills_a_small_space_without_a_repeat(
        self, kinds: KindTable
    ) -> None:
        problem = problemOver(SearchSpace([Categorical("kind", ["a", "b", "c", "d"])]))

        for seed in range(10):
            suggestions = build(problem).suggest(viewOf(problem, seed=seed), 4)

            assert sorted(levelsOf(suggestions)) == ["a", "b", "c", "d"], seed
