"""What `level_set_resolved_v1` needs (roadmap task P7-10, specification 5.12, 10.6).

The compatibility check is run with the real registry entries: the goals, the criterion and
the surrogates. A criterion that declares a need must be refused when it is not met, and one
that declares a need must really work when it is: the criterion is checked with the exact GP
and with the classifier as participants here, and run on both in
`test_study_should_stop_level_set.py`. The needs are also compared with those of the estimate
it nests, so that the two cannot drift apart.
"""

from __future__ import annotations

import pytest
from level_set_resolved_fakes import makeCriterion, makeGoal, makeOptimizeGoal

import planexs.surrogates  # noqa: F401
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.core.checkCompatibility import checkCompatibility
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.DeclaredParticipant import DeclaredParticipant
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.stopping.stoppingRegistry import stoppingRegistry
from planexs.surrogates.surrogateRegistry import surrogateRegistry

NAME = "level_set_resolved_v1"


def criterion() -> DeclaredParticipant:
    """The participant for the registered criterion."""
    return DeclaredParticipant.fromEntry("stopping", stoppingRegistry().lookup(NAME))


def surrogate(name: str) -> DeclaredParticipant:
    """The participant for a registered surrogate."""
    return DeclaredParticipant.fromEntry("surrogate", surrogateRegistry().lookup(name))


class TestWhatItDeclares:
    def test_it_needs_a_level_set_goal_and_a_normal_marginal_and_supports_nothing(
        self,
    ) -> None:
        entry = stoppingRegistry().lookup(NAME)

        assert entry.needs == frozenset({"goal:level_set", "posterior:marginal_normal"})
        assert entry.supports == frozenset()

    def test_the_criterion_that_is_built_reports_the_tags_of_its_entry(self) -> None:
        built = makeCriterion(0.1)
        entry = stoppingRegistry().lookup(NAME)

        assert (built.needs, built.supports) == (entry.needs, entry.supports)
        assert built.label == f"stopping '{NAME}'"

    def test_it_declares_at_least_what_the_estimate_it_nests_by_default_needs(self) -> None:
        # If the estimate ever needs another capability, the criterion has to declare it too,
        # or the check would let through a study on which the criterion cannot run.
        estimate = analysisRegistry().lookup("level_set_estimate_v1")

        assert estimate.needs <= stoppingRegistry().lookup(NAME).needs


class TestWhatItNeedsIsMet:
    def test_a_level_set_goal_and_the_exact_gp_meet_its_needs(self) -> None:
        checkCompatibility([makeGoal(), criterion(), surrogate("single_task_gp_v1")])

    def test_a_level_set_goal_and_the_classifier_meet_its_needs(self) -> None:
        checkCompatibility(
            [makeGoal(), criterion(), surrogate("variational_gp_classifier_v1")]
        )

    def test_the_built_criterion_is_checked_the_same_way_as_its_entry(self) -> None:
        checkCompatibility([makeGoal(), makeCriterion(0.1), surrogate("single_task_gp_v1")])


class TestWhatItNeedsIsNotMet:
    def test_an_optimize_goal_is_refused_with_the_goals_that_would_work(self) -> None:
        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility(
                [makeOptimizeGoal(), criterion(), surrogate("single_task_gp_v1")]
            )

        message = caught.value.message
        assert "Need 'goal:level_set'" in message
        assert f"needed by: stopping '{NAME}'" in message
        assert "goal 'level_set_v1'" in message  # what would satisfy the need

    def test_an_explore_goal_is_refused(self) -> None:
        explore = ExploreGoal.fromConfig(ExploreGoalConfig())

        with pytest.raises(CompatibilityError, match="goal:level_set"):
            checkCompatibility([explore, criterion(), surrogate("single_task_gp_v1")])

    def test_a_surrogate_with_no_normal_marginal_is_refused_with_the_ones_that_have_it(
        self,
    ) -> None:
        no_marginal = DeclaredParticipant(
            label="surrogate 'sampling_only_v1'", supports=frozenset({"posterior:gaussian"})
        )

        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([makeGoal(), criterion(), no_marginal])

        message = caught.value.message
        assert "Need 'posterior:marginal_normal'" in message
        assert "surrogate 'single_task_gp_v1'" in message

    def test_with_no_surrogate_at_all_the_need_is_unmet(self) -> None:
        # What a study driven by random search looks like to the check.
        with pytest.raises(CompatibilityError, match="posterior:marginal_normal"):
            checkCompatibility([makeGoal(), criterion()])

    def test_both_unmet_needs_are_reported_together(self) -> None:
        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([makeOptimizeGoal(), criterion()])

        message = caught.value.message
        assert "Need 'goal:level_set'" in message
        assert "Need 'posterior:marginal_normal'" in message
        assert "2 needs are not met" in message
