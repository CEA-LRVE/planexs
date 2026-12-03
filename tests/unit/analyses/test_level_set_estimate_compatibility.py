"""What the level-set estimate needs (roadmap task P7-04, specification 5.12, 10.6).

The compatibility check is run with the real registry entries: the goals, the analyses and the
surrogates. An analysis that declares a need must be refused when it is not met, and one that
declares a need must really work when it is: the card says it works with the exact GP and with
the classifier, and both are checked here as participants and, in the other test files, by
running the analysis on them.
"""

from __future__ import annotations

import pytest
from best_point_fakes import makeGoal
from level_set_fakes import makeLevelGoal

import planexs.analyses
import planexs.goals
import planexs.surrogates  # noqa: F401
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.core.checkCompatibility import checkCompatibility
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.DeclaredParticipant import DeclaredParticipant
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.surrogates.surrogateRegistry import surrogateRegistry

NAME = "level_set_estimate_v1"


def analysis() -> DeclaredParticipant:
    """The participant for the registered analysis."""
    return DeclaredParticipant.fromEntry("analysis", analysisRegistry().lookup(NAME))


def surrogate(name: str) -> DeclaredParticipant:
    """The participant for a registered surrogate."""
    return DeclaredParticipant.fromEntry("surrogate", surrogateRegistry().lookup(name))


class TestWhatItNeedsIsMet:
    def test_a_level_set_goal_and_the_exact_gp_meet_its_needs(self) -> None:
        checkCompatibility(
            [makeLevelGoal("y", 0.5), analysis(), surrogate("single_task_gp_v1")]
        )

    def test_a_level_set_goal_and_the_classifier_meet_its_needs(self) -> None:
        checkCompatibility(
            [
                makeLevelGoal("y", 0.5),
                analysis(),
                surrogate("variational_gp_classifier_v1"),
            ]
        )

    def test_the_two_surrogates_meet_the_need_in_different_ways(self) -> None:
        # The tag is declared by both entries: neither is special-cased by the analysis.
        for name in ("single_task_gp_v1", "variational_gp_classifier_v1"):
            assert "posterior:marginal_normal" in surrogateRegistry().lookup(name).supports


class TestWhatItNeedsIsNotMet:
    def test_an_optimize_goal_is_refused_with_the_goals_that_would_work(self) -> None:
        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([makeGoal(), analysis(), surrogate("single_task_gp_v1")])

        message = caught.value.message
        assert "Need 'goal:level_set'" in message
        assert f"needed by: analysis '{NAME}'" in message
        assert "goal 'level_set_v1'" in message  # what would satisfy the need

    def test_an_explore_goal_is_refused(self) -> None:
        explore = ExploreGoal.fromConfig(ExploreGoalConfig())

        with pytest.raises(CompatibilityError, match="goal:level_set"):
            checkCompatibility([explore, analysis(), surrogate("single_task_gp_v1")])

    def test_a_surrogate_with_no_normal_marginal_is_refused_with_the_surrogates_that_have_it(
        self,
    ) -> None:
        no_marginal = DeclaredParticipant(
            label="surrogate 'sampling_only_v1'", supports=frozenset({"posterior:gaussian"})
        )

        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([makeLevelGoal("y", 0.5), analysis(), no_marginal])

        message = caught.value.message
        assert "Need 'posterior:marginal_normal'" in message
        assert "surrogate 'single_task_gp_v1'" in message

    def test_with_no_surrogate_at_all_the_need_is_unmet(self) -> None:
        with pytest.raises(CompatibilityError, match="posterior:marginal_normal"):
            checkCompatibility([makeLevelGoal("y", 0.5), analysis()])

    def test_both_unmet_needs_are_reported_together(self) -> None:
        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([makeGoal(), analysis()])

        message = caught.value.message
        assert "Need 'goal:level_set'" in message
        assert "Need 'posterior:marginal_normal'" in message
        assert "2 needs are not met" in message


class TestWhatItSupports:
    def test_it_supports_no_tag_because_it_acts_on_nothing_and_only_reports(self) -> None:
        assert analysisRegistry().lookup(NAME).supports == frozenset()
