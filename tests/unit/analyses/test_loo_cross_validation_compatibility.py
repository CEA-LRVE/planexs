"""What the leave-one-out analysis needs (roadmap task P7-07, specification 5.12, 10.6).

The second done-when box of the card: it declares that it needs `posterior:gaussian`. The
compatibility check is run with the real registry entries, so that a surrogate with no
Gaussian posterior is refused before anything is computed.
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

NAME = "loo_cross_validation_v1"


def analysis() -> DeclaredParticipant:
    """The participant for the registered analysis."""
    return DeclaredParticipant.fromEntry("analysis", analysisRegistry().lookup(NAME))


def surrogate(name: str) -> DeclaredParticipant:
    """The participant for a registered surrogate."""
    return DeclaredParticipant.fromEntry("surrogate", surrogateRegistry().lookup(name))


class TestWhatItNeedsIsMet:
    def test_by_the_exact_gp(self) -> None:
        checkCompatibility([analysis(), surrogate("single_task_gp_v1")])

    def test_the_goal_is_not_a_condition(self) -> None:
        explore = ExploreGoal.fromConfig(ExploreGoalConfig())

        for goal in (makeGoal(), makeLevelGoal("y", 0.5), explore):
            checkCompatibility([goal, analysis(), surrogate("single_task_gp_v1")])


class TestWhatItNeedsIsNotMet:
    def test_the_classifier_is_refused_with_the_surrogates_that_would_do(self) -> None:
        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([analysis(), surrogate("variational_gp_classifier_v1")])

        message = caught.value.message
        assert "Need 'posterior:gaussian'" in message
        assert f"needed by: analysis '{NAME}'" in message
        assert "surrogate 'single_task_gp_v1'" in message

    def test_with_no_surrogate_at_all_the_need_is_unmet(self) -> None:
        with pytest.raises(CompatibilityError, match="posterior:gaussian"):
            checkCompatibility([analysis()])
