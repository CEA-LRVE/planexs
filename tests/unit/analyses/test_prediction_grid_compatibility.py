"""What the prediction-grid analysis needs (roadmap task P7-06, specification 5.12, 10.6).

The compatibility check is run with the real registry entries. The analysis needs only a
surrogate with a normal marginal (a mean and a standard deviation at each point, which is all
`Surrogate.predict` reads), whatever the goal is, and it works with the surrogates that exist:
both are checked here as participants, and run in the other test files.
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

NAME = "prediction_grid_v1"


def analysis() -> DeclaredParticipant:
    """The participant for the registered analysis."""
    return DeclaredParticipant.fromEntry("analysis", analysisRegistry().lookup(NAME))


def surrogate(name: str) -> DeclaredParticipant:
    """The participant for a registered surrogate."""
    return DeclaredParticipant.fromEntry("surrogate", surrogateRegistry().lookup(name))


class TestWhatItNeedsIsMet:
    @pytest.mark.parametrize("name", ["single_task_gp_v1", "variational_gp_classifier_v1"])
    def test_each_registered_surrogate_meets_its_need(self, name: str) -> None:
        checkCompatibility([analysis(), surrogate(name)])

    def test_the_goal_is_not_a_condition(self) -> None:
        # The analysis is of the model and not of the history: it works for any goal.
        explore = ExploreGoal.fromConfig(ExploreGoalConfig())

        for goal in (makeGoal(), makeLevelGoal("y", 0.5), explore):
            checkCompatibility([goal, analysis(), surrogate("single_task_gp_v1")])

    def test_it_works_with_no_goal_at_all(self) -> None:
        # A surrogate used alone, with no study (FR22).
        checkCompatibility([analysis(), surrogate("single_task_gp_v1")])


class TestWhatItNeedsIsNotMet:
    def test_a_surrogate_with_no_normal_marginal_is_refused_with_the_surrogates_that_have_it(
        self,
    ) -> None:
        no_marginal = DeclaredParticipant(
            label="surrogate 'sampling_only_v1'", supports=frozenset({"posterior:gaussian"})
        )

        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([analysis(), no_marginal])

        message = caught.value.message
        assert "Need 'posterior:marginal_normal'" in message
        assert f"needed by: analysis '{NAME}'" in message
        assert "surrogate 'single_task_gp_v1'" in message  # what would satisfy the need

    def test_with_no_surrogate_at_all_the_need_is_unmet(self) -> None:
        with pytest.raises(CompatibilityError, match="posterior:marginal_normal"):
            checkCompatibility([analysis()])


class TestWhatItDeclares:
    def test_it_needs_one_tag_and_no_other(self) -> None:
        assert analysisRegistry().lookup(NAME).needs == {"posterior:marginal_normal"}

    def test_it_supports_no_tag_because_it_acts_on_nothing_and_only_reports(self) -> None:
        assert analysisRegistry().lookup(NAME).supports == frozenset()
