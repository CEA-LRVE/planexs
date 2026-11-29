"""What the best-point analyses need and support (roadmap task P7-02, spec 5.12, 10.6).

The compatibility check is run with the real registry entries: the goals, the analyses and the
surrogates. An analysis that declares a need must be refused when it is not met, and one that
declares none of a tag must work without it.
"""

from __future__ import annotations

import pytest
from best_point_fakes import makeGoal

import planexs.analyses
import planexs.surrogates  # noqa: F401
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.core.checkCompatibility import checkCompatibility
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.DeclaredParticipant import DeclaredParticipant
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.surrogates.surrogateRegistry import surrogateRegistry

OBSERVED = "best_observed_v1"
POSTERIOR = "best_posterior_mean_v1"


def analysis(name: str) -> DeclaredParticipant:
    """The participant for a registered analysis."""
    return DeclaredParticipant.fromEntry("analysis", analysisRegistry().lookup(name))


def surrogate(name: str) -> DeclaredParticipant:
    """The participant for a registered surrogate."""
    return DeclaredParticipant.fromEntry("surrogate", surrogateRegistry().lookup(name))


class TestWhatTheyDeclare:
    """The tags of the two entries, which the compatibility check reads."""

    def test_best_observed_needs_an_optimize_goal_with_a_single_objective(self) -> None:
        entry = analysisRegistry().lookup(OBSERVED)
        assert entry.needs == {"goal:optimize", "objectives:single"}
        assert entry.supports == frozenset()

    def test_best_posterior_mean_also_needs_a_normal_marginal(self) -> None:
        entry = analysisRegistry().lookup(POSTERIOR)
        assert entry.needs == {
            "goal:optimize",
            "objectives:single",
            "posterior:marginal_normal",
        }
        assert entry.supports == frozenset()

    def test_each_entry_has_a_one_line_description(self) -> None:
        for name in (OBSERVED, POSTERIOR):
            description = analysisRegistry().lookup(name).description
            assert description and "\n" not in description


class TestBestObserved:
    """It reads the history alone, so it asks nothing of any surrogate."""

    def test_a_single_objective_goal_meets_its_needs(self) -> None:
        checkCompatibility([makeGoal(), analysis(OBSERVED)])

    def test_a_weighted_goal_is_a_single_objective_goal(self) -> None:
        goal = makeGoal(
            {"yield": "maximize", "qps": "minimize"}, weights={"yield": 1, "qps": 2}
        )
        checkCompatibility([goal, analysis(OBSERVED)])

    def test_it_works_whatever_the_surrogate_supports(self) -> None:
        # No surrogate participant at all: nothing about the posterior is needed.
        checkCompatibility([makeGoal(), analysis(OBSERVED)])
        checkCompatibility([makeGoal(), analysis(OBSERVED), surrogate("single_task_gp_v1")])

    def test_a_pareto_goal_is_refused_with_the_need_and_the_analysis_named(self) -> None:
        goal = makeGoal({"yield": "maximize", "qps": "maximize"})
        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([goal, analysis(OBSERVED)])
        text = str(caught.value)
        assert "objectives:single" in text
        assert "analysis 'best_observed_v1'" in text

    def test_a_goal_of_another_type_is_refused(self) -> None:
        goal = ExploreGoal.fromConfig(ExploreGoalConfig())
        with pytest.raises(CompatibilityError, match="goal:optimize"):
            checkCompatibility([goal, analysis(OBSERVED)])


class TestBestPosteriorMean:
    """It needs a surrogate whose posterior has a normal marginal at each point."""

    @pytest.mark.parametrize("name", ["single_task_gp_v1", "variational_gp_classifier_v1"])
    def test_the_registered_surrogates_with_a_normal_marginal_meet_the_need(
        self, name: str
    ) -> None:
        checkCompatibility([makeGoal(), analysis(POSTERIOR), surrogate(name)])

    def test_the_default_surrogate_meets_the_need_for_a_weighted_goal(self) -> None:
        goal = makeGoal(
            {"yield": "maximize", "qps": "maximize"}, weights={"yield": 1, "qps": 1}
        )
        checkCompatibility([goal, analysis(POSTERIOR), surrogate("single_task_gp_v1")])

    def test_without_a_surrogate_the_need_is_unmet_and_a_fix_is_listed(self) -> None:
        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([makeGoal(), analysis(POSTERIOR)])
        text = str(caught.value)
        assert "posterior:marginal_normal" in text
        assert "analysis 'best_posterior_mean_v1'" in text
        assert "single_task_gp_v1" in text  # a registered component that would meet it

    def test_a_surrogate_with_only_a_joint_posterior_is_refused(self) -> None:
        gaussian_only = DeclaredParticipant(
            label="surrogate 'toy_v1'", supports=frozenset({"posterior:gaussian"})
        )
        with pytest.raises(CompatibilityError, match="posterior:marginal_normal"):
            checkCompatibility([makeGoal(), analysis(POSTERIOR), gaussian_only])

    def test_a_pareto_goal_is_refused(self) -> None:
        goal = makeGoal({"yield": "maximize", "qps": "maximize"})
        with pytest.raises(CompatibilityError, match="objectives:single"):
            checkCompatibility([goal, analysis(POSTERIOR), surrogate("single_task_gp_v1")])

    def test_unmet_needs_are_reported_together(self) -> None:
        goal = makeGoal({"yield": "maximize", "qps": "maximize"})
        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([goal, analysis(POSTERIOR)])
        text = str(caught.value)
        assert "objectives:single" in text
        assert "posterior:marginal_normal" in text

    def test_a_goal_of_another_type_is_refused(self) -> None:
        goal = ExploreGoal.fromConfig(ExploreGoalConfig())
        with pytest.raises(CompatibilityError, match="goal:optimize"):
            checkCompatibility([goal, analysis(POSTERIOR), surrogate("single_task_gp_v1")])
