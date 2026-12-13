"""What the Pareto-front analysis needs and supports (roadmap task P7-03, spec 5.12, 10.6).

The compatibility check is run with the real registry entries: the goals, the analyses and the
surrogates. An analysis that declares a need must be refused when it is not met, and one that
does not declare a tag must work without it. The tags depend on the configuration: a front of
observed values needs no model, a front of posterior means needs a normal marginal.
"""

from __future__ import annotations

import pytest
from analysis_fakes import CountingProvider
from best_point_fakes import buildAnalysis, makeGoal, makeState
from pareto_fakes import NAME, frontGoal, frontProblem, history

import planexs.analyses
import planexs.surrogates  # noqa: F401
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.core.checkCompatibility import checkCompatibility
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ConfigError import ConfigError
from planexs.core.DeclaredParticipant import DeclaredParticipant
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.surrogates.surrogateRegistry import surrogateRegistry

UNION = {"goal:optimize", "objectives:multi", "posterior:marginal_normal"}


def instance(**fields: object) -> object:
    """The analysis as a study builds it, for the default problem and goal."""
    return buildAnalysis(NAME, goal=frontGoal(), problem=frontProblem(), **fields)


def surrogate(name: str) -> DeclaredParticipant:
    """The participant for a registered surrogate."""
    return DeclaredParticipant.fromEntry("surrogate", surrogateRegistry().lookup(name))


GAUSSIAN_ONLY = DeclaredParticipant(
    label="surrogate 'toy_v1'", supports=frozenset({"posterior:gaussian"})
)


class TestWhatTheEntryDeclares:
    """The registry entry describes the type: the union of what any configuration needs."""

    def test_the_entry_needs_the_union_of_the_tags_of_its_configurations(self) -> None:
        entry = analysisRegistry().lookup(NAME)
        assert entry.needs == UNION
        assert entry.supports == frozenset()

    def test_the_description_is_one_line(self) -> None:
        description = analysisRegistry().lookup(NAME).description
        assert description and "\n" not in description


class TestAnInstanceNarrowsItsTagsToItsConfiguration:
    """A front of observed values needs no model; a front of posterior means does."""

    def test_the_observed_front_needs_an_optimize_goal_with_several_objectives_only(
        self,
    ) -> None:
        assert instance().needs == {"goal:optimize", "objectives:multi"}  # type: ignore[attr-defined]

    def test_the_posterior_mean_front_also_needs_a_normal_marginal(self) -> None:
        analysis = instance(source="posterior_mean")
        assert analysis.needs == UNION  # type: ignore[attr-defined]

    def test_neither_supports_a_tag(self) -> None:
        assert instance().supports == frozenset()  # type: ignore[attr-defined]
        assert instance(source="posterior_mean").supports == frozenset()  # type: ignore[attr-defined]

    def test_the_narrowed_tags_are_among_the_entrys(self) -> None:
        entry = analysisRegistry().lookup(NAME)
        for source in ("observed", "posterior_mean"):
            assert instance(source=source).needs <= entry.needs  # type: ignore[attr-defined]


class TestTheObservedFront:
    """It reads the history alone, so it asks nothing of any surrogate."""

    def test_a_multi_objective_goal_meets_its_needs(self) -> None:
        checkCompatibility([frontGoal(), instance()])  # type: ignore[list-item]

    def test_it_works_with_no_surrogate_at_all(self) -> None:
        checkCompatibility([frontGoal(), instance()])  # type: ignore[list-item]

    @pytest.mark.parametrize("name", ["single_task_gp_v1", "variational_gp_classifier_v1"])
    def test_it_works_whatever_the_registered_surrogate_supports(self, name: str) -> None:
        checkCompatibility([frontGoal(), instance(), surrogate(name)])  # type: ignore[list-item]

    def test_it_works_with_a_surrogate_that_has_no_normal_marginal(self) -> None:
        checkCompatibility([frontGoal(), instance(), GAUSSIAN_ONLY])  # type: ignore[list-item]

    def test_a_single_objective_goal_is_refused_with_the_need_and_the_analysis_named(
        self,
    ) -> None:
        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([makeGoal(), instance()])  # type: ignore[list-item]
        text = str(caught.value)
        assert "objectives:multi" in text
        assert "analysis 'pareto_front_v1'" in text

    def test_a_weighted_goal_is_refused_because_it_is_one_scalar_objective(self) -> None:
        goal = makeGoal(
            {"yield": "maximize", "cost": "minimize"}, weights={"yield": 1, "cost": 2}
        )
        with pytest.raises(CompatibilityError, match="objectives:multi"):
            checkCompatibility([goal, instance()])  # type: ignore[list-item]

    def test_a_goal_of_another_type_is_refused(self) -> None:
        goal = ExploreGoal.fromConfig(ExploreGoalConfig())
        with pytest.raises(CompatibilityError, match="goal:optimize"):
            checkCompatibility([goal, instance()])  # type: ignore[list-item]

    def test_the_analysis_does_not_claim_to_enforce_outcome_constraints(self) -> None:
        # A goal with a limit needs a participant that enforces it, and an analysis that only
        # reads the values must not stand in for the acquisition that does.
        goal = frontGoal(constraints=[("qps", ">=", 1.0)])
        with pytest.raises(CompatibilityError, match="outcome_constraints:supported"):
            checkCompatibility([goal, instance()])  # type: ignore[list-item]


class TestThePosteriorMeanFront:
    """It needs a surrogate whose posterior has a normal marginal at each point."""

    @pytest.mark.parametrize("name", ["single_task_gp_v1", "variational_gp_classifier_v1"])
    def test_the_registered_surrogates_with_a_normal_marginal_meet_the_need(
        self, name: str
    ) -> None:
        checkCompatibility(
            [frontGoal(), instance(source="posterior_mean"), surrogate(name)]  # type: ignore[list-item]
        )

    def test_without_a_surrogate_the_need_is_unmet_and_a_fix_is_listed(self) -> None:
        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([frontGoal(), instance(source="posterior_mean")])  # type: ignore[list-item]
        text = str(caught.value)
        assert "posterior:marginal_normal" in text
        assert "analysis 'pareto_front_v1'" in text
        assert "single_task_gp_v1" in text  # a registered component that would meet it

    def test_a_surrogate_with_only_a_joint_posterior_is_refused(self) -> None:
        with pytest.raises(CompatibilityError, match="posterior:marginal_normal"):
            checkCompatibility(
                [frontGoal(), instance(source="posterior_mean"), GAUSSIAN_ONLY]  # type: ignore[list-item]
            )

    def test_unmet_needs_are_reported_together(self) -> None:
        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([makeGoal(), instance(source="posterior_mean")])  # type: ignore[list-item]
        text = str(caught.value)
        assert "objectives:multi" in text
        assert "posterior:marginal_normal" in text


class TestWhatTheCheckPromisesTheAnalysisDoes:
    """Truthfulness (specification 10.6): what the check accepts runs, and what it refuses
    does not.
    """

    @pytest.mark.parametrize(
        ("goal", "accepted"),
        [
            (frontGoal(), True),
            (makeGoal({"yield": "maximize"}), False),
            (
                makeGoal(
                    {"yield": "maximize", "cost": "minimize"}, weights={"yield": 1, "cost": 1}
                ),
                False,
            ),
            (ExploreGoal.fromConfig(ExploreGoalConfig()), False),
        ],
        ids=["several objectives", "one outcome", "weights", "explore goal"],
    )
    def test_the_check_and_the_computation_agree_on_the_goal(
        self, goal: object, accepted: bool
    ) -> None:
        analysis = buildAnalysis(NAME, goal=goal, problem=frontProblem())  # type: ignore[arg-type]
        state = makeState(history((1.0, 1.0), (2.0, 2.0)), goal=goal, problem=frontProblem())  # type: ignore[arg-type]
        if accepted:
            checkCompatibility([goal, analysis])  # type: ignore[list-item]
            analysis.compute(state, CountingProvider())
        else:
            with pytest.raises(CompatibilityError):
                checkCompatibility([goal, analysis])  # type: ignore[list-item]
            with pytest.raises(ConfigError):
                analysis.compute(state, CountingProvider())
