"""The default analyses of the three goals (roadmap task P7-11, specification 5.7, 5.10;
ADR-0013, decision 6).

What is tested: which analyses each goal proposes and for which of its configurations (a scalar
objective, a Pareto problem, a continuous and a binary level set, an exploration); that a goal
hands out a new list each time, so that a caller who edits it changes nothing; and that what a
goal proposes is true to the registry: every proposed name is a registered analysis whose
configuration validates with no setting, and whose declared needs about the goal are met by the
goal that proposed it.
"""

from __future__ import annotations

from typing import Any

import pytest
from goal_fakes import BINARY, CONTINUOUS

import planexs.goals  # noqa: F401
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.core.resolveComponent import resolveComponent
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.goals.LevelSetGoal import LevelSetGoal
from planexs.goals.LevelSetGoalConfig import LevelSetGoalConfig
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.goals.OutcomeConstraint import OutcomeConstraint

YIELD, COST = CONTINUOUS


def optimize(**fields: Any) -> OptimizeGoal:
    """An optimize goal over the outcomes of `goal_fakes.makeProblem`."""
    return OptimizeGoal(OptimizeGoalConfig(**fields))


CASES: dict[str, AbstractGoal[Any]] = {
    "one objective": optimize(outcomes={YIELD: "maximize"}),
    "weighted objectives": optimize(
        outcomes={YIELD: "maximize", COST: "minimize"}, weights={YIELD: 2.0, COST: 1.0}
    ),
    "one objective with a limit": optimize(
        outcomes={YIELD: "maximize"},
        outcome_constraints=[OutcomeConstraint(outcome=COST, comparator="<=", bound=4.0)],
    ),
    "level set, continuous": LevelSetGoal(LevelSetGoalConfig(outcome=YIELD, level=0.5)),
    "level set, binary": LevelSetGoal(LevelSetGoalConfig(outcome=BINARY)),
    "explore, every outcome": ExploreGoal(ExploreGoalConfig()),
    "explore, named outcomes": ExploreGoal(ExploreGoalConfig(outcomes=[YIELD])),
}


class TestOptimize:
    @pytest.mark.parametrize(
        "name", ["one objective", "weighted objectives", "one objective with a limit"]
    )
    def test_a_scalar_objective_is_answered_by_the_best_observed_point(
        self, name: str
    ) -> None:
        assert CASES[name].defaultAnalyses() == [{"type": "best_observed_v1"}]

    def test_several_unweighted_objectives_have_no_default_until_the_pareto_front_exists(
        self,
    ) -> None:
        # A Pareto problem is answered by a front (roadmap task P7-03), which is not written,
        # so the goal proposes nothing; `best_observed_v1` would be refused for it.
        goal = optimize(outcomes={YIELD: "maximize", COST: "minimize"})

        assert goal.defaultAnalyses() == []

    def test_the_best_posterior_mean_is_not_a_default_because_it_needs_a_surrogate(
        self,
    ) -> None:
        names = {a["type"] for a in CASES["one objective"].defaultAnalyses()}

        assert "best_posterior_mean_v1" not in names


class TestLevelSet:
    @pytest.mark.parametrize("name", ["level set, continuous", "level set, binary"])
    def test_the_level_set_estimate_answers_it_for_either_outcome_kind(
        self, name: str
    ) -> None:
        assert CASES[name].defaultAnalyses() == [{"type": "level_set_estimate_v1"}]


class TestExplore:
    @pytest.mark.parametrize("name", ["explore, every outcome", "explore, named outcomes"])
    def test_the_leave_one_out_diagnostics_answer_it(self, name: str) -> None:
        assert CASES[name].defaultAnalyses() == [{"type": "loo_cross_validation_v1"}]

    def test_parameter_importance_is_not_a_default_because_constraints_refuse_it(self) -> None:
        names = {a["type"] for a in CASES["explore, every outcome"].defaultAnalyses()}

        assert "parameter_importance_v1" not in names


class TestWhatIsHandedOut:
    @pytest.mark.parametrize("name", sorted(CASES))
    def test_each_call_gives_a_new_list_of_new_mappings(self, name: str) -> None:
        goal = CASES[name]
        first = goal.defaultAnalyses()
        for proposed in first:
            proposed["type"] = "edited"
            proposed["extra"] = 1
        first.append({"type": "added"})

        assert [a["type"] for a in goal.defaultAnalyses()] != [a["type"] for a in first]
        assert all(a["type"] != "edited" and "extra" not in a for a in goal.defaultAnalyses())

    @pytest.mark.parametrize("name", sorted(CASES))
    def test_the_proposal_is_plain_data_that_names_only_a_type(self, name: str) -> None:
        # Every number of an analysis is a field of its own schema, with its default there
        # (specification 3.4); a goal states which analysis, and never how it is set.
        for proposed in CASES[name].defaultAnalyses():
            assert set(proposed) == {"type"}
            assert isinstance(proposed["type"], str)


class TestTruthToTheRegistry:
    @pytest.mark.parametrize("name", sorted(CASES))
    def test_every_proposed_analysis_is_registered_and_validates_with_its_defaults(
        self, name: str
    ) -> None:
        for proposed in CASES[name].defaultAnalyses():
            resolved = resolveComponent(analysisRegistry(), proposed)

            assert resolved.config.type == proposed["type"]

    @pytest.mark.parametrize("name", sorted(CASES))
    def test_what_a_proposed_analysis_needs_of_the_goal_the_goal_supports(
        self, name: str
    ) -> None:
        # An analysis may need a surrogate, which the study supplies; what it needs about the
        # goal itself (its type and how many objectives) must be what the goal declares, or the
        # default would fail the compatibility check on the very goal that proposed it.
        goal = CASES[name]
        for proposed in goal.defaultAnalyses():
            needs = resolveComponent(analysisRegistry(), proposed).entry.needs
            about_the_goal = {tag for tag in needs if tag.startswith(("goal:", "objectives:"))}

            assert about_the_goal <= goal.supports, (name, proposed["type"])
