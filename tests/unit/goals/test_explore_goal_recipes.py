"""Unit tests for the recipe of the `explore_v1` goal (roadmap task P6-08, specification 5.7,
5.9, FR21).

What is tested: what the goal proposes (one recipe, a complete configuration of the composed
policy that the real schema accepts), that the proposal does not depend on the outcomes the
goal names, and that the numbers come from the goal's `recipe` setting. The size of the
initial design is tested with the shared builder (`test_composed_recipe.py`), and which
problems the recipe can serve with `test_choose_recipe_level_set_and_explore.py`.
"""

from __future__ import annotations

from typing import Any

import pytest
from goal_fakes import makeProblem

import planexs.acquisition
import planexs.designs
import planexs.goals
import planexs.optimizers
import planexs.surrogates  # noqa: F401  importing the packages registers the components
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.goals.ExploreRecipeConfig import ExploreRecipeConfig
from planexs.goals.exploreRecipes import exploreRecipes
from planexs.policies.ComposedPolicyConfig import ComposedPolicyConfig


def goalOf(**fields: Any) -> ExploreGoal:
    """An explore goal with the given fields of its configuration (all the outcomes by
    default)."""
    return ExploreGoal(ExploreGoalConfig(**fields))


def pointsOf(recipe: dict[str, Any]) -> int:
    """The number of points of the initial design of a recipe."""
    points = recipe["design"]["n_points"]
    assert isinstance(points, int)
    return points


class TestWhatTheGoalProposes:
    def test_one_recipe_is_proposed(self) -> None:
        recipes = goalOf().recipes(makeProblem())

        assert len(recipes) == 1

    def test_the_recipe_is_the_composed_policy_over_the_components_of_the_card(self) -> None:
        recipes = goalOf().recipes(makeProblem(n_parameters=2))

        assert recipes == [
            {
                "type": "composed_v1",
                "design": {"type": "sobol_v1", "n_points": 5},
                "surrogate": {"type": "single_task_gp_v1"},
                "acquisition": {"type": "neg_integrated_variance_v1"},
                "acquisition_optimizer": {"type": "botorch_mixed_v1"},
            }
        ]

    @pytest.mark.parametrize(
        "fields",
        [
            {},
            {"outcomes": ["yield"]},
            {"outcomes": ["yield", "cost"]},
            {"outcomes": ["phase"]},
        ],
        ids=["all outcomes", "one outcome", "two outcomes", "a binary outcome"],
    )
    def test_the_proposal_does_not_depend_on_the_outcomes_the_goal_names(
        self, fields: dict[str, Any]
    ) -> None:
        # Which problems the recipe can serve is decided by the tags of its components when
        # the study is built, not by what this goal reads from its own configuration.
        problem = makeProblem()

        assert goalOf(**fields).recipes(problem) == goalOf().recipes(problem)

    def test_the_recipe_is_a_valid_configuration_of_the_composed_policy(self) -> None:
        # The real schema resolves every nested component through its registry, so this fails
        # if the recipe names a component that does not exist or a setting it does not have.
        (recipe,) = goalOf().recipes(makeProblem(n_parameters=3))

        config = validateConfig(ComposedPolicyConfig, recipe)

        assert config.design.type == "sobol_v1"
        assert config.surrogate.type == "single_task_gp_v1"
        assert config.acquisition.type == "neg_integrated_variance_v1"
        assert config.acquisition_optimizer.type == "botorch_mixed_v1"

    def test_the_model_phase_starts_when_the_initial_design_ends(self) -> None:
        (recipe,) = goalOf().recipes(makeProblem(n_parameters=4))

        resolved = toResolvedConfig(validateConfig(ComposedPolicyConfig, recipe))

        assert resolved["model_phase_start"] == pointsOf(recipe)

    def test_each_call_returns_new_dictionaries(self) -> None:
        goal = goalOf()
        problem = makeProblem()
        first = goal.recipes(problem)
        first[0]["design"]["n_points"] = 999
        first.append({})

        assert goal.recipes(problem) == goalOf().recipes(problem)
        assert len(goal.recipes(problem)) == 1

    def test_the_function_and_the_goal_agree(self) -> None:
        problem = makeProblem(n_parameters=7)

        assert exploreRecipes(problem, ExploreRecipeConfig()) == goalOf().recipes(problem)


class TestTheInitialDesign:
    @pytest.mark.parametrize(("n_parameters", "expected"), [(1, 5), (2, 5), (3, 6), (10, 20)])
    def test_it_is_twice_the_dimension_and_at_least_five_points(
        self, n_parameters: int, expected: int
    ) -> None:
        (recipe,) = goalOf().recipes(makeProblem(n_parameters))

        assert pointsOf(recipe) == expected

    @pytest.mark.parametrize(
        ("per_dimension", "floor", "n_parameters", "expected"),
        [(4, 3, 1, 4), (4, 30, 3, 30), (1, 1, 1, 1)],
    )
    def test_the_numbers_come_from_the_recipe_setting_of_the_goal(
        self, per_dimension: int, floor: int, n_parameters: int, expected: int
    ) -> None:
        goal = goalOf(
            recipe={"initial_points_per_dimension": per_dimension, "min_initial_points": floor}
        )

        (recipe,) = goal.recipes(makeProblem(n_parameters))

        assert pointsOf(recipe) == expected

    def test_the_setting_is_part_of_the_configuration_of_the_goal(self) -> None:
        config = ExploreGoalConfig(
            recipe={"initial_points_per_dimension": 3, "min_initial_points": 7}
        )

        assert config.recipe == ExploreRecipeConfig(
            initial_points_per_dimension=3, min_initial_points=7
        )

    def test_a_setting_below_one_is_refused_before_a_recipe_can_use_it(self) -> None:
        with pytest.raises(ValueError, match="initial_points_per_dimension"):
            ExploreGoalConfig(recipe={"initial_points_per_dimension": 0})
