"""Unit tests for the recipes of the `level_set_v1` goal (roadmap task P6-08, specification
5.7, 5.9, FR20).

What is tested: what the goal proposes (two recipes, in order of preference, each a complete
configuration of the composed policy that the real schema accepts), that the proposal does
not depend on the kind of the outcome or on the level (the capability tags choose, in
`test_choose_recipe_level_set_and_explore.py`), and that the numbers come from the goal's
`recipe` setting. The size of the initial design is tested with the shared builder
(`test_composed_recipe.py`).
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
from planexs.goals.LevelSetGoal import LevelSetGoal
from planexs.goals.LevelSetGoalConfig import LevelSetGoalConfig
from planexs.goals.LevelSetRecipeConfig import LevelSetRecipeConfig
from planexs.goals.levelSetRecipes import levelSetRecipes
from planexs.policies.ComposedPolicyConfig import ComposedPolicyConfig


def goalOf(**fields: Any) -> LevelSetGoal:
    """A level-set goal for the continuous outcome `yield` at the level 1, with the given
    fields of its configuration."""
    return LevelSetGoal(LevelSetGoalConfig(**{"outcome": "yield", "level": 1.0, **fields}))


def surrogatesOf(recipes: list[dict[str, Any]]) -> list[str]:
    """The registered name of the surrogate of each recipe, in order."""
    return [recipe["surrogate"]["type"] for recipe in recipes]


def pointsOf(recipe: dict[str, Any]) -> int:
    """The number of points of the initial design of a recipe."""
    points = recipe["design"]["n_points"]
    assert isinstance(points, int)
    return points


class TestWhatTheGoalProposes:
    def test_two_recipes_are_proposed_in_order_of_preference(self) -> None:
        recipes = goalOf().recipes(makeProblem())

        assert surrogatesOf(recipes) == ["single_task_gp_v1", "variational_gp_classifier_v1"]

    def test_a_recipe_is_the_composed_policy_over_the_four_components_of_the_card(
        self,
    ) -> None:
        recipes = goalOf().recipes(makeProblem(n_parameters=2))

        assert recipes == [
            {
                "type": "composed_v1",
                "design": {"type": "sobol_v1", "n_points": 5},
                "surrogate": {"type": surrogate},
                "acquisition": {"type": "straddle_v1"},
                "acquisition_optimizer": {"type": "botorch_mixed_v1"},
            }
            for surrogate in ("single_task_gp_v1", "variational_gp_classifier_v1")
        ]

    def test_the_two_recipes_differ_only_in_the_surrogate(self) -> None:
        first, second = goalOf().recipes(makeProblem())

        assert {**first, "surrogate": None} == {**second, "surrogate": None}

    @pytest.mark.parametrize(
        "fields",
        [
            {"outcome": "yield", "level": 1.0},
            {"outcome": "yield", "level": -4.5},
            {"outcome": "phase"},
            {"outcome": "phase", "level": 0.25},
            {"outcome": "phase", "binary_level": 0.8},
        ],
        ids=[
            "continuous",
            "continuous below zero",
            "binary",
            "binary level",
            "binary default",
        ],
    )
    def test_the_proposal_does_not_depend_on_the_outcome_or_the_level(
        self, fields: dict[str, Any]
    ) -> None:
        # The tags decide which recipe is used: the classifier supports only
        # `outcome_kind:binary` and the Gaussian process only `outcome_kind:continuous`, so
        # the first recipe that fits the problem is the right one. A goal that read the kind
        # of its outcome to pick would repeat that rule.
        problem = makeProblem()

        proposed = LevelSetGoal(LevelSetGoalConfig(**fields)).recipes(problem)

        assert proposed == goalOf().recipes(problem)

    def test_each_recipe_is_a_valid_configuration_of_the_composed_policy(self) -> None:
        # The real schema resolves every nested component through its registry, so this fails
        # if a recipe names a component that does not exist or a setting it does not have.
        for recipe in goalOf().recipes(makeProblem(n_parameters=3)):
            config = validateConfig(ComposedPolicyConfig, recipe)

            assert config.design.type == "sobol_v1"
            assert config.surrogate.type == recipe["surrogate"]["type"]
            assert config.acquisition.type == "straddle_v1"
            assert config.acquisition_optimizer.type == "botorch_mixed_v1"

    def test_the_model_phase_starts_when_the_initial_design_ends(self) -> None:
        for recipe in goalOf().recipes(makeProblem(n_parameters=4)):
            resolved = toResolvedConfig(validateConfig(ComposedPolicyConfig, recipe))

            assert resolved["model_phase_start"] == pointsOf(recipe)

    def test_each_call_returns_new_dictionaries(self) -> None:
        goal = goalOf()
        problem = makeProblem()
        first = goal.recipes(problem)
        first[0]["design"]["n_points"] = 999
        first[1]["surrogate"]["type"] = "changed"
        del first[0]["acquisition"]

        assert goal.recipes(problem) == goalOf().recipes(problem)
        assert pointsOf(goal.recipes(problem)[0]) != 999

    def test_the_function_and_the_goal_agree(self) -> None:
        problem = makeProblem(n_parameters=7)

        assert levelSetRecipes(problem, LevelSetRecipeConfig()) == goalOf().recipes(problem)


class TestTheInitialDesign:
    @pytest.mark.parametrize(("n_parameters", "expected"), [(1, 5), (2, 5), (3, 6), (10, 20)])
    def test_it_is_twice_the_dimension_and_at_least_five_points(
        self, n_parameters: int, expected: int
    ) -> None:
        recipes = goalOf().recipes(makeProblem(n_parameters))

        assert [pointsOf(recipe) for recipe in recipes] == [expected, expected]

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

        sizes = [pointsOf(recipe) for recipe in goal.recipes(makeProblem(n_parameters))]

        assert sizes == [expected, expected]

    def test_the_setting_is_part_of_the_configuration_of_the_goal(self) -> None:
        config = LevelSetGoalConfig(
            outcome="yield",
            level=1.0,
            recipe={"initial_points_per_dimension": 3, "min_initial_points": 7},
        )

        assert config.recipe == LevelSetRecipeConfig(
            initial_points_per_dimension=3, min_initial_points=7
        )

    def test_a_setting_below_one_is_refused_before_a_recipe_can_use_it(self) -> None:
        with pytest.raises(ValueError, match="min_initial_points"):
            LevelSetGoalConfig(outcome="yield", level=1.0, recipe={"min_initial_points": 0})
