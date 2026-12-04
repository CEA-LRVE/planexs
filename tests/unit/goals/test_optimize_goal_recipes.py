"""Unit tests for the recipes of the `optimize_v1` goal (roadmap task P6-07, specification 5.7,
5.9, FR4).

What is tested: what the goal proposes (two recipes, in order of preference, each a complete
configuration of the composed policy that the real schema accepts), that the proposal does not
depend on what the goal states (the capability tags choose, in `test_choose_recipe.py`), and
the size of the initial design, the only number in a recipe: how it follows the number of
searched parameters and that it comes from the goal's `recipe` setting and from nowhere else.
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
from planexs import Categorical, Derived, Fixed, Real, SearchSpace
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.goals.OptimizeRecipeConfig import OptimizeRecipeConfig
from planexs.goals.optimizeRecipes import optimizeRecipes
from planexs.goals.OutcomeConstraint import OutcomeConstraint
from planexs.policies.ComposedPolicyConfig import ComposedPolicyConfig

ONE_OBJECTIVE: dict[str, Any] = {"outcomes": {"yield": "maximize"}}


def goalOf(**fields: Any) -> OptimizeGoal:
    """An optimize goal for one objective, with the given fields of its configuration."""
    return OptimizeGoal(OptimizeGoalConfig(**{**ONE_OBJECTIVE, **fields}))


def acquisitionsOf(recipes: list[dict[str, Any]]) -> list[str]:
    """The registered name of the acquisition of each recipe, in order."""
    return [recipe["acquisition"]["type"] for recipe in recipes]


def sizeOf(recipe: dict[str, Any]) -> int:
    """The number of points of the initial design of a recipe."""
    size = recipe["design"]["n_points"]
    assert isinstance(size, int)
    return size


class TestWhatTheGoalProposes:
    def test_two_recipes_are_proposed_in_order_of_preference(self) -> None:
        recipes = goalOf().recipes(makeProblem())

        assert acquisitionsOf(recipes) == ["qlog_nei_v1", "qlog_nehvi_v1"]

    def test_a_recipe_is_the_composed_policy_over_the_four_components_of_the_card(
        self,
    ) -> None:
        recipes = goalOf().recipes(makeProblem(n_parameters=2))

        assert recipes == [
            {
                "type": "composed_v1",
                "design": {"type": "sobol_v1", "n_points": 5},
                "surrogate": {"type": "single_task_gp_v1"},
                "acquisition": {"type": acquisition},
                "acquisition_optimizer": {"type": "botorch_mixed_v1"},
            }
            for acquisition in ("qlog_nei_v1", "qlog_nehvi_v1")
        ]

    def test_the_two_recipes_differ_only_in_the_acquisition(self) -> None:
        first, second = goalOf().recipes(makeProblem())

        assert {**first, "acquisition": None} == {**second, "acquisition": None}

    @pytest.mark.parametrize(
        "fields",
        [
            ONE_OBJECTIVE,
            {"outcomes": {"yield": "maximize", "cost": "minimize"}},
            {
                "outcomes": {"yield": "maximize", "cost": "minimize"},
                "weights": {"yield": 2.0, "cost": 0.5},
            },
            {
                **ONE_OBJECTIVE,
                "outcome_constraints": [
                    OutcomeConstraint(outcome="cost", comparator="<=", bound=5.0)
                ],
            },
        ],
        ids=["one objective", "several unweighted", "several weighted", "with a constraint"],
    )
    def test_the_proposal_does_not_depend_on_what_the_goal_states(
        self, fields: dict[str, Any]
    ) -> None:
        # The tags decide which recipe is used: the acquisition of the first needs
        # `objectives:single`, the second `objectives:multi`, and the goal supports one. A
        # goal that picked by reading its own configuration would repeat that rule.
        problem = makeProblem()

        proposed = OptimizeGoal(OptimizeGoalConfig(**fields)).recipes(problem)

        assert proposed == goalOf().recipes(problem)

    def test_each_recipe_is_a_valid_configuration_of_the_composed_policy(self) -> None:
        # The real schema resolves every nested component through its registry, so this fails
        # if a recipe names a component that does not exist or a setting it does not have.
        for recipe in goalOf().recipes(makeProblem(n_parameters=3)):
            config = validateConfig(ComposedPolicyConfig, recipe)

            assert config.design.type == "sobol_v1"
            assert config.surrogate.type == "single_task_gp_v1"
            assert config.acquisition.type == recipe["acquisition"]["type"]
            assert config.acquisition_optimizer.type == "botorch_mixed_v1"

    def test_the_model_phase_starts_when_the_initial_design_ends(self) -> None:
        for recipe in goalOf().recipes(makeProblem(n_parameters=4)):
            resolved = toResolvedConfig(validateConfig(ComposedPolicyConfig, recipe))

            assert resolved["model_phase_start"] == sizeOf(recipe)

    def test_each_call_returns_new_dictionaries(self) -> None:
        goal = goalOf()
        problem = makeProblem()
        first = goal.recipes(problem)
        first[0]["design"]["n_points"] = 999
        first[1]["acquisition"]["type"] = "changed"
        del first[0]["surrogate"]

        assert goal.recipes(problem) == goalOf().recipes(problem)
        assert sizeOf(goal.recipes(problem)[0]) != 999

    def test_the_function_and_the_goal_agree(self) -> None:
        problem = makeProblem(n_parameters=7)

        assert optimizeRecipes(problem, OptimizeRecipeConfig()) == goalOf().recipes(problem)


class TestTheInitialDesign:
    @pytest.mark.parametrize(
        ("n_parameters", "expected"),
        [(1, 5), (2, 5), (3, 6), (4, 8), (10, 20)],
    )
    def test_it_is_twice_the_dimension_and_at_least_five_points(
        self, n_parameters: int, expected: int
    ) -> None:
        # The budget of the default strategy of the 0.1.0 layer, which was Ax's.
        recipes = goalOf().recipes(makeProblem(n_parameters))

        assert [sizeOf(recipe) for recipe in recipes] == [expected, expected]

    @pytest.mark.parametrize(
        ("per_dimension", "floor", "n_parameters", "expected"),
        [
            (4, 3, 1, 4),  # the product is above the floor
            (4, 30, 3, 30),  # the floor is above the product
            (1, 3, 3, 3),  # they are equal
            (3, 1, 5, 15),
            (1, 1, 1, 1),  # the smallest design the settings allow
        ],
    )
    def test_the_numbers_come_from_the_recipe_setting_of_the_goal(
        self, per_dimension: int, floor: int, n_parameters: int, expected: int
    ) -> None:
        goal = goalOf(
            recipe={"initial_points_per_dimension": per_dimension, "min_initial_points": floor}
        )

        sizes = [sizeOf(recipe) for recipe in goal.recipes(makeProblem(n_parameters))]

        assert sizes == [expected, expected]

    def test_each_setting_changes_the_size_on_its_own(self) -> None:
        problem = makeProblem(n_parameters=4)  # 2 * 4 = 8 with the defaults

        more_per_dimension = goalOf(recipe={"initial_points_per_dimension": 5})
        higher_floor = goalOf(recipe={"min_initial_points": 11})

        assert sizeOf(more_per_dimension.recipes(problem)[0]) == 20
        assert sizeOf(higher_floor.recipes(problem)[0]) == 11

    def test_the_size_is_not_rounded_to_a_power_of_two(self) -> None:
        # 2 * 5 = 10 and 2 * 3 = 6: the number of points a study spends is the one the
        # settings say, and a Sobol sequence is not kept balanced at that price.
        assert sizeOf(goalOf().recipes(makeProblem(n_parameters=5))[0]) == 10
        assert sizeOf(goalOf().recipes(makeProblem(n_parameters=3))[0]) == 6

    def test_a_fixed_and_a_derived_parameter_add_nothing(self) -> None:
        problem = Problem(
            search_space=SearchSpace(
                [
                    *(Real(f"x{index}", 0.0, 1.0) for index in range(5)),
                    Fixed("batch", 32),
                    Derived("total", "x0 + x1", "float"),
                ]
            ),
            outcomes=[Outcome(name="yield", type="continuous")],
        )

        assert sizeOf(goalOf().recipes(problem)[0]) == 10  # five searched parameters

    def test_a_choice_adds_one_however_many_values_it_has(self) -> None:
        problem = Problem(
            search_space=SearchSpace(
                [
                    *(Real(f"x{index}", 0.0, 1.0) for index in range(3)),
                    Categorical("k", list("abcdef")),
                ]
            ),
            outcomes=[Outcome(name="yield", type="continuous")],
        )

        assert sizeOf(goalOf().recipes(problem)[0]) == 8  # four searched parameters

    def test_a_space_with_nothing_to_search_gets_the_floor(self) -> None:
        problem = Problem(
            search_space=SearchSpace([Fixed("batch", 32)]),
            outcomes=[Outcome(name="yield", type="continuous")],
        )

        assert sizeOf(goalOf().recipes(problem)[0]) == 5

    def test_a_setting_below_one_is_refused_before_a_recipe_can_use_it(self) -> None:
        # The design needs at least one point (`n_points` has `ge=1`): the schema of the
        # settings guarantees it, so a recipe is never built with an invalid size.
        with pytest.raises(ValueError, match="min_initial_points"):
            OptimizeGoalConfig(**ONE_OBJECTIVE, recipe={"min_initial_points": 0})
