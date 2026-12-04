"""Unit tests for `composedRecipe`: the policy configuration that every goal's recipes are made
of (roadmap tasks P6-07 and P6-08, specification 5.7, 5.9, FR4, FR20, FR21).

What is tested here is what the recipes of the goals share: the shape of the configuration, the
components that are always the same, and the size of the initial design. What each goal puts in
its recipes is tested with the goal.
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
from planexs.goals.composedRecipe import composedRecipe
from planexs.goals.ExploreRecipeConfig import ExploreRecipeConfig
from planexs.goals.InitialDesignRecipeConfig import InitialDesignRecipeConfig
from planexs.goals.LevelSetRecipeConfig import LevelSetRecipeConfig
from planexs.goals.OptimizeRecipeConfig import OptimizeRecipeConfig
from planexs.policies.ComposedPolicyConfig import ComposedPolicyConfig

SURROGATE = "single_task_gp_v1"
ACQUISITION = "qlog_nei_v1"


def recipeFor(
    problem: Problem, config: InitialDesignRecipeConfig | None = None, **names: str
) -> dict[str, Any]:
    """A recipe for the problem, with the Gaussian process and noisy expected improvement
    unless other components are named."""
    return composedRecipe(
        problem,
        config or InitialDesignRecipeConfig(),
        **{"surrogate": SURROGATE, "acquisition": ACQUISITION, **names},
    )


def pointsOf(recipe: dict[str, Any]) -> int:
    """The number of points of the initial design of a recipe."""
    points = recipe["design"]["n_points"]
    assert isinstance(points, int)
    return points


def problemOver(*parameters: object) -> Problem:
    """A problem over the given parameters, with one continuous outcome."""
    return Problem(
        search_space=SearchSpace(list(parameters)),  # type: ignore[arg-type]
        outcomes=[Outcome(name="yield", type="continuous")],
    )


class TestTheShape:
    def test_it_is_the_composed_policy_over_a_sobol_design_and_the_mixed_optimizer(
        self,
    ) -> None:
        recipe = recipeFor(makeProblem(n_parameters=2))

        assert recipe == {
            "type": "composed_v1",
            "design": {"type": "sobol_v1", "n_points": 5},
            "surrogate": {"type": SURROGATE},
            "acquisition": {"type": ACQUISITION},
            "acquisition_optimizer": {"type": "botorch_mixed_v1"},
        }

    @pytest.mark.parametrize(
        ("surrogate", "acquisition"),
        [
            ("variational_gp_classifier_v1", "straddle_v1"),
            ("single_task_gp_v1", "neg_integrated_variance_v1"),
        ],
    )
    def test_the_surrogate_and_the_acquisition_are_the_ones_named(
        self, surrogate: str, acquisition: str
    ) -> None:
        recipe = recipeFor(makeProblem(), surrogate=surrogate, acquisition=acquisition)

        assert recipe["surrogate"] == {"type": surrogate}
        assert recipe["acquisition"] == {"type": acquisition}

    def test_a_component_is_written_with_its_type_alone_so_that_its_defaults_apply(
        self,
    ) -> None:
        recipe = recipeFor(makeProblem())

        for part in ("surrogate", "acquisition", "acquisition_optimizer"):
            assert list(recipe[part]) == ["type"], part

    def test_it_is_a_valid_configuration_of_the_composed_policy(self) -> None:
        recipe = recipeFor(makeProblem(n_parameters=4))

        config = validateConfig(ComposedPolicyConfig, recipe)

        assert toResolvedConfig(config)["model_phase_start"] == pointsOf(recipe)

    def test_each_call_returns_a_new_dictionary(self) -> None:
        problem = makeProblem()
        first = recipeFor(problem)
        first["design"]["n_points"] = 999
        del first["surrogate"]

        assert recipeFor(problem) == recipeFor(makeProblem())
        assert pointsOf(recipeFor(problem)) != 999


class TestTheInitialDesign:
    @pytest.mark.parametrize(
        ("n_parameters", "expected"), [(1, 5), (2, 5), (3, 6), (4, 8), (10, 20)]
    )
    def test_it_is_twice_the_dimension_and_at_least_five_points(
        self, n_parameters: int, expected: int
    ) -> None:
        assert pointsOf(recipeFor(makeProblem(n_parameters))) == expected

    @pytest.mark.parametrize(
        ("per_dimension", "floor", "n_parameters", "expected"),
        [
            (4, 3, 1, 4),  # the product is above the floor
            (4, 30, 3, 30),  # the floor is above the product
            (1, 3, 3, 3),  # they are equal
            (1, 1, 1, 1),  # the smallest design the settings allow
        ],
    )
    def test_the_numbers_come_from_the_settings_it_is_given(
        self, per_dimension: int, floor: int, n_parameters: int, expected: int
    ) -> None:
        config = InitialDesignRecipeConfig(
            initial_points_per_dimension=per_dimension, min_initial_points=floor
        )

        assert pointsOf(recipeFor(makeProblem(n_parameters), config)) == expected

    @pytest.mark.parametrize(
        "schema",
        [OptimizeRecipeConfig, LevelSetRecipeConfig, ExploreRecipeConfig],
        ids=["optimize", "level set", "explore"],
    )
    def test_the_settings_of_every_goal_are_read_the_same_way(
        self, schema: type[InitialDesignRecipeConfig]
    ) -> None:
        config = schema(initial_points_per_dimension=6, min_initial_points=3)

        assert pointsOf(recipeFor(makeProblem(n_parameters=2), config)) == 12

    def test_a_fixed_and_a_derived_parameter_add_nothing(self) -> None:
        problem = problemOver(
            *(Real(f"x{index}", 0.0, 1.0) for index in range(5)),
            Fixed("batch", 32),
            Derived("total", "x0 + x1", "float"),
        )

        assert pointsOf(recipeFor(problem)) == 10  # five searched parameters

    def test_a_choice_adds_one_however_many_values_it_has(self) -> None:
        problem = problemOver(
            *(Real(f"x{index}", 0.0, 1.0) for index in range(3)),
            Categorical("k", list("abcdef")),
        )

        assert pointsOf(recipeFor(problem)) == 8  # four searched parameters

    def test_a_space_with_nothing_to_search_gets_the_floor(self) -> None:
        assert pointsOf(recipeFor(problemOver(Fixed("batch", 32)))) == 5

    def test_the_size_is_not_rounded_to_a_power_of_two(self) -> None:
        assert pointsOf(recipeFor(makeProblem(n_parameters=5))) == 10
        assert pointsOf(recipeFor(makeProblem(n_parameters=3))) == 6
