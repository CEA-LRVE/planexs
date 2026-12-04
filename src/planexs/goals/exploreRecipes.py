"""The recipes of the `explore_v1` goal."""

from __future__ import annotations

from typing import Any

from planexs.domain.Problem import Problem
from planexs.goals.composedRecipe import composedRecipe
from planexs.goals.ExploreRecipeConfig import ExploreRecipeConfig


def exploreRecipes(problem: Problem, config: ExploreRecipeConfig) -> list[dict[str, Any]]:
    """The policy configurations that the `explore_v1` goal proposes for a problem, in order
    of preference (specification 5.7, 5.9, FR21): one.

    It is the composed policy with a Sobol design, the single-task GP, the negative integrated
    variance and the mixed optimizer (`composedRecipe`). The negative integrated variance is
    the acquisition of an exploration: it scores a candidate by how little the model would
    still be unsure of over the whole space once the candidate is measured, with no direction.
    It needs a Gaussian posterior (`posterior:gaussian`), which the exact process gives and a
    classifier does not, so the recipe serves the continuous outcomes, and a problem with a
    binary outcome has no recipe and the study says so (`chooseRecipe`). The mixed optimizer
    needs the acquisition to be differentiable (`acquisition:differentiable`), which the
    negative integrated variance declares since this recipe.

    The only number in a recipe is the size of the initial design, and it is computed from
    `config` (`ExploreRecipeConfig`).

    Args:
        problem: The problem the study is built for, which sets the size of the initial design
            through the number of parameters that are searched.
        config: The numbers of the recipes, `recipe` of the goal's configuration.

    Returns:
        A new list of one new dictionary, a complete configuration of the `composed_v1` policy,
        that a caller may change without changing what the next call returns.
    """
    return [
        composedRecipe(
            problem,
            config,
            surrogate="single_task_gp_v1",
            acquisition="neg_integrated_variance_v1",
        )
    ]
