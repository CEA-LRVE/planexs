"""The recipes of the `level_set_v1` goal."""

from __future__ import annotations

from typing import Any

from planexs.domain.Problem import Problem
from planexs.goals.composedRecipe import composedRecipe
from planexs.goals.LevelSetRecipeConfig import LevelSetRecipeConfig


def levelSetRecipes(problem: Problem, config: LevelSetRecipeConfig) -> list[dict[str, Any]]:
    """The policy configurations that the `level_set_v1` goal proposes for a problem, in order
    of preference (specification 5.7, 5.9, FR20).

    Both recipes are the composed policy with the same four components, a Sobol design, the
    straddle acquisition, the mixed optimizer (`composedRecipe`), and they differ in one, the
    surrogate:

    1. `single_task_gp_v1`, the exact Gaussian process, for a continuous outcome;
    2. `variational_gp_classifier_v1`, the approximate classifier read in its latent space,
       for a binary outcome.

    Both are always proposed, and which one is used is decided by compatibility and not by this
    function: the Gaussian process supports only `outcome_kind:continuous` and the classifier
    only `outcome_kind:binary`, and the problem needs the kind of its outcome, so the study
    keeps the first recipe that passes the check and skips the other (`chooseRecipe`). That is
    what keeps the exact process away from a binary outcome, where it would treat the labels
    as numbers. A function that read the kind of the outcome to pick one would repeat the rule
    that the tags already hold, and could drift from it. The straddle needs only the mean and
    the standard deviation of the posterior (`posterior:marginal_normal`), which both
    surrogates give, and it reads the level from the goal, so the level is not in the recipe.

    The only number in a recipe is the size of the initial design, and it is computed from
    `config` (`LevelSetRecipeConfig`).

    Args:
        problem: The problem the study is built for, which sets the size of the initial design
            through the number of parameters that are searched.
        config: The numbers of the recipes, `recipe` of the goal's configuration.

    Returns:
        New dictionaries, each a complete configuration of the `composed_v1` policy, that a
        caller may change without changing what the next call returns.
    """
    return [
        composedRecipe(problem, config, surrogate=surrogate, acquisition="straddle_v1")
        for surrogate in ("single_task_gp_v1", "variational_gp_classifier_v1")
    ]
