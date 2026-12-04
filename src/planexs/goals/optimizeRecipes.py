"""The recipes of the `optimize_v1` goal."""

from __future__ import annotations

from typing import Any

from planexs.domain.Problem import Problem
from planexs.goals.composedRecipe import composedRecipe
from planexs.goals.OptimizeRecipeConfig import OptimizeRecipeConfig


def optimizeRecipes(problem: Problem, config: OptimizeRecipeConfig) -> list[dict[str, Any]]:
    """The policy configurations that the `optimize_v1` goal proposes for a problem, in order
    of preference (specification 5.7, 5.9, FR4).

    Both recipes are the composed policy with the same four components, a Sobol design, a
    single-task GP, the mixed optimizer (`composedRecipe`), and they differ in one, the
    acquisition:

    1. `qlog_nei_v1`, noisy expected improvement, for one objective (one outcome, or several
       that the goal's weights make into one);
    2. `qlog_nehvi_v1`, noisy expected hypervolume improvement, for several unweighted
       objectives.

    Both are always proposed, and which one is used is decided by compatibility and not by this
    function: the acquisition of the first needs `objectives:single` and that of the second
    needs `objectives:multi`, and the goal supports only the one that its own configuration
    states, so the study keeps the first recipe that passes the check and skips the other
    (`chooseRecipe`). A function that read the goal's configuration to pick one would repeat
    the rule that the tags already hold, and could drift from it.

    The only number in a recipe is the size of the initial design, and it is computed from
    `config` (`OptimizeRecipeConfig`). A recipe that a plugin component changes, in the way of
    a different surrogate, is a different recipe and not a setting here.

    Args:
        problem: The problem the study is built for, which sets the size of the initial design
            through the number of parameters that are searched.
        config: The numbers of the recipes, `recipe` of the goal's configuration.

    Returns:
        New dictionaries, each a complete configuration of the `composed_v1` policy, that a
        caller may change without changing what the next call returns.
    """
    return [
        composedRecipe(problem, config, surrogate="single_task_gp_v1", acquisition=acquisition)
        for acquisition in ("qlog_nei_v1", "qlog_nehvi_v1")
    ]
