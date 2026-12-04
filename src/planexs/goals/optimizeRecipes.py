"""The recipes of the `optimize_v1` goal."""

from __future__ import annotations

from typing import Any

from planexs.domain.Problem import Problem
from planexs.goals.OptimizeRecipeConfig import OptimizeRecipeConfig
from planexs.goals.searchedDimension import searchedDimension


def optimizeRecipes(problem: Problem, config: OptimizeRecipeConfig) -> list[dict[str, Any]]:
    """The policy configurations that the `optimize_v1` goal proposes for a problem, in order
    of preference (specification 5.7, 5.9, FR4).

    Both recipes are the composed policy with the same four components, a Sobol design, a
    single-task GP, the mixed optimizer, and they differ in one, the acquisition:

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
    `config`: the points that each searched parameter adds, but not fewer than the floor
    (`OptimizeRecipeConfig`). A recipe that a plugin component changes, in the way of a
    different surrogate, is a different recipe and not a setting here.

    Args:
        problem: The problem the study is built for, which sets the size of the initial design
            through the number of parameters that are searched.
        config: The numbers of the recipes, `recipe` of the goal's configuration.

    Returns:
        New dictionaries, each a complete configuration of the `composed_v1` policy, that a
        caller may change without changing what the next call returns. The `n_points` of the
        design is a whole number of at least 1, since both settings are.
    """
    n_points = max(
        config.min_initial_points,
        config.initial_points_per_dimension * searchedDimension(problem),
    )
    return [_recipe(acquisition, n_points) for acquisition in ("qlog_nei_v1", "qlog_nehvi_v1")]


def _recipe(acquisition: str, n_points: int) -> dict[str, Any]:
    """One recipe: the composed policy with a Sobol design of `n_points`, a single-task GP,
    the given acquisition and the mixed optimizer.

    Every component but the design is written with its `type` alone, so that its own defaults
    apply and the resolved configuration writes them out (specification 3.4, 5.11).

    Args:
        acquisition: The registered name of the acquisition.
        n_points: The size of the initial design.

    Returns:
        A new dictionary.
    """
    return {
        "type": "composed_v1",
        "design": {"type": "sobol_v1", "n_points": n_points},
        "surrogate": {"type": "single_task_gp_v1"},
        "acquisition": {"type": acquisition},
        "acquisition_optimizer": {"type": "botorch_mixed_v1"},
    }
