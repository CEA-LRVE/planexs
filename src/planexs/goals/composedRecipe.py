"""The policy configuration that the recipes of every goal are made of."""

from __future__ import annotations

from typing import Any

from planexs.domain.Problem import Problem
from planexs.goals.InitialDesignRecipeConfig import InitialDesignRecipeConfig
from planexs.goals.searchedDimension import searchedDimension


def composedRecipe(
    problem: Problem,
    config: InitialDesignRecipeConfig,
    *,
    surrogate: str,
    acquisition: str,
) -> dict[str, Any]:
    """One recipe: the composed policy with a Sobol design, the given surrogate and
    acquisition, and the mixed optimizer (specification 5.7, 5.9).

    The recipes of the goals differ in the surrogate and the acquisition, which are what the
    goal is about (a Gaussian process or a classifier, an improvement or a straddle), and are
    the same in the rest: the design that draws the first points, and the optimizer that
    searches mixed spaces and constraints. So the shape of the configuration is written here,
    once, and a goal names what is its own.

    The only number is the size of the initial design, and it is computed from `config`: the
    points that each searched parameter adds, but not fewer than the floor
    (`InitialDesignRecipeConfig`). Every component but the design is written with its `type`
    alone, so that its own defaults apply and the resolved configuration writes them out
    (specification 3.4, 5.11).

    Args:
        problem: The problem the study is built for, which sets the size of the initial design
            through the number of parameters that are searched.
        config: The numbers of the recipes, `recipe` of the goal's configuration.
        surrogate: The registered name of the surrogate.
        acquisition: The registered name of the acquisition.

    Returns:
        A new dictionary, a complete configuration of the `composed_v1` policy, that a caller
        may change without changing what the next call returns. The `n_points` of the design
        is a whole number of at least 1, since both settings are.
    """
    n_points = max(
        config.min_initial_points,
        config.initial_points_per_dimension * searchedDimension(problem),
    )
    return {
        "type": "composed_v1",
        "design": {"type": "sobol_v1", "n_points": n_points},
        "surrogate": {"type": surrogate},
        "acquisition": {"type": acquisition},
        "acquisition_optimizer": {"type": "botorch_mixed_v1"},
    }
