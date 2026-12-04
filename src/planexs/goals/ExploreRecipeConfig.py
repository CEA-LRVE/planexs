"""The numbers of the recipe of the `explore_v1` goal."""

from __future__ import annotations

from planexs.goals.InitialDesignRecipeConfig import InitialDesignRecipeConfig


class ExploreRecipeConfig(InitialDesignRecipeConfig):
    """The settings of the recipe that the `explore_v1` goal proposes (specification 5.7, 5.9,
    FR21).

    The goal holds it under the name `recipe` in its configuration (`ExploreGoalConfig`), and
    `exploreRecipes` reads it. The fields, their defaults and their descriptions are those of
    `InitialDesignRecipeConfig`, which every goal shares.
    """
