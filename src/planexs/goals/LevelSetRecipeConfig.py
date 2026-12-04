"""The numbers of the recipes of the `level_set_v1` goal."""

from __future__ import annotations

from planexs.goals.InitialDesignRecipeConfig import InitialDesignRecipeConfig


class LevelSetRecipeConfig(InitialDesignRecipeConfig):
    """The settings of the recipes that the `level_set_v1` goal proposes (specification 5.7,
    5.9, FR20).

    The goal holds it under the name `recipe` in its configuration (`LevelSetGoalConfig`), and
    `levelSetRecipes` reads it. The fields, their defaults and their descriptions are those of
    `InitialDesignRecipeConfig`, which every goal shares. They size the initial design of both
    recipes, the one with the Gaussian process for a continuous outcome and the one with the
    classifier for a binary outcome.
    """
