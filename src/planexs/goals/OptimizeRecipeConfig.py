"""The numbers of the recipes of the `optimize_v1` goal."""

from __future__ import annotations

from planexs.goals.InitialDesignRecipeConfig import InitialDesignRecipeConfig


class OptimizeRecipeConfig(InitialDesignRecipeConfig):
    """The settings of the recipes that the `optimize_v1` goal proposes (specification 5.7,
    5.9, FR4).

    The goal holds it under the name `recipe` in its configuration (`OptimizeGoalConfig`), and
    `optimizeRecipes` reads it. The fields, their defaults and their descriptions are those of
    `InitialDesignRecipeConfig`, which every goal shares.
    """
