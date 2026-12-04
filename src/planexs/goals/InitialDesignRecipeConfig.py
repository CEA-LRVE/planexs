"""The numbers of the initial design that the recipes of every goal share."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class InitialDesignRecipeConfig(BaseModel):
    """The numbers that size the initial design of a recipe: the base of the recipe schema of
    each goal (specification 5.7, 5.9, FR4, FR20, FR21).

    A recipe is a complete configuration of the composed policy, and the components it names
    (a Sobol design, a surrogate, an acquisition, the mixed optimizer) are the recipe itself.
    What is a number in it is a policy value (specification 3.4), so it is not written in the
    code of the recipe: it is a field here, with a default and a description, and a caller who
    wants another changes it under `recipe` in the configuration of the goal (ADR-0013). Today
    the only number is the size of the initial design, which depends on the size of the
    problem, and every goal sizes it the same way, so the fields are declared once, here.

    Each goal holds a schema of its own that extends this one without changing it
    (`OptimizeRecipeConfig`, `LevelSetRecipeConfig`, `ExploreRecipeConfig`), so that a setting
    of one goal is not taken for the setting of another and each can gain a setting of its own.
    A schema holds the settings of one thing and is not a registered component: it has no
    `type` field and is in no registry, like `DuplicateRuleConfig`. It is frozen: a recipe that
    a study has been built from does not change afterwards.

    Attributes:
        initial_points_per_dimension: How many points of the initial design each searched
            parameter adds.
        min_initial_points: The fewest points the initial design may have, whatever the
            dimension.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    initial_points_per_dimension: int = Field(
        default=2,
        ge=1,
        description=(
            "How many points of the initial design (the points drawn without a model, before "
            "the first surrogate is fitted) each searched parameter adds: a problem with d "
            "searched parameters gets this many times d points, or 'min_initial_points' if "
            "that is more. A searched parameter is a range, or a choice with more than one "
            "value; a fixed parameter and a derived one add nothing. It must be at least 1. "
            "The default is 2, which is what the default strategy of the 0.1.0 layer, Ax's, "
            "spent on its initial design: twice the number of parameters it tuned. More "
            "points make the first surrogate better and spend more of the budget before the "
            "model is used; fewer do the opposite. The size is not rounded to a power of two, "
            "which would keep a Sobol sequence perfectly balanced, so that the number of "
            "points that a study spends is the one this setting says."
        ),
    )
    min_initial_points: int = Field(
        default=5,
        ge=1,
        description=(
            "The fewest points the initial design may have, however few parameters there are: "
            "the size is 'initial_points_per_dimension' times the number of searched "
            "parameters, or this many if that is less. A model fitted to fewer points than "
            "this is rarely worth trusting, which is what matters for a problem with one or "
            "two parameters, where the product alone would give two or four points. It must "
            "be at least 1. The default is 5, the floor of the default strategy of the 0.1.0 "
            "layer, Ax's."
        ),
    )
