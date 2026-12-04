"""Chooses the recipe of a goal that a study uses when the caller gives no policy."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ConfigError import ConfigError
from planexs.domain.Problem import Problem
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.policies.ChosenRecipe import ChosenRecipe
from planexs.policies.resolvePolicy import resolvePolicy

#: How far a message indents what an earlier check said, under the recipe it was about.
_INDENT = "    "


def chooseRecipe(
    goal: AbstractGoal[Any], problem: Problem, *, encoder: EncoderConfig | None = None
) -> ChosenRecipe:
    """Picks the first recipe of a goal whose policy is compatible with a problem
    (specification 5.7, 5.9, FR4, FR25).

    The goal proposes its recipes in order of preference (`AbstractGoal.recipes`), and this
    resolves and checks each one in turn (`resolvePolicy`), taking the first that passes. A
    recipe that is incompatible is skipped, and is never changed to make it fit: the next
    recipe is the goal's own alternative, written to fit the cases the first does not. That
    the first is compatible is what makes it the choice, so a goal does not need a rule that
    says which recipe suits which problem: the capability tags that its components declare
    are that rule (an acquisition for one objective needs `objectives:single`, and the goal
    supports it or does not).

    The choice is made once, when the study is built. A study stores the policy it got and
    never goes back to the recipes, so a later change of a default or of a recipe does not
    change a study that exists.

    This does not validate the goal against the problem (`AbstractGoal.validateAgainst`): the
    study does that first, and a recipe for a goal that does not fit the problem would be
    meaningless.

    Args:
        goal: What the study is for. It proposes the recipes.
        problem: What can be varied and what is measured.
        encoder: The encoding configuration that the policy will encode the search space with.
            Left out, each recipe is checked with the one that it holds itself (see
            `resolvePolicy`).

    Returns:
        The position of the recipe that was chosen and its resolved policy.

    Raises:
        ConfigError: if the goal proposes no recipe, so that the study has no default policy
            to take, or if a recipe does not validate against its schema (a mistake in the
            goal, which is not an incompatibility and is never skipped).
        RegistryError: if a participant declares a capability tag that is malformed or not in
            the vocabulary.
        CompatibilityError: if no recipe is compatible. The message gives, for each recipe in
            order, the needs that were not met, who has them and which registered components
            would support them.
    """
    recipes = goal.recipes(problem)
    if not recipes:
        raise ConfigError(
            f"The {goal.label} proposes no recipe, so there is no default policy for it.",
            component=goal.label,
            suggestion="give the study a policy configuration, or use a goal that proposes "
            "recipes",
        )
    refusals: list[str] = []
    for position, recipe in enumerate(recipes):
        try:
            policy = resolvePolicy(recipe, problem=problem, goal=goal, encoder=encoder)
        except CompatibilityError as error:
            refusals.append(_refusal(position, recipe, error))
            continue
        return ChosenRecipe(position=position, policy=policy)
    count = len(recipes)
    tried = "the recipe" if count == 1 else f"each of the {count} recipes"
    raise CompatibilityError(
        f"No recipe of the {goal.label} is compatible with the problem: {tried} was tried, "
        "in order of preference, and none can work.\n" + "\n".join(refusals),
        component=goal.label,
        suggestion=(
            "give the study a policy whose components support the needs above, or change the "
            "problem or the goal so that they are no longer needed"
        ),
    )


def _refusal(position: int, recipe: Mapping[str, Any], error: CompatibilityError) -> str:
    """The lines that say why one recipe was not taken: which recipe it is, and what the check
    found, indented under it.

    Args:
        position: The position of the recipe, counted from 0.
        recipe: The recipe, as the goal gave it.
        error: What the compatibility check raised for it.

    Returns:
        The lines, joined by newlines, without a final newline.
    """
    heading = f"Recipe {position}, {_describe(recipe)}:"
    body = "\n".join(f"{_INDENT}{line}" for line in error.message.splitlines())
    return f"{heading}\n{body}"


def _describe(recipe: Mapping[str, Any]) -> str:
    """Names a recipe by the policy it configures and the components nested in it, so that two
    recipes of one policy that differ in one component are told apart.

    Args:
        recipe: The recipe, a mapping with a `type` and nested components that have a `type`.

    Returns:
        For example `composed_v1 with sobol_v1, single_task_gp_v1, qlog_nei_v1,
        botorch_mixed_v1`, or just the type if nothing is nested.
    """
    name = str(recipe.get("type"))
    nested = [
        str(value["type"])
        for value in recipe.values()
        if isinstance(value, Mapping) and "type" in value
    ]
    return f"{name} with {', '.join(nested)}" if nested else name
