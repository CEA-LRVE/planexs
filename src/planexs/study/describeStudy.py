"""Describes a study's resolved goal, policy and components as readable data."""

from __future__ import annotations

from typing import Any

from planexs.core.capabilityReport import capabilityReport
from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.KindTable import KindTable
from planexs.core.nestedComponents import nestedComponents
from planexs.core.ResolvedComponent import ResolvedComponent
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.domain.Problem import Problem
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.goalRegistry import goalRegistry
from planexs.policies.gatherParticipants import gatherParticipants


def describeStudy(
    problem: Problem,
    goal: AbstractGoal[Any],
    policy: ResolvedComponent[ComponentEntry],
    *,
    recipe_position: int | None,
) -> dict[str, Any]:
    """Says what a study is made of, from what it resolved when it was built (specification
    5.9, 5.12, FR26; ADR-0013, decision 4).

    The answer is plain JSON-compatible data, so it can be printed, written with `dumpConfig`
    (YAML reads well) or compared. It has four keys:

    - `goal`: the registered `type` and `description` of the goal, and its resolved `config`;
    - `policy`: the `type` and `description` of the policy; its `origin`, which is `"recipe"`
      when the first compatible recipe of the goal produced it and `"given"` when the caller
      gave it; `recipe_position`, the position of that recipe among the recipes of the goal,
      counted from 0 in the order of preference (so a number above 0 says that the recipes
      before it were incompatible and were skipped), or `None` for a given policy; and its
      resolved `config`, in which every default and every nested component is written out;
    - `components`: every component nested in the policy, at any depth, parent before child,
      each with its `kind`, `type`, `description` and the tags it `needs` and `supports`;
    - `capabilities`: the capability report of the participants of the compatibility check
      (`capabilityReport`): the problem, the goal, the policy and its components.

    Nothing is recomputed from the recipes of the goal: the recipe is known by the position
    that was recorded when the study was built, so a recipe that a later release reorders
    cannot change what an existing study says about itself. The report of capabilities is
    drawn from the same participants that the study's check used, so its `unmet` list is empty
    for a study that was built.

    Args:
        problem: What can be varied and what is measured.
        goal: What the study is for.
        policy: The resolved policy of the study: its registry entry and its validated
            configuration.
        recipe_position: The position of the recipe that produced the policy, or `None` when
            the caller gave it.

    Returns:
        A new dictionary, with the keys above in that order.

    Raises:
        RegistryError: if a component declares a capability tag that is malformed or not in
            the vocabulary (a defect of the component).
    """
    table = KindTable.default()
    return {
        "goal": {
            "type": goal.config.type,
            "description": goalRegistry().lookup(goal.config.type).description,
            "config": toResolvedConfig(goal.config),
        },
        "policy": {
            "type": policy.config.type,
            "description": policy.entry.description,
            "origin": "given" if recipe_position is None else "recipe",
            "recipe_position": recipe_position,
            "config": toResolvedConfig(policy.config),
        },
        "components": [
            {
                "kind": kind,
                "type": config.type,
                "description": entry.description,
                "needs": sorted(entry.needs),
                "supports": sorted(entry.supports),
            }
            for kind, config in nestedComponents(policy.config)
            for entry in (table.registry(kind).lookup(config.type),)
        ],
        "capabilities": capabilityReport(gatherParticipants(problem, goal, policy)),
    }
