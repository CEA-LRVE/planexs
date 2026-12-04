"""The recipe that a study uses: its position among the goal's recipes and its policy."""

from __future__ import annotations

from dataclasses import dataclass

from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.ResolvedComponent import ResolvedComponent


@dataclass(frozen=True)
class ChosenRecipe:
    """The first recipe of a goal that is compatible with a problem, resolved
    (specification 5.7, 5.9).

    Args:
        position: Where the recipe stands in what the goal proposes, counted from 0 in the
            order of preference. `0` is the goal's first choice, and a larger number says that
            the choices before it were incompatible with the problem and were skipped.
        policy: The policy the recipe configures, resolved and checked: the registry entry,
            whose builder makes the policy, and its validated configuration with every default
            and every nested component in full.

    Attributes:
        position: The position of the recipe among the goal's recipes.
        policy: The resolved policy.
    """

    position: int
    policy: ResolvedComponent[ComponentEntry]
