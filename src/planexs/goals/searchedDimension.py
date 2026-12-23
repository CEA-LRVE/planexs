"""Counts the parameters of a problem that are searched."""

from __future__ import annotations

from planexs.domain.parameters.Choice import Choice
from planexs.domain.Problem import Problem


def searchedDimension(problem: Problem) -> int:
    """The number of parameters of a problem that a design spreads its points over.

    A recipe sizes its initial design from this number (`OptimizeRecipeConfig`). A parameter
    is searched unless it is computed from the others (`Derived`) or is a choice with one
    value, a constant (`Fixed`): those are the parameters that the encoder lays out as
    columns, and neither of the two adds a point to the design. A parameter that another
    switches on (a conditional one) is searched like any other, and so is a parameter of a
    type that a plugin registered.

    The rule is the encoder's. The `goals` layer may not import the encoder, so the rule is
    written again here, and a test compares the two over the kinds of parameter.

    Args:
        problem: The problem.

    Returns:
        The count, which is zero if every parameter is a constant or computed.
    """
    return sum(
        1
        for parameter in problem.search_space.parameters
        if not parameter.is_computed
        and not (isinstance(parameter, Choice) and len(parameter.values) <= 1)
    )
