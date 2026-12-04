"""Counts the parameters of a problem that are searched."""

from __future__ import annotations

from planexs.domain.parameters.Choice import Choice
from planexs.domain.parameters.Range import Range
from planexs.domain.Problem import Problem


def searchedDimension(problem: Problem) -> int:
    """The number of parameters of a problem that a design spreads its points over.

    A recipe sizes its initial design from this number (`OptimizeRecipeConfig`). A parameter
    is searched if it is a range, or a choice with more than one value: those are the
    parameters that the encoder lays out as columns. A choice with one value is a constant
    (`Fixed`), and a `Derived` parameter is computed from the others, so neither adds a point
    to the design. A parameter that another switches on (a conditional one) is searched like
    any other. A parameter of a kind that the encoder does not know is not counted, because
    the encoder refuses it.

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
        if isinstance(parameter, Range)
        or (isinstance(parameter, Choice) and len(parameter.values) > 1)
    )
