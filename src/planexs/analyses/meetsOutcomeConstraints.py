"""Whether the values of a point meet the outcome constraints of a goal."""

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence

from planexs.goals.OutcomeConstraint import OutcomeConstraint

#: What each comparator of an outcome constraint says about a value and its bound.
_COMPARATORS = {"<=": operator.le, ">=": operator.ge}


def meetsOutcomeConstraints(
    constraints: Sequence[OutcomeConstraint], values: Mapping[str, float]
) -> bool:
    """Whether a point meets every outcome constraint (specification 5.7, FR15).

    The analyses that answer an optimize goal from values, the best point and the Pareto
    front, admit a point only if it passes this check, so that they all read a constraint the
    same way. Which values are judged, observed or predicted, is the caller's choice: the
    function only compares numbers.

    Args:
        constraints: The outcome constraints of the goal. With none, every point meets them.
        values: The value of each outcome at the point. It must hold every constrained
            outcome.

    Returns:
        `True` if every constraint holds (a bound itself is met: `<=` and `>=` are not
        strict), and also if there is no constraint.
    """
    return all(
        _COMPARATORS[constraint.comparator](values[constraint.outcome], constraint.bound)
        for constraint in constraints
    )
