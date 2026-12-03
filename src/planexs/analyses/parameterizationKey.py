"""The key that tells two parameterizations apart: the same values give the same key."""

from __future__ import annotations

from collections.abc import Mapping

from planexs.encoding.ParameterEncoding import LevelValue


def parameterizationKey(
    parameters: Mapping[str, LevelValue],
) -> tuple[tuple[str, LevelValue], ...]:
    """The key of a parameterization, the same for equal mappings whatever their order.

    The analyses that group the trials by the point they evaluated, or that drop repeats from
    a sample of candidates, compare parameterizations by this key. Names are unique, so sorting
    the items never compares two values.

    Args:
        parameters: A parameterization: a mapping from parameter name to value.

    Returns:
        Its items, sorted by name. It is hashable, so it can be a set member or a dictionary
        key.
    """
    return tuple(sorted(parameters.items()))
