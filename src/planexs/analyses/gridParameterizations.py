"""The parameterization of every point of a prediction grid."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence

from planexs.analyses.GridAxis import GridAxis
from planexs.core.ConfigError import ConfigError
from planexs.encoding.ParameterEncoding import LevelValue
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder


def gridParameterizations(
    encoder: SearchSpaceEncoder,
    axes: Sequence[GridAxis],
    held: Mapping[str, LevelValue],
    unset: frozenset[str],
    *,
    component: str,
) -> list[dict[str, LevelValue]]:
    """Builds the parameterization of every point of the grid, the last axis varying fastest.

    A point takes the value of each axis at its position and the held value of every other
    searched parameter. It is then passed through the encoder, encoded and decoded, which is
    how every point of the search space becomes a parameterization: a parameter that has a
    single value is added, a derived one is computed, and a conditional parameter that does not
    exist where the choice that switches it on takes another value is dropped. The result is
    what the problem accepts, as far as the parameters go: whether the constraints hold is for
    the caller to judge.

    A conditional parameter that has no value is the one thing the encoder cannot be left to
    handle: it writes the midpoint of the parameter in its place, a value that nobody chose
    and no configuration states. So the points that need such a parameter, where it exists,
    are refused.

    Args:
        encoder: The encoder of the surrogate.
        axes: The axes, in order. At least one.
        held: The value of every searched parameter that does not vary and has one.
        unset: The conditional parameters that have no value, which a point must not need.
        component: Who an error is about, for example `analysis 'prediction_grid_v1'`.

    Returns:
        One parameterization for each point, as many as the product of the sizes of the axes.

    Raises:
        ConfigError: if a point needs a conditional parameter that has no value. The message
            names the parameter and the point.
    """
    names = [axis.parameter for axis in axes]
    points: list[dict[str, LevelValue]] = []
    for combination in itertools.product(*(axis.values for axis in axes)):
        at = dict(zip(names, combination, strict=True))
        decoded = encoder.decode(encoder.encodeParameters({**held, **at}))
        needed = sorted(name for name in decoded if name in unset)
        if needed:
            raise ConfigError(
                f"The parameter {needed[0]!r} exists at the grid point {at!r}, but it has no "
                "value: it is not an axis, not in 'fixed' and has no default, and the "
                "encoder would put the midpoint of its range in its place, which nobody "
                "chose.",
                component=component,
                field_path="fixed",
                suggestion=f"give {needed[0]!r} a value in 'fixed' or a default, make it an "
                "axis, or leave out the values of the choice that switch it on",
            )
        points.append(decoded)
    return points
