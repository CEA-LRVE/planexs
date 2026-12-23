"""The values that one axis of a prediction grid takes."""

from __future__ import annotations

import torch

from planexs.analyses.PredictionAxisConfig import PredictionAxisConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.parameters.Parameter import Parameter
from planexs.domain.SearchSpace import SearchSpace
from planexs.encoding.ParameterEncoding import LevelValue
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder


def gridAxisLevels(
    axis: PredictionAxisConfig,
    parameter: Parameter,
    encoder: SearchSpaceEncoder,
    runtime: RuntimeConfig,
    *,
    default_points: int,
    max_points: int,
    component: str,
    field_path: str,
) -> tuple[LevelValue, ...]:
    """The values of the parameter along an axis, in order, on natural values.

    The axis says how (`PredictionAxisConfig`): the values it gives are used as they are; a
    range with `n_points`, or with none of the two and `default_points`, is swept from its
    lower bound to its upper bound; a choice with no values takes all its levels.

    A range is swept in the unit interval of its encoding, so that the spacing follows the
    scale of the parameter (evenly spaced in the logarithm for a log-scaled range), and each
    point of the sweep is decoded by an encoder that holds this one parameter and nothing
    else. That is the encoder's own way of turning a point of its encoding into a value, so the
    values are rounded onto the grid of the range, kept inside its bounds and written as the
    right type (an `int` for an integer range) exactly as the points of any other study are,
    and no rule of the encoding is written again here. The encoder holds only the range, so
    the sweep does not depend on the other parameters: a parameter that exists only when a
    choice takes a given value is swept like any other. Values that rounding made equal are
    kept once.

    Args:
        axis: The axis.
        parameter: The parameter that the axis is over, from the search space.
        encoder: The encoder of the surrogate. It says how the parameter is encoded, and its
            settings are those of the encoder that sweeps the range.
        runtime: The runtime settings, which choose the precision of the sweep.
        default_points: How many values a range takes when the axis does not say.
        max_points: The most points the grid may hold. A range that alone is asked for more
            is refused before anything is computed.
        component: Who an error is about, for example `analysis 'prediction_grid_v1'`.
        field_path: The path of the axis in the configuration, for example `axes[0]`, which an
            error extends with the name of the field.

    Returns:
        The values, at least one, distinct.

    Raises:
        ConfigError: if the parameter is not searched (it has a single value, so it has nothing
            to vary), its encoding does not say which values it takes and the axis gives none,
            `n_points` is given for a choice, or a range is asked for more than `max_points`
            values.
    """
    encoding = encoder.getEncoding(axis.parameter)
    if encoding is None:
        raise ConfigError(
            f"The parameter {axis.parameter!r} is not searched: it has a single value, so "
            "there is nothing to vary along an axis over it.",
            component=component,
            field_path=f"{field_path}.parameter",
            suggestion="name a parameter that can take more than one value",
        )
    if axis.values is not None:
        return tuple(axis.values)
    if encoding.kind == "custom":
        raise ConfigError(
            f"The axis of {axis.parameter!r} gives no 'values', and the encoding rule of its "
            "parameter type does not say which values the parameter takes.",
            component=component,
            field_path=f"{field_path}.values",
            suggestion="give 'values' on the axis",
        )
    if encoding.kind != "range":
        if axis.n_points is not None:
            raise ConfigError(
                f"The axis of {axis.parameter!r} gives n_points={axis.n_points}, but the "
                "parameter is a choice: it has levels, not a domain to spread points over.",
                component=component,
                field_path=f"{field_path}.n_points",
                suggestion="leave n_points unset to take every level, or give 'values' to "
                "take some of them",
            )
        return tuple(encoding.levels)
    count = default_points if axis.n_points is None else axis.n_points
    if count > max_points:
        raise ConfigError(
            f"The axis of {axis.parameter!r} would hold {count} points, more than the "
            f"{max_points} that a grid may hold.",
            component=component,
            field_path=f"{field_path}.n_points"
            if axis.n_points is not None
            else "n_axis_points",
            suggestion="ask for fewer points, or raise max_points",
        )
    return _sweepRange(parameter, count, encoder, runtime)


def _sweepRange(
    parameter: Parameter, count: int, encoder: SearchSpaceEncoder, runtime: RuntimeConfig
) -> tuple[LevelValue, ...]:
    """Sweeps a range from its lower bound to its upper bound, in `count` steps of its
    encoding.

    Args:
        parameter: The range.
        count: How many points to spread over it.
        encoder: The encoder whose settings the sweep uses.
        runtime: The runtime settings.

    Returns:
        The values the encoder gives to the points of the sweep, with consecutive repeats
        dropped (the sweep never decreases, so these are all the repeats).
    """
    alone = SearchSpaceEncoder(SearchSpace([parameter]), runtime, encoder.config)
    sweep = torch.linspace(0.0, 1.0, count, dtype=alone.dtype)
    values: list[LevelValue] = []
    for unit in sweep:
        value = alone.decode(unit.reshape(1))[parameter.name]
        if not values or value != values[-1]:
            values.append(value)
    return tuple(values)
