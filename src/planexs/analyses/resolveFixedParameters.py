"""The value at which each searched parameter that does not vary is held."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

from planexs.analyses.FixedParameter import FixedParameter
from planexs.core.ConfigError import ConfigError
from planexs.domain.parameters.Parameter import Parameter
from planexs.encoding.ParameterEncoding import LevelValue
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder


def resolveFixedParameters(
    parameters: Mapping[str, Parameter],
    encoder: SearchSpaceEncoder,
    axis_names: Sequence[str],
    configured: Mapping[str, LevelValue],
    *,
    component: str,
) -> tuple[dict[str, LevelValue], tuple[FixedParameter, ...], frozenset[str]]:
    """Decides the value at which every searched parameter that is not an axis is held.

    A parameter is held at the value the caller configured for it, or else at its own default
    (FR13). It is never given a value that nobody chose: the encoder would put the midpoint of
    the parameter in its place, which is a rule that no configuration states, so a parameter
    that has neither is an error that names it. The one exception is a conditional parameter,
    which exists only when a choice takes a given value: it has no value at the points of the
    grid where it does not exist, so it needs one only where it does. It is reported in the
    third result, and the points that need it are checked when they are built
    (`gridParameterizations`).

    A parameter that has a single value, or is computed, is not searched, has no encoding and
    is never held: its value follows from the problem.

    Args:
        parameters: The parameters of the search space, by name.
        encoder: The encoder of the surrogate, which says which parameters are searched.
        axis_names: The names of the parameters that vary, which are not held.
        configured: The values that the caller configured, by parameter name.
        component: Who an error is about, for example `analysis 'prediction_grid_v1'`.

    Returns:
        The values at which the parameters are held, the record of each (in the order of the
        search space, with where the value came from), and the names of the conditional
        parameters that have no value.

    Raises:
        ConfigError: if a configured name is not a searched parameter, or a searched parameter
            that is neither an axis nor conditional has no value, configured or default. The
            second error lists every such parameter.
    """
    searched = [encoding.name for encoding in encoder.encodings]
    for name in configured:
        if name not in searched:
            raise ConfigError(
                f"The parameter {name!r} is given a fixed value, but it is not a searched "
                f"parameter of the search space {searched!r}: it has a single value, is "
                "computed from others, or does not exist.",
                component=component,
                field_path=f"fixed.{name}",
                suggestion="give fixed values only to searched parameters, or remove the "
                "entry",
            )
    dependents = {
        name
        for parameter in parameters.values()
        for names in parameter.activations().values()
        for name in names
    }
    held: dict[str, LevelValue] = {}
    records: list[FixedParameter] = []
    unset: set[str] = set()
    missing: list[str] = []
    for name in searched:
        if name in axis_names:
            continue
        default = parameters[name].default
        value: LevelValue
        source: Literal["configured", "default"]
        if name in configured:
            value, source = configured[name], "configured"
        elif default is not None:
            value, source = default, "default"
        elif name in dependents:
            unset.add(name)
            continue
        else:
            missing.append(name)
            continue
        held[name] = value
        records.append(FixedParameter(parameter=name, value=value, source=source))
    if missing:
        raise ConfigError(
            f"The parameter(s) {missing!r} neither vary nor have a value: they are not an "
            "axis, not in 'fixed', and have no default, and the analysis does not choose a "
            "value for them.",
            component=component,
            field_path="fixed",
            suggestion="give each a value in 'fixed', give the parameter a default, or make "
            "it an axis",
        )
    return held, tuple(records), frozenset(unset)
