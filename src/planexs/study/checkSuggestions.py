"""The check that the study makes of what a policy suggested, before it records anything."""

from __future__ import annotations

from typing import Any

from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.ParameterizationError import ParameterizationError
from planexs.domain.Problem import Problem
from planexs.policies.AbstractPolicy import AbstractPolicy
from planexs.policies.PolicyError import PolicyError
from planexs.policies.Suggestion import Suggestion


def checkSuggestions(
    policy: AbstractPolicy[Any],
    suggestions: object,
    *,
    n: int,
    problem: Problem,
    options: ParameterizationCheckConfig,
) -> list[Suggestion]:
    """Checks what a policy returned for an ask, as a whole, and returns it as a list.

    The contract of `AbstractPolicy.suggest` is exactly `n` suggestions, each a
    parameterization that is legal for the problem (specification 5.9, 6), and the study
    checks it so that no policy can leave the history in an illegal state (ADR-0013, decision
    2). Three things are checked, in this order, and the first fault stops the check:

    1. the result is a list or a tuple (a string is not one) with exactly `n` entries;
    2. every entry is a `Suggestion`;
    3. every parameterization is legal for the problem, with the tolerances of the study
       (`Problem.validateParameterization`: names, values, the parameters that must be present
       or absent, the constraints).

    The whole batch is checked before the caller records any of it, so a fault in the last
    suggestion leaves nothing of the first ones behind. Two suggestions that are equal are not
    a fault: whether a point may be suggested twice is the policy's rule (specification 5.4
    allows replicates), and the study has no opinion about it.

    Args:
        policy: The policy that answered, named in every error.
        suggestions: What its `suggest` returned. Anything is accepted, so that a policy that
            returns the wrong kind of thing is reported and not an `AttributeError` somewhere
            below.
        n: The number of suggestions that were asked for.
        problem: What the parameterizations are checked against.
        options: The tolerances of the check: the study's own `parameterization_check`.

    Returns:
        The suggestions as a new list, in the order the policy gave them.

    Raises:
        PolicyError: if the result is not a list or tuple of `n` suggestions, an entry is not a
            `Suggestion`, or a parameterization is not legal for the problem. The error names
            the policy and the entry at fault, and keeps the `ParameterizationError` that
            explains an illegal point as its cause.
    """
    label = policy.label
    if not isinstance(suggestions, list | tuple):
        raise PolicyError(
            f"The {label} returned {_describe(suggestions)} for an ask of {n}, but its "
            "`suggest` must return a list of `Suggestion` objects.",
            component=label,
            field_path="suggestions",
            suggestion="return `[Suggestion(parameters=...), ...]` from `suggest`",
        )
    if len(suggestions) != n:
        raise PolicyError(
            f"The {label} returned {len(suggestions)} suggestion(s) for an ask of {n}, but "
            "its `suggest` must return exactly as many as were asked for.",
            component=label,
            field_path="suggestions",
            suggestion=f"return exactly {n} `Suggestion` object(s) from `suggest`, or raise "
            "an error that says why it cannot",
        )
    # A new list, so that a policy that keeps its own list and changes it after returning it
    # cannot change what was checked.
    checked: list[Suggestion] = []
    for position, suggestion in enumerate(suggestions):
        path = f"suggestions[{position}]"
        if not isinstance(suggestion, Suggestion):
            raise PolicyError(
                f"The {label} returned {_describe(suggestion)} as suggestion {position} of "
                f"{n}, but each must be a `Suggestion`.",
                component=label,
                field_path=path,
                suggestion="build each one with `Suggestion(parameters=..., metadata=...)`",
            )
        try:
            problem.validateParameterization(suggestion.parameters, options)
        except ParameterizationError as error:
            raise PolicyError(
                f"The {label} suggested {dict(suggestion.parameters)!r} as suggestion "
                f"{position} of {n}, and the problem refuses it: {error.message}",
                component=label,
                field_path=path,
                suggestion="a policy must only suggest parameterizations that satisfy the "
                "problem (every parameter legal, every constraint holding); check the "
                "constraints and the tolerances the policy works with",
            ) from error
        checked.append(suggestion)
    return checked


def _describe(value: object) -> str:
    """Names what a policy returned in place of what it should have, for a message.

    Args:
        value: The offending value.

    Returns:
        Its type, as `a value of type 'dict'`.
    """
    return f"a value of type {type(value).__name__!r}"
