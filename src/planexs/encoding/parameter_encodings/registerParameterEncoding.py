"""The registration decorator of the `parameter_encoding` kind."""

from __future__ import annotations

from collections.abc import Callable
from operator import attrgetter
from typing import Any, TypeVar

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.registerComponentClass import registerComponentClass
from planexs.encoding.parameter_encodings.AbstractParameterEncodingRule import (
    AbstractParameterEncodingRule,
)
from planexs.encoding.parameter_encodings.parameterEncodingRegistry import (
    parameterEncodingRegistry,
)

RuleT = TypeVar("RuleT", bound=AbstractParameterEncodingRule[Any])


def registerParameterEncoding(
    name: str,
    *,
    config: type[ComponentConfig],
    description: str,
    needs: frozenset[str] = frozenset(),
    supports: frozenset[str] = frozenset(),
) -> Callable[[type[RuleT]], type[RuleT]]:
    """Registers an `AbstractParameterEncodingRule` subclass as the encoding of a parameter
    type.

    Used as a class decorator, at import time (specification 5.12)::

        @registerParameterEncoding(
            "cyclic", config=CyclicEncodingConfig, description="An angle on a circle."
        )
        class CyclicEncodingRule(AbstractParameterEncodingRule[CyclicEncodingConfig]):
            ...

    The registry entry holds the name, the configuration schema, the one-line description, the
    capability tags and the builder, which is the `fromConfig` of the class. The class is
    returned unchanged. The module that holds the decorated class must be imported by the
    `__init__` of its package, or the rule is silently unregistered (specification 5.12,
    10.6).

    Args:
        name: The type name of the parameter that the rule encodes: lowercase snake_case with
            an optional `_vN` suffix. It is permanent (specification 3.7).
        config: The configuration schema of the rule, a `ComponentConfig` whose `type` field
            defaults to `name`.
        description: One line saying what the encoding is.
        needs: The capability tags that the rule needs some participant to support.
        supports: The capability tags that the rule supports.

    Returns:
        The decorator.

    Raises:
        RegistryError: when the decorator is applied, if the class is not an
            `AbstractParameterEncodingRule` subclass, the `type` field of the schema is not
            pinned to `name`, or the entry is refused by the registry (an invalid or already
            taken name, a tag that is not in the vocabulary). Nothing is registered then.
    """

    def decorate(cls: type[RuleT]) -> type[RuleT]:
        """Registers `cls` and returns it unchanged."""
        registerComponentClass(
            parameterEncodingRegistry(),
            cls,
            base=AbstractParameterEncodingRule,
            name=name,
            config=config,
            description=description,
            needs=needs,
            supports=supports,
            builder_of=attrgetter("fromConfig"),
        )
        return cls

    return decorate
