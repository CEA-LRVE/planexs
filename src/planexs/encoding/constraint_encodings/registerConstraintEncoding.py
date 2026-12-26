"""The registration decorator of the `constraint_encoding` kind."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.registerComponentClass import registerComponentClass
from planexs.core.RegistryError import RegistryError
from planexs.encoding.constraint_encodings.AbstractConstraintEncodingRule import (
    AbstractConstraintEncodingRule,
)
from planexs.encoding.constraint_encodings.constraintEncodingRegistry import (
    constraintEncodingRegistry,
)

RuleT = TypeVar("RuleT", bound=AbstractConstraintEncodingRule[Any])


def registerConstraintEncoding(
    name: str,
    *,
    config: type[ComponentConfig],
    description: str,
) -> Callable[[type[RuleT]], type[RuleT]]:
    """Registers an `AbstractConstraintEncodingRule` subclass as the encoding of a constraint
    type.

    Used as a class decorator, at import time (specification 5.12)::

        @registerConstraintEncoding(
            "ordering", config=OrderingEncodingConfig, description="One value below another."
        )
        class OrderingEncodingRule(AbstractConstraintEncodingRule[OrderingEncodingConfig]):
            optimizer_needs = frozenset({"constraints:linear"})
            ...

    The registry entry holds the name, the configuration schema, the one-line description and
    the builder, which is the class itself. The class is returned unchanged. The module that
    holds the decorated class must be imported by the `__init__` of its package, or the rule
    is silently unregistered (specification 5.12, 10.6).

    There is no `needs` argument: what a constraint needs from optimizers is the
    `optimizer_needs` of the class (see `AbstractConstraintEncodingRule`).

    Args:
        name: The type name of the constraint that the rule encodes: lowercase snake_case with
            an optional `_vN` suffix. It is permanent (specification 3.7).
        config: The configuration schema of the rule, a `ComponentConfig` whose `type` field
            defaults to `name`.
        description: One line saying what the encoding is.

    Returns:
        The decorator.

    Raises:
        RegistryError: when the decorator is applied, if the class is not an
            `AbstractConstraintEncodingRule` subclass, it does not declare `optimizer_needs`
            as a frozen set of tags, the `type` field of the schema is not pinned to `name`,
            or the entry is refused by the registry (an invalid or already taken name).
            Nothing is registered then.
    """

    def decorate(cls: type[RuleT]) -> type[RuleT]:
        """Registers `cls` and returns it unchanged."""
        registerComponentClass(
            constraintEncodingRegistry(),
            cls,
            base=AbstractConstraintEncodingRule,
            name=name,
            config=config,
            description=description,
            needs=frozenset(),
            supports=frozenset(),
            builder_of=_checkedRuleClass,
        )
        return cls

    return decorate


def _checkedRuleClass(cls: type[AbstractConstraintEncodingRule[Any]]) -> type:
    """The builder of a registered rule, after checking that the class declares its needs.

    Args:
        cls: A subclass of `AbstractConstraintEncodingRule`.

    Returns:
        The class itself.

    Raises:
        RegistryError: if `optimizer_needs` is missing, or is not a frozen set of strings.
    """
    needs = getattr(cls, "optimizer_needs", None)
    if not (isinstance(needs, frozenset) and all(isinstance(tag, str) for tag in needs)):
        raise RegistryError(
            f"The encoding rule {cls.__name__} does not say what its constraints need from "
            f"optimizers: optimizer_needs is {needs!r}.",
            component=f"constraint_encoding {cls.__name__!r}",
            field_path="optimizer_needs",
            suggestion=(
                "declare it on the class as a frozenset of capability tags, such as "
                "frozenset({'constraints:linear'}), or an empty one"
            ),
        )
    return cls
