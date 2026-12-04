"""Finds the components that a configuration holds, at any depth."""

from __future__ import annotations

import typing
from collections.abc import Iterator, Mapping
from typing import Any

from pydantic import BaseModel
from pydantic.fields import FieldInfo

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ComponentOf import ComponentOf


def nestedComponents(config: BaseModel) -> Iterator[tuple[str, ComponentConfig]]:
    """Yields every component nested in a configuration, with the kind it is a component of
    (specification 5.12).

    A component is nested where a field is marked with `ComponentOf` (a surrogate holds a
    kernel, a composed policy holds a design, a surrogate, an acquisition and an optimizer).
    The kind is the one the marker declares, so no registry is consulted and a component of a
    kind that is not defined yet is found like any other. A field holds one component, or a
    list, tuple, set or mapping of them, or none (`None`); every one is yielded. The
    components below a component are yielded too, to any depth, so the result lists every
    component that building the configuration will use.

    The order is the order of the declaration of the fields, a parent before its own children.
    It is deterministic, which is what a message that lists the components and a stored
    manifest of them need.

    `config` need not be a component itself: a study-level model that holds a policy, or a
    plain model inside a component, is walked in the same way, and a plain model held by a
    field is searched for components as well. A field that is not marked is not a component,
    even if it happens to hold a `ComponentConfig`.

    Args:
        config: A validated configuration: the schema of a component, or any model that holds
            components.

    Yields:
        The kind and the configuration of each nested component, as a pair. The configuration
        is the very object that the parent holds, which is not copied.
    """
    for name, field in type(config).model_fields.items():
        kind = _kindOf(field)
        for item in _items(getattr(config, name)):
            if kind is not None and isinstance(item, ComponentConfig):
                yield kind, item
                yield from nestedComponents(item)
            elif isinstance(item, BaseModel):
                yield from nestedComponents(item)


def _kindOf(field: FieldInfo) -> str | None:
    """The kind of component that a field holds, as its `ComponentOf` marker declares it.

    The marker sits in the metadata of the field when the whole field is one component, and
    inside the annotation when the component is an element (`list[Annotated[..., marker]]`) or
    one side of a union (`Annotated[..., marker] | None`).

    Args:
        field: A field of a configuration model.

    Returns:
        The kind, or `None` if the field is not marked.
    """
    for candidate in (*field.metadata, *_inside(field.annotation)):
        if isinstance(candidate, ComponentOf):
            return candidate.kind
    return None


def _inside(annotation: Any) -> Iterator[Any]:
    """Every argument of a type annotation, at any depth: the elements of a container, the
    sides of a union and the metadata of an `Annotated`.

    Args:
        annotation: A type annotation, or one of its arguments.

    Yields:
        Each argument, then the arguments of that argument.
    """
    for argument in typing.get_args(annotation):
        yield argument
        yield from _inside(argument)


def _items(value: Any) -> Iterator[Any]:
    """The values that a field holds, with the containers opened.

    Args:
        value: The value of a field.

    Yields:
        The value itself if it is not a container, and else each element of the list, tuple or
        set, or each value of the mapping, opened in turn.
    """
    if isinstance(value, Mapping):
        for element in value.values():
            yield from _items(element)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for element in value:
            yield from _items(element)
    else:
        yield value
