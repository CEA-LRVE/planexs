"""The registry of the `parameter_encoding` kind: how each parameter type is encoded."""

from __future__ import annotations

from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.defineKind import defineKind
from planexs.core.kindRegistry import kindRegistry
from planexs.core.Registry import Registry

#: The name of the kind. Like a registered name, it is a permanent identifier that other
#: packages write into their own code and error messages (a plugin registers the encoding of
#: its parameter type in it), so it is a constant and not a setting.
_KIND = "parameter_encoding"

# Defined once, when this module is first imported (specification 5.12): the kind then shows
# up when the kind table is enumerated, which is how the registry contract test finds it.
defineKind(_KIND)


def parameterEncodingRegistry() -> Registry[ComponentEntry]:
    """The registry of the `parameter_encoding` kind in the process-wide kind table.

    It is looked up in the table at each call, through `kindRegistry`, and not held in a
    module constant: a test can then swap the table for one of its own.

    The name of an entry is the name of the parameter type it encodes, as registered in the
    `parameter` kind (specification 5.5).

    Returns:
        The registry, whose entries describe the encoding rules: the configuration schema of
        each and the builder that makes the `AbstractParameterEncodingRule` of one parameter.

    Raises:
        RegistryError: if the process-wide table has no `parameter_encoding` kind, which only
            happens in a table that was swapped for one that does not define it.
    """
    return kindRegistry(_KIND)
