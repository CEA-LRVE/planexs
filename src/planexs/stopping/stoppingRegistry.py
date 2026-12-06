"""The registry of the `stopping` kind: what says that a study can stop."""

from __future__ import annotations

from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.defineKind import defineKind
from planexs.core.kindRegistry import kindRegistry
from planexs.core.Registry import Registry

#: The name of the kind. Like a registered name, it is a permanent identifier that other
#: packages write into their own code and error messages (a plugin registers criteria in it),
#: so it is a constant and not a setting.
_KIND = "stopping"


def _defineStoppingKind() -> None:
    """Defines the `stopping` kind.

    The kind introduces no capability tag of its own: what a criterion needs and supports is
    stated with the tags of the layers whose objects it uses (a criterion that reads a
    level-set estimate needs the tag of the goal that has one) and those are registered where
    they are defined.
    """
    defineKind(_KIND)


# Defined once, when this module is first imported (specification 5.12): the kind then shows
# up when the kind table is enumerated, which is how the registry contract test finds it.
_defineStoppingKind()


def stoppingRegistry() -> Registry[ComponentEntry]:
    """The registry of the `stopping` kind in the process-wide kind table.

    It is looked up in the table at each call, through `kindRegistry`, and not held in a
    module constant: a test can then swap the table for one of its own.

    A registered name is permanent (specification 3.7). The entries are added by the tasks
    that write criteria (a trial budget, no recent improvement, a resolved level set), and a
    plugin may add its own: a criterion of any origin is registered the same way
    (specification 5.10, FR28).

    Returns:
        The registry, whose entries describe the criterion types: the configuration schema of
        each, the builder that makes the `AbstractStoppingCriterion` from a validated
        configuration and what it is built for, and the capability tags the type needs and
        supports.

    Raises:
        RegistryError: if the process-wide table has no `stopping` kind, which only happens in
            a table that was swapped for one that does not define it.
    """
    return kindRegistry(_KIND)
