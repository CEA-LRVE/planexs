"""The registry of the `acquisition_optimizer` kind: the searches that maximize an
acquisition.
"""

from __future__ import annotations

# Imported for its effect, which is to register `acquisition:differentiable`, the tag that an
# optimizer that follows gradients needs from the acquisition (see `_CAPABILITY_TAGS` below).
# An optimizer declares it, and the registry checks the tags of an entry when the entry is
# registered, so it must exist whenever the `acquisition_optimizer` kind does, whichever module
# of this layer a plugin imports first.
from planexs.acquisition import acquisitionRegistry  # noqa: F401
from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.defineKind import defineKind
from planexs.core.kindRegistry import kindRegistry
from planexs.core.Registry import Registry

#: The name of the kind. Like a registered name, it is a permanent identifier that other
#: packages write into their own code and error messages (a plugin registers optimizers in it),
#: so it is a constant and not a setting.
_KIND = "acquisition_optimizer"

#: The capability tags that the optimizers layer introduces, with the one line that documents
#: each (specification 5.12). They are the features of a problem that an optimizer has to be
#: able to handle: the problem needs the tag when it has the feature (the mapping from the
#: facts of a problem to the tags is the work of the policies layer, roadmap task P6-05), and
#: an optimizer declares it as `supports` when it works with the feature. Each description
#: says what the search space has, because that is what the compatibility check prints next
#: to a need that nobody meets. A plugin may register more of its own.
#:
#: `acquisition:differentiable`, which an optimizer that follows gradients needs, is not
#: registered here: the acquisition layer introduces it, and `optimizerRegistry` imports that
#: layer's registry for the effect, as the line above says.
_CAPABILITY_TAGS = {
    "space:categorical": "The search space has unordered choices.",
    "space:conditional": "The search space has conditional parameters.",
    "constraints:linear": "The search space has linear inequality constraints.",
    "constraints:equality": "The search space has equality constraints.",
    "constraints:nonlinear": "The search space has nonlinear constraints.",
}


def _defineOptimizerKind() -> None:
    """Defines the `acquisition_optimizer` kind and registers the capability tags that go
    with it.

    The tags are registered here, next to the kind, and not in a module of their own: this
    module is imported by `registerOptimizer`, which every optimizer (a plugin's too) imports
    before it declares a tag, so the tags always exist by then.
    """
    registry = defineKind(_KIND)
    for tag, description in _CAPABILITY_TAGS.items():
        registry.vocabulary.register(tag, description)


# Defined once, when this module is first imported (specification 5.12): the kind then shows
# up when the kind table is enumerated, which is how the registry contract test finds it.
_defineOptimizerKind()


def optimizerRegistry() -> Registry[ComponentEntry]:
    """The registry of the `acquisition_optimizer` kind in the process-wide kind table.

    It is looked up in the table at each call, through `kindRegistry`, and not held in a
    module constant: a test can then swap the table for one of its own.

    A registered name is a permanent identifier (specification 3.7). The entries are added by
    the tasks that write optimizers (`botorch_relaxed_v1`, `botorch_mixed_v1`,
    `random_candidates_v1`, roadmap Phase 5), and a plugin may add its own: adding an
    optimizer changes no core file (specification 5.8).

    Returns:
        The registry, whose entries describe the optimizers: the configuration schema of each,
        the builder that makes the `AbstractOptimizer` from a validated configuration, and the
        capability tags it needs and supports.

    Raises:
        RegistryError: if the process-wide table has no `acquisition_optimizer` kind, which
            only happens in a table that was swapped for one that does not define it.
    """
    return kindRegistry(_KIND)
