"""Finds out which distribution provided a registered component."""

from __future__ import annotations

import functools
from importlib.metadata import packages_distributions

from planexs.core.ComponentEntry import ComponentEntry
from planexs.persistence.installedVersion import NOT_INSTALLED, installedVersion
from planexs.persistence.PluginOrigin import PluginOrigin

#: The import name of the package that this one is: a component whose code lives in it is a
#: component of planexs and has no plugin. Like a registered name, it is a permanent
#: identifier, so it is a constant and not a setting.
_PLANEXS_PACKAGE = "planexs"


def originOfComponent(entry: ComponentEntry) -> PluginOrigin | None:
    """Says where a registered component came from, as a manifest records it.

    The component is placed by the module of the code that builds it, which is the code that
    the component is, and not by the name it is registered under or the module that did the
    registering. A component whose code is in the `planexs` package is a component of planexs:
    the result is `None`. Any other is the component of a plugin, and the result says what can
    be found out about the distribution that provides the package it is in, from the metadata
    of the installed distributions: its name and its version.

    Both facts are `None` when they cannot be told, and the origin is then still a
    `PluginOrigin`, because the component is still not planexs's: a module that belongs to no
    installed distribution (a script, a notebook, a test), a package that two distributions
    provide (a namespace package: which one is not known) or an editable install whose
    metadata lists no package. Nothing is guessed: a wrong name in a message that tells a
    person what to install is worse than none. Nothing is imported either: the answer comes
    from metadata, and from the module name of the code, which is already loaded.

    Args:
        entry: The entry of a registry, as `Registry.lookup` returns it.

    Returns:
        `None` for a component of planexs, and else the `PluginOrigin` of the plugin.
    """
    package = _moduleOf(entry).partition(".")[0]
    if package == _PLANEXS_PACKAGE:
        return None
    distributions = sorted(set(packages_distributions().get(package, ())))
    if len(distributions) != 1:
        return PluginOrigin(distribution=None, version=None)
    (distribution,) = distributions
    version = installedVersion(distribution)
    return PluginOrigin(
        distribution=distribution, version=None if version == NOT_INSTALLED else version
    )


def _moduleOf(entry: ComponentEntry) -> str:
    """The module of the code that builds a component.

    The builder of a component is its class or the classmethod of its class (the class that a
    bound method belongs to is the one that was registered, even when the method is defined on
    a base class of planexs), a function, or one of those wrapped in a `functools.partial`. If
    the builder names no module, the module of the configuration schema stands in for it: a
    component has its own schema, whose `type` is pinned to its name.

    Args:
        entry: The registry entry.

    Returns:
        The dotted name of the module, or the empty text when there is none.
    """
    builder: object = entry.builder
    while isinstance(builder, functools.partial):
        builder = builder.func
    owner = getattr(builder, "__self__", None)
    candidates = (
        owner if isinstance(owner, type) else builder,
        entry.config_schema,
    )
    for candidate in candidates:
        module = getattr(candidate, "__module__", None)
        if isinstance(module, str) and module:
            return module
    return ""
