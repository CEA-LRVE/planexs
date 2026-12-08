"""Lists the registered components that a study uses, for the manifest of its snapshot."""

from __future__ import annotations

from collections.abc import Iterable

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.KindTable import KindTable
from planexs.core.nestedComponents import nestedComponents
from planexs.domain.constraints.constraintRegistry import constraintRegistry
from planexs.domain.outcome_kinds.outcomeKindRegistry import outcomeKindRegistry
from planexs.domain.parameters.parameterRegistry import parameterRegistry
from planexs.domain.Problem import Problem
from planexs.persistence.ManifestEntry import ManifestEntry
from planexs.persistence.originOfComponent import originOfComponent


def buildManifest(
    problem: Problem, components: Iterable[tuple[str, ComponentConfig]]
) -> tuple[ManifestEntry, ...]:
    """Builds the manifest of a study: one entry for each distinct component in use.

    The manifest holds each pair of kind and name once (specification 5.11, ADR-0014 decision
    5). A pair is in use if the problem has a parameter, a constraint or an outcome of that
    type, or if a configuration is, or holds at any depth, a component of that name: the goal,
    the policy with its design, surrogate and kernel, each analysis, each stopping rule. Each
    entry says which plugin provided the component, as `originOfComponent` finds out, so that
    a study loaded where the plugin is missing can name it.

    The manifest is for the error. Nothing is ever built from it: the configurations do that,
    and loading a document executes no code from it (specification 8).

    Args:
        problem: The problem of the study. Its parameter, constraint and outcome types are in
            use.
        components: The top-level components of the study that are not part of the problem,
            each as its kind and its validated configuration: `("goal", goalConfig)`,
            `("policy", policyConfig)`, one pair for each analysis and each stopping rule. The
            components nested inside each one are found from the configuration, with the kinds
            that its fields declare, and are not given here.

    Returns:
        The entries, sorted by kind and then by name, so that the same study always gives the
        same manifest.

    Raises:
        RegistryError: if a kind is not defined or a name is not registered in the current
            kind table. A study that is saved names only components that it was built from,
            so this is a bug in the caller and not a problem of the user's data.
    """
    facts = problem.facts()
    used: set[tuple[str, str]] = set()
    used.update((parameterRegistry().kind, name) for name in facts.parameter_types)
    used.update((constraintRegistry().kind, name) for name in facts.constraint_types)
    used.update((outcomeKindRegistry().kind, name) for name in facts.outcome_types)
    for kind, config in components:
        used.add((kind, config.type))
        used.update(
            (nestedKind, nested.type) for nestedKind, nested in nestedComponents(config)
        )

    table = KindTable.default()
    return tuple(
        ManifestEntry(
            kind=kind,
            name=name,
            plugin=originOfComponent(table.registry(kind).lookup(name)),
        )
        for kind, name in sorted(used)
    )
