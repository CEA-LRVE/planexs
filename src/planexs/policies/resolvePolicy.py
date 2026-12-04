"""Resolves a policy for a problem and a goal and checks that it is compatible."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from planexs.core.checkCompatibility import checkCompatibility
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.resolveComponent import resolveComponent
from planexs.core.ResolvedComponent import ResolvedComponent
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.domain.Problem import Problem
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.policies.gatherParticipants import gatherParticipants
from planexs.policies.policyRegistry import policyRegistry


def resolvePolicy(
    policy: Mapping[str, Any] | ComponentConfig,
    *,
    problem: Problem,
    goal: AbstractGoal[Any],
    encoder: EncoderConfig | None = None,
) -> ResolvedComponent[ComponentEntry]:
    """Resolves a policy configuration and checks that it can work with a problem and a goal
    (specification 5.9, 5.12, FR25).

    This is the step of building a study that decides whether a policy is usable, so that a
    combination that cannot work fails there, with an error that says how to fix it, and
    never inside an engine call (specification 3.6). It does three things, in this order:

    1. resolves the configuration through the `policy` registry: the policy and every
       component nested in it are looked up by name and validated, every default is filled in,
       and a mistake is a `ConfigError` with the path of the field;
    2. gathers the participants of the check (`gatherParticipants`): the problem, the goal, the
       policy and its components;
    3. runs `checkCompatibility` on them, which reports every unmet need together, with who
       needs it and which registered components would support it.

    It never changes the policy, and never falls back to another one: the caller who wants the
    first compatible one of several (the recipes of a goal) calls this for each and moves on
    when it raises `CompatibilityError` (specification 5.9).

    Args:
        policy: The configuration of the policy: a mapping with a `type` that names a
            registered policy, as a recipe or a configuration file gives it, or a validated
            configuration object. It is not modified.
        problem: What can be varied and what is measured.
        goal: What the study is for.
        encoder: The encoding configuration that the policy encodes the search space with.
            Left out, it is the one that the policy holds itself (see `gatherParticipants`).

    Returns:
        The resolved policy description: the registry entry of the policy, whose builder makes
        the policy, and its validated configuration, which holds every default and every
        nested component in full. `toResolvedConfig(result.config)` is what a snapshot stores.

    Raises:
        ConfigError: if `policy` does not name a registered policy or does not validate
            against its schema, including in a nested component.
        RegistryError: if a participant declares a capability tag that is malformed or not in
            the vocabulary.
        CompatibilityError: if some need is not met by any participant. The message lists
            every unmet need.
    """
    data = toResolvedConfig(policy) if isinstance(policy, ComponentConfig) else policy
    resolved = resolveComponent(policyRegistry(), data)
    checkCompatibility(gatherParticipants(problem, goal, resolved, encoder=encoder))
    return resolved
