"""Gathers the participants of the compatibility check of a policy."""

from __future__ import annotations

from typing import Any

from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.DeclaredParticipant import DeclaredParticipant
from planexs.core.KindTable import KindTable
from planexs.core.nestedComponents import nestedComponents
from planexs.core.Participant import Participant
from planexs.core.ResolvedComponent import ResolvedComponent
from planexs.domain.parameters.Choice import Choice
from planexs.domain.Problem import Problem
from planexs.domain.ProblemFacts import ProblemFacts
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.policies.needsOfFacts import needsOfFacts

#: How the problem is named in the messages of the check.
_PROBLEM_LABEL = "problem"

#: The kind of the policy itself, which is a component like the ones it holds.
_POLICY_KIND = "policy"

#: The kind whose component a study's analyses read the model of, and that can be replaced by
#: another for one run (`gatherParticipants`, `surrogate`).
_SURROGATE_KIND = "surrogate"


def gatherParticipants(
    problem: Problem,
    goal: AbstractGoal[Any],
    policy: ResolvedComponent[ComponentEntry],
    *,
    encoder: EncoderConfig | None = None,
    surrogate: ResolvedComponent[ComponentEntry] | None = None,
) -> list[Participant]:
    """Gathers everyone who takes part in the compatibility check of a study with this
    policy: the problem, the goal, the policy and the components it holds (specification
    5.12, FR25).

    The participants are, in this order:

    - the problem, which needs what `needsOfFacts` says of its facts and supports nothing;
    - the goal, which is a participant itself: it reports its own tags, narrowed to its
      configuration (an optimize goal with no outcome constraint needs none);
    - the policy, with the tags its registry entry declares for its type. For an opaque
      policy (random search, an adapter) they are what it can do, since it has no component
      to say it. The policy object is not built here, so a tag that it would narrow to its
      configuration is not seen: the declaration of the type is what counts;
    - every component nested in the policy configuration, at any depth, each with the tags of
      its registry entry (`nestedComponents`): the design, surrogate, acquisition and
      optimizer of a composed policy, and the kernel, likelihood and fitter of the surrogate.

    **A surrogate of another choice.** An analysis reads a model, and a study can fit one that
    is not its policy's: another kernel, an exact GP for a study driven by random search, a
    classifier of a binary outcome (`Study.surrogate`, `Study.analyze`). The model the analysis
    reads is then that surrogate, and the policy's own must not vouch for it: an analysis of a
    Gaussian posterior would pass the check on the strength of a policy's GP while it ran on a
    classifier. So, given `surrogate`, the policy's own surrogate and everything nested in it
    are left out, and the surrogate given and its nested components take their place, after the
    other components of the policy. The policy's design, acquisition and optimizer stay: they
    are what the problem's needs are met by.

    Nothing is validated here beyond what is needed to gather: the policy is already resolved
    (its components exist and their settings are valid), and that the goal fits the problem is
    a check of its own, made when the study is built (ADR-0013).

    Args:
        problem: What can be varied and what is measured.
        goal: What the study is for.
        policy: The policy as `resolveComponent` returned it, with its nested components
            resolved.
        encoder: The encoding configuration that the policy encodes the search space with. It
            decides whether a choice whose order is not declared is categorical, so the
            problem needs `space:categorical` or not (`ProblemFacts` says why). Left out, it
            is the one that the policy holds itself, in the `encoder` setting of its own
            configuration (a composed policy and random search have one), and the schema
            default of `EncoderConfig` for a policy that has none: the check then assumes what
            the policy will do, and a study, which does not import the encoding layer, needs
            nothing else. Given, it is used as it is.
        surrogate: A surrogate, resolved as `resolveComponent` returns it, that takes the place
            of the policy's own in the check. Left out, the policy's own stays.

    Returns:
        The participants, as a list in the order above.

    Raises:
        RegistryError: if a component of the policy or the surrogate names a kind that is not
            defined.
        ConfigError: if the policy names a component that is not registered, which can only
            happen if it was resolved against a registry other than the current one.
    """
    facts = problem.facts()
    layout = encoder if encoder is not None else _encoderOf(policy)
    needs = needsOfFacts(
        facts,
        undeclared_choices_are_categorical=_undeclaredAreCategorical(problem, facts, layout),
    )
    table = KindTable.default()
    participants: list[Participant] = [
        DeclaredParticipant(label=_PROBLEM_LABEL, needs=needs),
        goal,
        DeclaredParticipant.fromEntry(_POLICY_KIND, policy.entry),
    ]
    replaced = _replacedBy(policy, surrogate)
    for kind, config in nestedComponents(policy.config):
        if id(config) in replaced:
            continue
        entry = table.registry(kind).lookup(config.type)
        participants.append(DeclaredParticipant.fromEntry(kind, entry))
    if surrogate is not None:
        participants.append(DeclaredParticipant.fromEntry(_SURROGATE_KIND, surrogate.entry))
        for kind, config in nestedComponents(surrogate.config):
            entry = table.registry(kind).lookup(config.type)
            participants.append(DeclaredParticipant.fromEntry(kind, entry))
    return participants


def _replacedBy(
    policy: ResolvedComponent[ComponentEntry],
    surrogate: ResolvedComponent[ComponentEntry] | None,
) -> frozenset[int]:
    """The components of the policy that a surrogate of another choice takes the place of:
    its own surrogate, and every component nested in that.

    The components are told apart by identity, because `nestedComponents` yields the very
    objects that the policy's configuration holds, and two components of one kind can be equal.

    Args:
        policy: The policy as `resolveComponent` returned it.
        surrogate: The surrogate that replaces the policy's own, or `None`.

    Returns:
        The `id` of each configuration object to leave out. Empty when `surrogate` is `None`,
        and for a policy that holds no surrogate (random search).
    """
    if surrogate is None:
        return frozenset()
    replaced: set[int] = set()
    for kind, config in nestedComponents(policy.config):
        if kind == _SURROGATE_KIND:
            replaced.add(id(config))
            replaced.update(id(nested) for _, nested in nestedComponents(config))
    return frozenset(replaced)


def _encoderOf(policy: ResolvedComponent[ComponentEntry]) -> EncoderConfig:
    """The encoding configuration that a resolved policy holds itself.

    Args:
        policy: The policy as `resolveComponent` returned it.

    Returns:
        The `encoder` setting of its configuration when it has one that is an `EncoderConfig`,
        and else the schema default `EncoderConfig()`, which is what an encoder built with no
        setting uses.
    """
    held = getattr(policy.config, "encoder", None)
    return held if isinstance(held, EncoderConfig) else EncoderConfig()


def _undeclaredAreCategorical(
    problem: Problem, facts: ProblemFacts, encoder: EncoderConfig
) -> bool:
    """Whether the encoding configuration lays out a choice of undeclared order as categorical.

    The question is answered by the encoder itself, which holds the rule and applies it
    (`EncoderConfig.unset_choice_ordering`), so that what the check assumes is what the policy
    will do, and no second copy of the rule exists.

    Args:
        problem: The problem.
        facts: Its facts, which say whether there is such a choice at all.
        encoder: The encoding configuration.

    Returns:
        `False` without building an encoder when no searched choice leaves its order
        undeclared, and else whether one of them is encoded as categorical.
    """
    if not facts.has_choices_with_undeclared_order:
        return False
    undeclared = {
        parameter.name
        for parameter in problem.search_space.parameters
        if isinstance(parameter, Choice) and parameter.is_ordered is None
    }
    layout = SearchSpaceEncoder(problem.search_space, config=encoder)
    return any(
        encoding.kind == "categorical" and encoding.name in undeclared
        for encoding in layout.encodings
    )
