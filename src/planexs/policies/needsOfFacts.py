"""The capability needs that a problem has, from what it contains."""

from __future__ import annotations

from typing import Any, cast

from planexs.domain.Outcome import Outcome
from planexs.domain.ProblemFacts import ProblemFacts
from planexs.encoding.constraint_encodings.AbstractConstraintEncodingRule import (
    AbstractConstraintEncodingRule,
)
from planexs.encoding.constraint_encodings.constraintEncodingRegistry import (
    constraintEncodingRegistry,
)

# The tags that the facts of a problem map to. They are names of the capability vocabulary,
# which the layers that define a kind register (the optimizers register `space:*` and
# `constraints:*`, the surrogates `outputs:*`), so they are written once here and checked
# against the vocabulary when the compatibility check runs.
_SEVERAL_OUTCOMES = "outputs:multi"
_CATEGORICAL = "space:categorical"
_CONDITIONAL = "space:conditional"
_EQUALITY = "constraints:equality"

#: The group of the tag that stands for a constraint type with no registered encoding:
#: `constraints:<type>`.
_CONSTRAINT_GROUP = "constraints"


def needsOfFacts(
    facts: ProblemFacts, *, undeclared_choices_are_categorical: bool
) -> frozenset[str]:
    """The capability tags that a problem needs some participant to support
    (specification 5.12, FR25).

    This is what the problem contributes to the compatibility check, as a function of its
    facts alone (the problem is a pure-data summary, `ProblemFacts`; the goal contributes its
    own tags, which it holds):

    - several outcomes need `outputs:multi`;
    - each kind of outcome that occurs needs the tag of that kind (`outcome_kind:binary`,
      `outcome_kind:continuous`), which the outcome kind declares, so that a kind a plugin
      registers needs its own tag with no change here;
    - categorical parameters need `space:categorical`;
    - conditional parameters need `space:conditional`;
    - each type of constraint that occurs needs the tags that its encoding declares
      (`AbstractConstraintEncodingRule.optimizer_needs`, in the `constraint_encoding` kind):
      `constraints:linear` for `linear`, `constraints:nonlinear` for `nonlinear`, and
      whatever the rule of a plugin's type says, so that a type encoded as linear rows is
      served by every optimizer that handles linear constraints. A type with no registered
      encoding needs the tag of its name, `constraints:<type>`, which only a participant that
      handles it on natural values can declare;
    - equality constraints need `constraints:equality`, on top of `constraints:linear`: an
      equality is a linear constraint, and the facts do not say whether the space also has an
      inequality, so the space is asked for the two. This can reject an optimizer that handles
      equalities but not inequalities, never accept one that cannot handle the space.

    The types of the parameters add nothing of their own: what a `choice` or a `derived`
    parameter needs follows from the facts above (a categorical or conditional parameter), and
    every type is laid out by the encoder alike.

    A choice whose `is_ordered` is not declared is categorical or not as the encoding
    configuration decides (`ProblemFacts` says why), which the facts cannot tell: the caller
    gives the answer for the configuration the study will encode with.

    Args:
        facts: The facts of the problem.
        undeclared_choices_are_categorical: Whether the encoding configuration encodes a
            searched choice with an undeclared order as categorical. It only counts if
            `facts.has_choices_with_undeclared_order` is `True`.

    Returns:
        The tags, as a frozen set. Each is in the vocabulary if the layer that registers it
        has been imported.

    Raises:
        ConfigError: if an outcome type of the facts is not a registered kind, which can only
            happen if the facts were made with a registry other than the current one.
    """
    needs: set[str] = set()
    if facts.n_outcomes > 1:
        needs.add(_SEVERAL_OUTCOMES)
    needs.update(_outcomeKindTag(name) for name in facts.outcome_types)
    if facts.has_categorical_parameters or (
        facts.has_choices_with_undeclared_order and undeclared_choices_are_categorical
    ):
        needs.add(_CATEGORICAL)
    if facts.has_conditional_parameters:
        needs.add(_CONDITIONAL)
    for name in facts.constraint_types:
        needs.update(_constraintTags(name))
    if facts.has_equality_constraints:
        needs.add(_EQUALITY)
    return frozenset(needs)


def _constraintTags(name: str) -> frozenset[str]:
    """The capability tags that a constraint type needs an optimizer to support.

    Args:
        name: The registered name of the type, a `constraint_types` entry of the facts.

    Returns:
        The `optimizer_needs` of the encoding rule registered under the name, or
        `constraints:<name>` if none is.
    """
    registry = constraintEncodingRegistry()
    if name not in registry:
        return frozenset({f"{_CONSTRAINT_GROUP}:{name}"})
    rule = cast(type[AbstractConstraintEncodingRule[Any]], registry.lookup(name).builder)
    return rule.optimizer_needs


def _outcomeKindTag(name: str) -> str:
    """The capability tag of a registered outcome kind.

    The tag belongs to the kind, which is built from the registry like everywhere else, so an
    outcome of that kind is made to ask for it.

    Args:
        name: The registered name of the kind, an `outcome_types` entry of the facts.

    Returns:
        The tag, `outcome_kind:<name>` for the built-in kinds.
    """
    return Outcome(name=name, type=name).kind().capability_tag
