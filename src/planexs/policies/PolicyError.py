"""Raised when a policy returns what the contract of the `policy` kind forbids."""

from __future__ import annotations

from planexs.core.PlanexsError import PlanexsError


class PolicyError(PlanexsError):
    """A policy returned something that its contract forbids, so the study cannot record it.

    `AbstractPolicy.suggest` promises exactly as many suggestions as were asked for, each a
    `Suggestion` whose parameterization is legal for the problem (specification 5.9, 6). The
    study never takes that on trust: `Study.ask` checks the whole batch before it records a
    single pending trial, so that no policy can leave the history in an illegal state, and
    raises this error for what it finds: a result that is not a list of suggestions, a count
    that differs from the one that was asked for, a suggestion that is not a `Suggestion`, or a
    parameterization that the problem refuses.

    It is a defect of the policy, found at the boundary of the kind, and not a mistake of the
    caller: a caller who asked for a legal number of points has nothing to change, and the
    study is left exactly as it was. The component hint names the policy
    (`policy 'composed_v1'`), the field hint says which part of what it returned is at fault
    (`suggestions`, or `suggestions[2]` for the third one), and the suggestion says what to
    check.

    An error that the policy raises itself, because it cannot produce points (a design that
    leaves no feasible point, say), is not this error: it reaches the caller unchanged.
    """
