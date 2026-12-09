"""The study: the object that a caller drives (specification 5.1, 5.2, 5.9; ADR-0009).

A study holds a problem, a goal, a policy and the history of the trials. Building it
(`Study`) validates the goal against the problem, picks the first compatible recipe of the
goal when the caller gives no policy (or checks the policy that was given), resolves the full
configuration of the policy and creates the policy. The study owns the history (`History`):
an append-only list of trials with ids from a counter and a version that changes at each change
of a trial's state. It also collects the opaque state that a component keeps, by component
path, for the snapshot, and gives it back (`exportComponentStates`, `importComponentStates`;
roadmap task P8-06). Roadmap Phase 6 adds the operations one task at a time: construction,
history, tell, fail, abandon and attach are here, and ask, seeds, surrogate access and
configuration round trips follow.

The rule of this layer: it may import `planexs.core`, `planexs.domain`, `planexs.goals`,
`planexs.policies`, `planexs.analyses`, `planexs.stopping`, `planexs.persistence` and
`planexs.config`, and no other layer (specification 5.1). It reaches the designs, surrogates,
acquisitions and optimizers only through the policy, whose package registers them.

This layer defines no kind of component, so there is nothing to register here.
"""

from planexs.study import History, Study, exportComponentStates, importComponentStates

__all__ = ["History", "Study", "exportComponentStates", "importComponentStates"]
