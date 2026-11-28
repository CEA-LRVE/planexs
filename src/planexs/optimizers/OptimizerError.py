"""Raised when the data given to an optimizer is malformed, or what it returns breaks the
contract.
"""

from __future__ import annotations

from planexs.core.PlanexsError import PlanexsError


class OptimizerError(PlanexsError):
    """The data of an optimizer context does not fit, or an optimizer returned points that
    the contract of the kind forbids.

    There are two ways to raise it, and both are about the data and not about the
    configuration of the optimizer. Building an `OptimizerContext` raises it for an
    acquisition that is not a native one, and for a set of pending points of the wrong shape
    or precision, with a value that is not finite or outside the unit cube of the encoding: it
    is raised when the context is built and not deep inside an engine call (specification
    3.6). `AbstractOptimizer.optimize` raises it when what `maximize` returned is not what
    every optimizer guarantees (a tensor of shape `(n, d)` in the precision of the encoder,
    finite, in the unit cube, satisfying the constraints): that is a defect of the optimizer,
    found at the boundary of the kind and not three layers up, where a point that breaks a
    constraint would be suggested to a user. The component hint says which context or which
    optimizer it is, the field hint names the field that is at fault, and the suggestion says
    how to fix it.
    """
