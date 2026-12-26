"""Constraint encodings: what each constraint type is on the encoded columns (specification
5.5, 6).

The rules of one constraint type are an entry of the `constraint_encoding` kind of components
(specification 5.12), registered under the type's name: the contract that every rule honours
(`AbstractConstraintEncodingRule`), the registry (`constraintEncodingRegistry`) and the
registration decorator (`registerConstraintEncoding`).

The rules of the two built-in constraint types are registered: `linear`
(`LinearConstraintEncodingRule`, one coefficient row) and `nonlinear`
(`NonlinearConstraintEncodingRule`, a differentiable callable). A module that registers a
rule must be imported here, one line per module, or the rule is silently unregistered
(specification 5.12, 10.6). Importing the package defines the `constraint_encoding` kind.
"""

from planexs.encoding.constraint_encodings import (
    LinearConstraintEncodingRule,
    NonlinearConstraintEncodingRule,
    constraintEncodingRegistry,
)

__all__ = [
    "LinearConstraintEncodingRule",
    "NonlinearConstraintEncodingRule",
    "constraintEncodingRegistry",
]
