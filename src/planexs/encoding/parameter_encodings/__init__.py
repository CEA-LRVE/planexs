"""Parameter encodings: how each parameter type is laid out in the unit cube
(specification 5.5, 6).

The rules of one parameter type are an entry of the `parameter_encoding` kind of components
(specification 5.12), registered under the type's name: the contract that every rule honours
(`AbstractParameterEncodingRule`), the registry (`parameterEncodingRegistry`) and the
registration decorator (`registerParameterEncoding`).

The rules of the three built-in parameter types are registered: `range`
(`RangeEncodingRule`), `choice` (`ChoiceEncodingRule`) and `derived` (`DerivedEncodingRule`,
which has no column and computes the value). A module that registers a rule must be imported
here, one line per module, or the rule is silently unregistered (specification 5.12, 10.6).
Importing the package defines the `parameter_encoding` kind.
"""

from planexs.encoding.parameter_encodings import (
    ChoiceEncodingRule,
    DerivedEncodingRule,
    RangeEncodingRule,
    parameterEncodingRegistry,
)

__all__ = [
    "ChoiceEncodingRule",
    "DerivedEncodingRule",
    "RangeEncodingRule",
    "parameterEncodingRegistry",
]
