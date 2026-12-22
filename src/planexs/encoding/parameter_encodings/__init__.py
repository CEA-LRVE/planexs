"""Parameter encodings: how each parameter type is laid out in the unit cube
(specification 5.5, 6).

The rules of one parameter type are an entry of the `parameter_encoding` kind of components
(specification 5.12), registered under the type's name: the contract that every rule honours
(`AbstractParameterEncodingRule`), the registry (`parameterEncodingRegistry`) and the
registration decorator (`registerParameterEncoding`).

No rule is registered yet: `SearchSpaceEncoder` still encodes the built-in types itself, until
roadmap tasks P10-02 to P10-04 port them. A module that registers a rule must be imported
here, one line per module, or the rule is silently unregistered (specification 5.12, 10.6).
Importing the package defines the `parameter_encoding` kind.
"""

from planexs.encoding.parameter_encodings import parameterEncodingRegistry

__all__ = ["parameterEncodingRegistry"]
