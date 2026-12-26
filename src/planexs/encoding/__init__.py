"""The `encoding` layer: how a search space is laid out as tensors in the unit cube
(specification 5.1, 5.5).

Surrogates, acquisitions, optimizers and designs all work on one encoding of the search
space, so they never need to know about log scales, integer grids or categorical values.
This layer owns that encoding: the search-space encoder and the layout it gives each
parameter (`SearchSpaceEncoder`, `ParameterEncoding`), the values that the encoder takes its
decisions with (`EncoderConfig`), the compiler that turns a validated constraint expression
into a tensor-evaluating function (`compileExpression`), the constraints of a search space
rewritten on the encoded columns (`EncodedConstraints`, `toBotorchNonlinearConstraints`),
the sampler of feasible encoded points (`sampleFeasibleEncoded`) with the values it decides
with (`FeasibleSamplingConfig`) and the type of the draw that supplies its raw points
(`UniformDraw`), and the helpers that turn the runtime settings and the study's seeds into
torch objects (`torch_runtime`). The subpackage `parameter_encodings` holds the
`parameter_encoding` kind of components, the encoding rules that each parameter type registers,
and the subpackage `constraint_encodings` the `constraint_encoding` kind, the encoding rules
that each constraint type registers.

The rule of this layer: it may import `planexs.core` and `planexs.domain`, and no higher
layer. Unlike those two, it may import torch and BoTorch; only `adapters` may import Ax.
"""

from planexs.encoding import constraint_encodings, parameter_encodings

__all__ = ["constraint_encodings", "parameter_encodings"]
