"""The `botorch_relaxed_v1` optimizer: the engine's gradient-based search on the relaxed
encoding.
"""

from __future__ import annotations

from typing import Any

from botorch.optim.optimize import optimize_acqf
from torch import Tensor

from planexs.optimizers.AbstractRelaxedOptimizer import AbstractRelaxedOptimizer
from planexs.optimizers.BotorchRelaxedConfig import BotorchRelaxedConfig
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.registerOptimizer import registerOptimizer


@registerOptimizer(
    "botorch_relaxed_v1",
    config=BotorchRelaxedConfig,
    description=(
        "Maximizes the acquisition with the engine's gradient-based search on the relaxed "
        "encoding, then rounds, with feasible fallbacks; a batch is built one point at a "
        "time and needs an acquisition that accepts pending points."
    ),
    needs=frozenset({"acquisition:differentiable"}),
    supports=frozenset(
        {
            "constraints:linear",
            "constraints:equality",
            "constraints:nonlinear",
            "space:conditional",
        }
    ),
)
class BotorchRelaxedOptimizer(AbstractRelaxedOptimizer[BotorchRelaxedConfig]):
    """The engine's `optimize_acqf` on the relaxed encoding (specification 5.8).

    How the search is made, rounded, repaired and batched is described by
    `AbstractRelaxedOptimizer`, and the settings that it reads are those of
    `BotorchRelaxedConfig`. What is particular to this optimizer is what it does not do:
    unordered choices (`space:categorical`) are not supported. They are the columns of a
    one-hot block, which this search would relax and then round, and the enumeration of their
    assignments is what `botorch_mixed_v1` does. Conditional parameters are supported: they
    are optimized as if all were active, and the inactive ones are dropped when the point is
    decoded.
    """

    def _search(self, context: OptimizerContext, arguments: dict[str, Any]) -> Tensor:
        """Runs the engine's search for one point, with every column relaxed.

        Args:
            context: The acquisition, the encoder, the constraints and the generator.
            arguments: The keyword arguments of the engine's `optimize_acqf`.

        Returns:
            The best candidate of the restarts, of shape `(1, d)`.
        """
        candidate, _ = optimize_acqf(**arguments)
        return candidate
