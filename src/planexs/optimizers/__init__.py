"""The `optimizers` layer: the searches that maximize an acquisition (specification 5.1, 5.8).

An acquisition is a score over candidate points, and an acquisition optimizer searches the
encoded space for the point or the batch of points that maximizes it under the constraints. It
handles the mixed space as its configuration says (relaxation of the grids and the ordered
choices followed by snapping, enumeration of the categorical assignments), it receives the
pending points so that the points of a batch complement each other, and it returns only
constraint-satisfying encoded points. Which search is used is a choice of configuration, so
this layer is organized around the `acquisition_optimizer` kind of components: the contract
that every optimizer honours (`AbstractOptimizer`), what it is given (`OptimizerContext`) and
the error for a context that does not fit or a result that breaks the contract
(`OptimizerError`), the check of a set of points that both rely on (`checkedPoints`), the
registry (`optimizerRegistry`) and the registration decorator (`registerOptimizer`). The
optimizers themselves come with the tasks of roadmap Phase 5: the engine's gradient-based
search on the relaxed encoding, `botorch_relaxed_v1` (`BotorchRelaxedOptimizer`), the same
search made for each assignment of the unordered choices, `botorch_mixed_v1`
(`BotorchMixedOptimizer`), which both build on `AbstractRelaxedOptimizer`, and the search that
follows no gradient and scores random feasible candidates, `random_candidates_v1`
(`RandomCandidatesOptimizer`), which works with an acquisition that is not differentiable. The
batch loop that the optimizers of both families share, making each chosen point pending for the
next, is `addPendingPoints`.

The rule of this layer: it may import `planexs.core`, `planexs.domain`, `planexs.encoding` and
`planexs.acquisition`, and no higher layer. Like `encoding`, it may import torch and BoTorch;
only `adapters` may import Ax.

Importing the package defines the `acquisition_optimizer` kind and registers the capability
tags of the layer (`space:categorical`, `space:conditional`, `constraints:linear`,
`constraints:equality`, `constraints:nonlinear`): that is what `optimizerRegistry` is imported
for below. `acquisition:differentiable`, which an optimizer that follows gradients needs, is
registered by the acquisition layer, whose registry `optimizerRegistry` imports for that
effect. A module that registers an optimizer must be imported here, one line per module, or
the optimizer is silently unregistered (specification 5.12, 10.6).
"""

from planexs.optimizers import (
    BotorchMixedOptimizer,
    BotorchRelaxedOptimizer,
    RandomCandidatesOptimizer,
    optimizerRegistry,
)

__all__ = [
    "BotorchMixedOptimizer",
    "BotorchRelaxedOptimizer",
    "RandomCandidatesOptimizer",
    "optimizerRegistry",
]
