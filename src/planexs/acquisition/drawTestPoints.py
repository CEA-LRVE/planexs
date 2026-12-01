"""The points of the search space that an active-learning acquisition scores the model over."""

from __future__ import annotations

from torch import Tensor

from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.drawSeed import drawSeed


def drawTestPoints(context: AcquisitionBuildContext, n_points: int, like: Tensor) -> Tensor:
    """Draws `n_points` points of the search space, as a test set for an acquisition that
    measures what a candidate teaches the model about the whole space.

    The points are drawn from the encoder of the problem: a scrambled Sobol sequence rounded
    onto the values that the parameters can take, seeded from the generator of the context, so
    that they are space-filling and are the same for every candidate of one build. They cover
    the whole search space and not only the part that satisfies its constraints.

    Args:
        context: The build context. Drawing the seed advances its generator.
        n_points: How many points to draw, at least 1.
        like: A tensor whose precision and device the points take, such as the training inputs
            of the model.

    Returns:
        The points, shape `(n_points, d)`, in the unit cube of the encoding.
    """
    points = context.encoder.sampleEncoded(n_points, seed=drawSeed(context.generator))
    return points.to(device=like.device, dtype=like.dtype)
