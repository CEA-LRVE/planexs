"""The two independent samples that a Saltelli scheme starts from."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.quasirandom import SobolEngine

from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder


def saltelliMatrices(
    encoder: SearchSpaceEncoder, n_samples: int, seed: int
) -> tuple[Tensor, Tensor]:
    """Draws the matrices `A` and `B` of a Saltelli scheme over the search space
    (specification 5.10, FR6).

    One scrambled Sobol sequence of twice as many dimensions as there are searched parameters
    is drawn, and its first half of the dimensions makes `A` and its second half makes `B`
    (the construction of Saltelli's original scheme), so that each pair of rows is made of
    independent coordinates and each matrix is space-filling. Each coordinate is turned into
    the encoding of its parameter by the encoder's own sampler, so the distribution of a
    parameter is the one that the sampler draws from (uniform in the encoding: log-uniform for
    a log-scaled range, one level as likely as another for a choice) and each point is rounded
    onto valid values. One coordinate fills all the columns of a parameter, so a categorical
    parameter is a whole one-hot block and can be exchanged between the two matrices as one.

    Args:
        encoder: The encoder of the search space.
        n_samples: The number of rows of each matrix, `N`. A power of two keeps the Sobol
            points balanced.
        seed: The seed of the scrambling.

    Returns:
        `A` and `B`, each of shape `(n_samples, d)` with `d` the number of encoded columns. An
        encoder always has at least one searched parameter: it refuses to be built for a space
        with none.
    """
    dimension = len(encoder.encodings)
    engine = SobolEngine(  # type: ignore[no-untyped-call]
        dimension=2 * dimension, scramble=True, seed=seed
    )
    raw = engine.draw(n_samples, dtype=torch.float64)
    first = encoder.sampleEncoded(n_samples, draw=lambda n, dim: raw[:, :dim])
    second = encoder.sampleEncoded(n_samples, draw=lambda n, dim: raw[:, dim:])
    return first, second
