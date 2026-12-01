"""A quasi-Monte Carlo sampler for an engine acquisition, seeded from a build's generator."""

from __future__ import annotations

import torch
from botorch.sampling.normal import SobolQMCNormalSampler

from planexs.acquisition.drawSeed import drawSeed


def seededSampler(generator: torch.Generator, n_samples: int) -> SobolQMCNormalSampler:
    """A scrambled Sobol sampler of normal samples, with a seed drawn from `generator`.

    The engine's Monte Carlo acquisitions build a sampler of their own when they are not given
    one, and that sampler takes its seed from torch's global random number generator, which
    breaks reproducibility (specification 3.7). A builder gives them this one.

    Args:
        generator: The generator of the build context. Drawing the seed advances it.
        n_samples: The number of samples of one draw.

    Returns:
        The sampler, whose samples are fixed by the seed.
    """
    return SobolQMCNormalSampler(torch.Size([n_samples]), seed=drawSeed(generator))
