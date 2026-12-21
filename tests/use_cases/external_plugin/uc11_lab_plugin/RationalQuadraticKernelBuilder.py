"""The `lab_rational_quadratic_v1` kernel, defined outside planexs."""

from __future__ import annotations

import math

from gpytorch.constraints import Interval
from gpytorch.kernels import RQKernel
from gpytorch.priors import LogNormalPrior

from planexs.surrogates.kernels.AbstractKernelBuilder import AbstractKernelBuilder
from planexs.surrogates.kernels.registerKernel import registerKernel
from uc11_lab_plugin.RationalQuadraticKernelConfig import RationalQuadraticKernelConfig

#: The bounds the fit keeps the scale-mixture parameter between. Below the lower one the kernel
#: is nearly a sum of arbitrarily short scales, above the upper one it is the squared
#: exponential kernel to within the precision of the fit, so neither end adds a model.
ALPHA_BOUNDS = (0.1, 100.0)


@registerKernel(
    "lab_rational_quadratic_v1",
    config=RationalQuadraticKernelConfig,
    description=(
        "A rational quadratic kernel on the encoded columns, with one lengthscale for each "
        "column or one shared."
    ),
)
class RationalQuadraticKernelBuilder(AbstractKernelBuilder[RationalQuadraticKernelConfig]):
    """A rational quadratic kernel: a mixture of squared exponential kernels of different
    lengthscales, which models a response that varies at more than one scale.

    It honours the contract of the kind: every call makes a new kernel, nothing is random, and
    the kernel has no batch shape and no output scale, like the kernels of planexs. Unlike
    `matern_v1` it is not left bare, because a fit of this kernel on a handful of points
    without a prior can run away (the scale-mixture parameter and the lengthscales both go to
    zero and the model predicts nonsense). It carries the prior that BoTorch gives its own
    default kernel, a lognormal on each lengthscale whose location grows with the number of
    columns (Hvarfner et al., 2024), and the scale-mixture parameter is kept between
    `ALPHA_BOUNDS`.
    """

    def makeKernel(self, n_columns: int) -> RQKernel:
        """Makes the kernel.

        Args:
            n_columns: The number of encoded columns, one or more.

        Returns:
            A new `RQKernel`, with `n_columns` lengthscales if `config.ard` and one otherwise,
            and its scale-mixture parameter starting at `config.alpha`.
        """
        kernel = RQKernel(
            ard_num_dims=n_columns if self.config.ard else None,
            lengthscale_prior=LogNormalPrior(
                loc=math.sqrt(2.0) + 0.5 * math.log(n_columns), scale=math.sqrt(3.0)
            ),
            alpha_constraint=Interval(*ALPHA_BOUNDS),
        )
        kernel.initialize(alpha=self.config.alpha)
        return kernel
