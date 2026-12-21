"""The native acquisition function of `lab_quantile_bound_v1`."""

from __future__ import annotations

from typing import Any

import torch
from botorch.acquisition.analytic import AnalyticAcquisitionFunction
from botorch.acquisition.objective import PosteriorTransform
from botorch.models.model import Model
from botorch.utils.transforms import t_batch_mode_transform
from torch import Tensor


class QuantileBoundFunction(AnalyticAcquisitionFunction):
    """The quantile of the posterior of a single objective: `mean + z * std`, one point at a
    time, with `z` the standard normal quantile of the level.

    It is a plain BoTorch acquisition function, so the optimizers of BoTorch accept it, and it
    is differentiable in the candidate.

    Args:
        model: The fitted model.
        z: The standard normal quantile of the level, a number of standard deviations.
        posterior_transform: Turns the posterior of the model into that of the objective.
    """

    def __init__(
        self, model: Model, z: float, posterior_transform: PosteriorTransform | None = None
    ) -> None:
        """Keeps the model and the multiple of the standard deviation."""
        super().__init__(model=model, posterior_transform=posterior_transform)
        self.register_buffer("z", torch.as_tensor(z, dtype=torch.double))

    @t_batch_mode_transform(expected_q=1)
    def forward(self, X: Tensor) -> Any:
        """Scores each candidate point.

        Args:
            X: Candidates of shape `batch x 1 x d`.

        Returns:
            The score of each candidate, shape `batch`.
        """
        mean, sigma = self._mean_and_sigma(X)  # batch x 1: the one output of the objective
        assert sigma is not None
        return (mean + self.z * sigma).squeeze(-1)
