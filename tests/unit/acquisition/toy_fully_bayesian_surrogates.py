"""A toy fully Bayesian surrogate for the tests of the active-learning acquisitions.

The surrogate is a real one over a real BoTorch model, a `SaasFullyBayesianSingleTaskGP`, so
that what an acquisition builds from it is a native function of the engine and its posterior is
a Gaussian mixture. It models one outcome, `y = sin(3 x)` of one real parameter `x` in
`[0, 1]`, at eight points that are known exactly, as the surrogate of `toy_surrogates` does.

The hyperparameters of a fully Bayesian model are samples of an MCMC run, and the run needs JAX
and NumPyro, which the project does not install: they are an optional extra of BoTorch and no
planexs surrogate is fully Bayesian yet. The tests are about what the acquisitions do with such
a model, and not about how its samples are drawn, so the toy model skips the run. Its
hyperparameter samples are fixed, spread draws from a seeded generator, and they are loaded
with the engine's own `load_mcmc_samples`, as a run would load them. Two things of the
constructor of the engine are stood in for, and only while the model is built: the check that
JAX is installed, and `PyroModel.set_inputs`, which prepares the inputs for the run and would
import JAX. Once the model holds its samples neither is called again (a test checks it), and
every acquisition of the engine reads it through the same code as for a model from a real run.
Kept in a module of its own, and not in `conftest.py`, so that the test files can import what
is not a fixture.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from unittest import mock

import torch
from botorch.models import fully_bayesian
from botorch.models.fully_bayesian import SaasFullyBayesianSingleTaskGP
from torch import Tensor
from toy_surrogates import OBJECTIVE

from planexs import Real, SearchSpace
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.encoding.torch_runtime import torchDtype
from planexs.surrogates.BuiltSurrogate import BuiltSurrogate
from planexs.surrogates.FitStatus import FitStatus
from planexs.surrogates.Surrogate import Surrogate

#: How many samples of the hyperparameters the toy model holds, which is the size of the
#: committee that the acquisitions measure the disagreement of.
N_HYPERPARAMETER_SAMPLES = 6

#: The places of the observed points of the toy model: eight, spread over the space.
OBSERVED_X = (0.05, 0.17, 0.29, 0.41, 0.53, 0.65, 0.77, 0.89)


def _setInputs(
    self: fully_bayesian.PyroModel,
    train_X: Tensor,
    train_Y: Tensor,
    train_Yvar: Tensor | None = None,
    task_feature: int | None = None,
    task_rank: int | None = None,
) -> None:
    """What `PyroModel.set_inputs` keeps of the data, without the import of JAX that it does
    to get ready for a run: the inputs, the observed values, and the number of dimensions."""
    self.train_X = train_X
    self.train_Y = train_Y
    self.train_Yvar = train_Yvar
    self.ard_num_dims = train_X.shape[-1]


@contextmanager
def withoutJax() -> Iterator[None]:
    """Lets a fully Bayesian model be built where JAX is not installed.

    The two things of the engine that need JAX and that a model with given samples never uses
    are replaced for the length of the block, and restored after it.
    """
    with (
        mock.patch.object(fully_bayesian, "_check_jax_available", lambda: None),
        mock.patch.object(fully_bayesian.PyroModel, "set_inputs", _setInputs),
    ):
        yield


def hyperparameterSamples(
    model: SaasFullyBayesianSingleTaskGP, n_samples: int, dtype: torch.dtype, seed: int = 0
) -> dict[str, Tensor]:
    """Fixed samples of the hyperparameters of a model, with the shapes that a run gives.

    The values are drawn from a seeded generator in a range that gives smooth, distinct
    Gaussian processes: the lengthscale, the outputscale and the noise are between 0.2 and
    0.7, so that the samples disagree with one another (the acquisitions measure that), and
    none of them is degenerate.

    Args:
        model: The model, which says what shapes the samples have.
        n_samples: How many samples.
        dtype: The precision of the samples.
        seed: The seed of the generator.

    Returns:
        The samples by name, as `load_mcmc_samples` takes them.
    """
    template = model.pyro_model.get_dummy_mcmc_samples(
        n_samples, dtype=dtype, device=torch.device("cpu")
    )
    generator = torch.Generator().manual_seed(seed)
    return {
        name: torch.rand(value.shape, generator=generator, dtype=dtype) * 0.5 + 0.2
        for name, value in template.items()
    }


def makeFullyBayesianModel(
    observed_x: Sequence[float] = OBSERVED_X, n_samples: int = N_HYPERPARAMETER_SAMPLES
) -> SaasFullyBayesianSingleTaskGP:
    """A fully Bayesian model of `y = sin(3 x)`, in evaluation mode.

    Args:
        observed_x: The places of the observed points, in `[0, 1]`.
        n_samples: How many samples of the hyperparameters the model holds.

    Returns:
        The model.
    """
    dtype = torchDtype(RuntimeConfig())
    train_x = torch.tensor(list(observed_x), dtype=dtype).unsqueeze(-1)
    train_y = torch.sin(3.0 * train_x)
    with withoutJax():
        model = SaasFullyBayesianSingleTaskGP(train_x, train_y)
        model.load_mcmc_samples(hyperparameterSamples(model, n_samples, dtype))
    model.eval()
    return model


def makeFullyBayesianSurrogate(
    observed_x: Sequence[float] = OBSERVED_X,
    n_samples: int = N_HYPERPARAMETER_SAMPLES,
) -> Surrogate:
    """A surrogate of the outcome `y = sin(3 x)` over a fully Bayesian model.

    Args:
        observed_x: The places of the observed points, in `[0, 1]`.
        n_samples: How many samples of the hyperparameters the model holds.

    Returns:
        The surrogate, whose native model is in evaluation mode. Its problem has the one
        outcome, so that an explore goal learns it by default.
    """
    runtime = RuntimeConfig()
    problem = Problem(
        search_space=SearchSpace([Real("x", 0.0, 1.0)]),
        outcomes=[Outcome(name=OBJECTIVE, type="continuous")],
    )
    model = makeFullyBayesianModel(observed_x, n_samples)
    return Surrogate(
        BuiltSurrogate(
            model=model, status=FitStatus(n_observations=len(observed_x), is_low_data=True)
        ),
        problem=problem,
        encoder=SearchSpaceEncoder(problem.search_space, runtime),
        runtime=runtime,
        outcome_names=(OBJECTIVE,),
    )
