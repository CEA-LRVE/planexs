"""Unit tests for `seededSampler`, the sampler of an active-learning acquisition, seeded from
the generator of a build (roadmap task P5-10, specification 3.7, 5.8)."""

from __future__ import annotations

import torch
from botorch.sampling.normal import SobolQMCNormalSampler

from planexs.acquisition.drawSeed import drawSeed
from planexs.acquisition.seededSampler import seededSampler
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.encoding.torch_runtime import torchGenerator


def generator(seed: int = 7) -> torch.Generator:
    return torchGenerator(seed, RuntimeConfig())


def draw(sampler: SobolQMCNormalSampler, size: tuple[int, ...] = (3, 2)) -> torch.Tensor:
    """The samples of a standard normal over `size`, from a fresh sampler."""
    from botorch.posteriors.gpytorch import GPyTorchPosterior
    from gpytorch.distributions import MultivariateNormal

    posterior = GPyTorchPosterior(
        MultivariateNormal(
            torch.zeros(*size, dtype=torch.double), torch.eye(size[-1]).double()
        )
    )
    return sampler(posterior)


class TestSeededSampler:
    def test_it_is_a_sobol_sampler_of_the_number_of_samples_asked_for(self) -> None:
        sampler = seededSampler(generator(), 24)

        assert isinstance(sampler, SobolQMCNormalSampler)
        assert sampler.sample_shape == torch.Size([24])

    def test_its_seed_is_the_one_drawn_from_the_generator(self) -> None:
        sampler = seededSampler(generator(7), 8)

        assert sampler.seed == drawSeed(generator(7))

    def test_the_same_generator_state_gives_the_same_samples(self) -> None:
        first = draw(seededSampler(generator(7), 8))
        second = draw(seededSampler(generator(7), 8))

        assert torch.equal(first, second)

    def test_another_generator_seed_gives_other_samples(self) -> None:
        first = draw(seededSampler(generator(7), 8))
        second = draw(seededSampler(generator(8), 8))

        assert not torch.equal(first, second)

    def test_it_advances_the_generator(self) -> None:
        shared = generator(7)

        first = seededSampler(shared, 8)
        second = seededSampler(shared, 8)

        assert first.seed != second.seed

    def test_it_does_not_use_the_global_generator(self) -> None:
        state = torch.get_rng_state()

        seededSampler(generator(), 8)

        assert torch.equal(state, torch.get_rng_state())

    def test_the_samples_do_not_depend_on_the_global_generator(self) -> None:
        sampler = seededSampler(generator(7), 8)
        torch.manual_seed(1)
        first = draw(sampler)
        torch.manual_seed(2)
        second = draw(seededSampler(generator(7), 8))

        assert torch.equal(first, second)
