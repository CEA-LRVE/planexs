"""Unit tests for `drawTestPoints`, the test set of an active-learning acquisition (roadmap
task P5-10, specification 3.7, 5.8)."""

from __future__ import annotations

import pytest
import torch
from toy_surrogates import makeExploreContext, makeSurrogateOf

from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.drawSeed import drawSeed
from planexs.acquisition.drawTestPoints import drawTestPoints
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.encoding.torch_runtime import torchGenerator


def context(seed: int = 7) -> AcquisitionBuildContext:
    surrogate = makeSurrogateOf({"y": lambda x: torch.sin(3.0 * x)})
    return makeExploreContext(surrogate, seed=seed)


def like(dtype: torch.dtype = torch.double) -> torch.Tensor:
    return torch.zeros(3, 1, dtype=dtype)


class TestDrawTestPoints:
    def test_it_gives_the_number_of_points_asked_for_in_the_unit_cube(self) -> None:
        points = drawTestPoints(context(), 40, like())

        assert points.shape == (40, 1)
        assert float(points.min()) >= 0.0
        assert float(points.max()) <= 1.0

    def test_the_points_are_the_sobol_points_of_the_encoder_for_the_seed_of_the_generator(
        self,
    ) -> None:
        build = context(7)
        expected = build.encoder.sampleEncoded(
            16, seed=drawSeed(torchGenerator(7, RuntimeConfig()))
        )

        points = drawTestPoints(build, 16, like())

        assert torch.equal(points, expected)

    def test_the_points_cover_the_space(self) -> None:
        points = drawTestPoints(context(), 64, like())

        # A space-filling set has points in each fourth of the space.
        counts = torch.histc(points.squeeze(-1), bins=4, min=0.0, max=1.0)
        assert bool((counts > 0).all())

    def test_the_same_generator_state_gives_the_same_points(self) -> None:
        first = drawTestPoints(context(7), 16, like())
        second = drawTestPoints(context(7), 16, like())

        assert torch.equal(first, second)

    def test_another_generator_seed_gives_other_points(self) -> None:
        first = drawTestPoints(context(7), 16, like())
        second = drawTestPoints(context(8), 16, like())

        assert not torch.equal(first, second)

    def test_it_advances_the_generator_of_the_context(self) -> None:
        build = context(7)

        first = drawTestPoints(build, 16, like())
        second = drawTestPoints(build, 16, like())

        assert not torch.equal(first, second)

    def test_it_does_not_use_the_global_generator(self) -> None:
        state = torch.get_rng_state()

        drawTestPoints(context(), 16, like())

        assert torch.equal(state, torch.get_rng_state())

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_the_points_take_the_precision_of_the_tensor_they_are_like(
        self, dtype: torch.dtype
    ) -> None:
        points = drawTestPoints(context(), 8, like(dtype))

        assert points.dtype == dtype

    def test_the_points_take_the_device_of_the_tensor_they_are_like(self) -> None:
        points = drawTestPoints(context(), 8, like().to("meta"))

        assert points.device.type == "meta"
