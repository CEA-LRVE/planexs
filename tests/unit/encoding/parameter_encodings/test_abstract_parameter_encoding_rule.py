"""Unit tests for the contract of the `parameter_encoding` kind (roadmap task P10-01,
specification 5.5, 6), with fake rules built through the registry.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from parameter_encoding_fakes import (
    ANGLE,
    CONSTANT,
    AngleConfig,
    AngleRule,
    buildRule,
    defineAngleRule,
    defineConstantRule,
)
from torch import Tensor

from planexs import Real
from planexs.core.KindTable import KindTable
from planexs.domain.parameters.ParameterValueError import ParameterValueError
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.parameter_encodings.AbstractParameterEncodingRule import (
    AbstractParameterEncodingRule,
)

DOUBLE = torch.float64

#: The legal values of the fake angle with its default of 8 steps.
ANGLES = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]

#: What a concrete rule has to provide: the layout and the rules of roadmap task P10-01.
ABSTRACT_MEMBERS = {
    "n_columns",
    "is_discrete_ordinal",
    "encodeValue",
    "neutralValue",
    "snap",
    "readValue",
    "sample",
    "roundingNeighbors",
}


@pytest.fixture
def angle(isolatedParameterEncodingKind: KindTable) -> AbstractParameterEncodingRule[Any]:
    defineAngleRule()
    return buildRule({"type": ANGLE})


def cubePoints(n: int = 200) -> Tensor:
    """Seeded points of the unit square, legal encodings or not."""
    return torch.rand(n, 2, generator=torch.Generator().manual_seed(0), dtype=torch.float64)


class TestTheContract:
    def test_the_abstract_members_are_the_rules_of_the_card(self) -> None:
        assert AbstractParameterEncodingRule.__abstractmethods__ == ABSTRACT_MEMBERS

    @pytest.mark.parametrize("missing", sorted(ABSTRACT_MEMBERS))
    def test_a_rule_that_lacks_one_member_cannot_be_made(self, missing: str) -> None:
        members = {
            name: AngleRule.__dict__[name] for name in ABSTRACT_MEMBERS if name != missing
        }
        incomplete = type("Incomplete", (AbstractParameterEncodingRule,), members)

        with pytest.raises(TypeError, match=missing):
            incomplete(None, None, EncoderConfig(), torch.float64)

    def test_the_rule_keeps_what_it_was_made_from(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        defineAngleRule()
        options = EncoderConfig(grid_tolerance=0.25)

        rule = buildRule({"type": ANGLE, "n_steps": 4}, options, torch.float32)

        assert rule.config.model_dump() == {"type": ANGLE, "n_steps": 4}
        assert rule.parameter.name == "angle"
        assert rule.options is options
        assert rule.dtype is torch.float32
        assert rule.encodeValue(90.0).dtype == torch.float32


class TestTheLayoutAndTheValues:
    def test_the_layout(self, angle: AbstractParameterEncodingRule[Any]) -> None:
        assert angle.n_columns == 2
        assert angle.is_discrete_ordinal is True

    @pytest.mark.parametrize("value", ANGLES)
    def test_encoding_then_decoding_returns_the_value(
        self, angle: AbstractParameterEncodingRule[Any], value: float
    ) -> None:
        encoded = angle.encodeValue(value)

        assert encoded.shape == (angle.n_columns,)
        assert bool(((encoded >= 0.0) & (encoded <= 1.0)).all())
        assert angle.decode(encoded) == value

    def test_a_value_that_cannot_be_encoded_is_refused(
        self, angle: AbstractParameterEncodingRule[Any]
    ) -> None:
        with pytest.raises(ParameterValueError, match=r"10\.0"):
            angle.encodeValue(10.0)

    def test_any_point_of_the_cube_decodes_to_a_legal_value(
        self, angle: AbstractParameterEncodingRule[Any]
    ) -> None:
        assert {angle.decode(point) for point in cubePoints()} == set(ANGLES)

    def test_snapping_takes_a_batch_is_idempotent_and_changes_no_input(
        self, angle: AbstractParameterEncodingRule[Any]
    ) -> None:
        points = cubePoints(12).reshape(3, 4, 2)
        given = points.clone()

        snapped = angle.snap(points)

        assert snapped.shape == points.shape
        assert torch.equal(points, given)
        torch.testing.assert_close(angle.snap(snapped), snapped)

    def test_decode_reads_the_snapped_point_and_not_the_relaxed_one(self) -> None:
        read: list[Tensor] = []

        class Recording(AngleRule):
            def readValue(self, x: Tensor) -> float:
                read.append(x)
                return 0.0

        rule = Recording(AngleConfig(), Real("angle", 0.0, 360.0), EncoderConfig(), DOUBLE)
        relaxed = torch.tensor([0.9, 0.8], dtype=DOUBLE)

        rule.decode(relaxed)

        torch.testing.assert_close(read[0], rule.snap(relaxed))
        assert not torch.allclose(read[0], relaxed)


class TestNeutralSamplingAndNeighbors:
    def test_the_neutral_value_is_in_the_cube_and_can_be_decoded(
        self, angle: AbstractParameterEncodingRule[Any]
    ) -> None:
        neutral = angle.neutralValue()

        assert torch.equal(neutral, torch.tensor([0.5, 0.5], dtype=torch.float64))
        assert angle.decode(neutral) in ANGLES

    def test_one_latent_coordinate_gives_points_that_cover_every_value(
        self, angle: AbstractParameterEncodingRule[Any]
    ) -> None:
        latent = (torch.arange(32, dtype=torch.float64) + 0.5) / 32

        points = angle.sample(latent)

        assert points.shape == (32, 2)
        assert bool(((points >= 0.0) & (points <= 1.0)).all())
        assert {angle.decode(point) for point in points} == set(ANGLES)

    def test_a_relaxed_point_has_the_values_below_and_above_as_neighbors(
        self, angle: AbstractParameterEncodingRule[Any]
    ) -> None:
        between = angle.sample(torch.tensor([60.0 / 360.0], dtype=torch.float64))[0]

        neighbors = angle.roundingNeighbors(between)

        assert neighbors.shape == (2, 2)
        assert [angle.decode(point) for point in neighbors] == [45.0, 90.0]
        torch.testing.assert_close(angle.snap(neighbors), neighbors)

    def test_a_point_on_a_level_has_one_neighbor(
        self, angle: AbstractParameterEncodingRule[Any]
    ) -> None:
        neighbors = angle.roundingNeighbors(angle.encodeValue(90.0))

        assert neighbors.shape == (1, 2)
        assert angle.decode(neighbors[0]) == 90.0


class TestARuleWithNoColumn:
    def test_it_gives_empty_tensors_and_decodes_its_value(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        defineConstantRule()
        rule = buildRule({"type": CONSTANT})

        assert rule.n_columns == 0
        assert rule.encodeValue("only").shape == (0,)
        assert rule.sample(torch.zeros(3, dtype=torch.float64)).shape == (3, 0)
        assert rule.decode(torch.empty(0, dtype=torch.float64)) == "only"
