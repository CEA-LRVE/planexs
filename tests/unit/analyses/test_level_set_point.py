"""Unit tests for `LevelSetPoint` (roadmap task P7-04, specification 5.10, FR20).

What is tested: that a point is frozen and holds a read-only copy of its parameterization, what
it refuses (a negative standard deviation, a band that does not hold its mean, non-finite
numbers, a label that is not one of the three), and that it compares, hashes and writes as JSON
by its contents.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from planexs.analyses.LevelSetPoint import LevelSetPoint


def point(**overrides: Any) -> LevelSetPoint:
    """A valid point: mean 0.5, std 0.1, a band of half-width 0.2, uncertain at level 0.5."""
    fields: dict[str, Any] = {
        "parameters": {"x": 0.5},
        "mean": 0.5,
        "std": 0.1,
        "lower": 0.3,
        "upper": 0.7,
        "label": "uncertain",
    }
    fields.update(overrides)
    return LevelSetPoint(**fields)


class TestFrozen:
    @pytest.mark.parametrize("field", ["mean", "std", "lower", "upper", "label", "parameters"])
    def test_no_field_can_be_assigned(self, field: str) -> None:
        with pytest.raises(ValidationError, match="frozen"):
            setattr(point(), field, point().__getattribute__(field))

    def test_the_parameterization_is_a_read_only_copy(self) -> None:
        source = {"x": 0.5}
        held = point(parameters=source)

        source["x"] = 0.9

        assert held.parameters["x"] == 0.5
        with pytest.raises(TypeError):
            held.parameters["x"] = 0.1  # type: ignore[index]

    def test_a_parameterization_keeps_the_type_of_each_value(self) -> None:
        held = point(parameters={"r": 1.0, "i": 1, "f": True, "c": "a"})

        assert [type(held.parameters[n]) for n in ("r", "i", "f", "c")] == [
            float,
            int,
            bool,
            str,
        ]


class TestWhatItRefuses:
    def test_a_negative_standard_deviation(self) -> None:
        with pytest.raises(ValidationError) as caught:
            point(std=-0.1)

        assert caught.value.errors()[0]["loc"] == ("std",)

    def test_a_lower_end_above_the_mean(self) -> None:
        with pytest.raises(ValidationError, match=r"lower <= mean <= upper"):
            point(lower=0.6)

    def test_an_upper_end_below_the_mean(self) -> None:
        with pytest.raises(ValidationError, match=r"lower <= mean <= upper"):
            point(upper=0.4)

    @pytest.mark.parametrize("field", ["mean", "std", "lower", "upper"])
    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_a_number_that_is_not_finite(self, field: str, bad: float) -> None:
        with pytest.raises(ValidationError):
            point(**{field: bad})

    def test_a_label_that_is_not_one_of_the_three(self) -> None:
        with pytest.raises(ValidationError):
            point(label="maybe")

    def test_an_extra_field(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            point(distance=0.0)

    def test_a_band_of_no_width_around_its_mean_is_allowed(self) -> None:
        held = point(std=0.0, lower=0.5, upper=0.5)

        assert held.lower == held.mean == held.upper


class TestComparisonAndHash:
    def test_equal_points_are_equal_and_hash_alike(self) -> None:
        assert point() == point()
        assert hash(point()) == hash(point())

    def test_a_different_parameterization_makes_a_different_point(self) -> None:
        assert point(parameters={"x": 0.6}) != point()
        assert hash(point(parameters={"x": 0.6})) != hash(point())

    def test_the_order_of_the_parameters_does_not_matter(self) -> None:
        first = point(parameters={"a": 1, "b": 2})
        second = point(parameters={"b": 2, "a": 1})

        assert first == second
        assert hash(first) == hash(second)

    def test_a_different_label_makes_a_different_point(self) -> None:
        other = point(lower=0.6, mean=0.8, upper=1.0, std=0.1, label="above")

        assert other != point()

    def test_points_work_as_set_members(self) -> None:
        assert len({point(), point(), point(parameters={"x": 0.1})}) == 2


class TestJson:
    def test_it_dumps_as_plain_json_compatible_data(self) -> None:
        dumped = point(parameters={"x": 0.5, "k": "a"}).model_dump(mode="json")

        assert dumped == {
            "parameters": {"x": 0.5, "k": "a"},
            "mean": 0.5,
            "std": 0.1,
            "lower": 0.3,
            "upper": 0.7,
            "label": "uncertain",
        }
        assert type(dumped["parameters"]) is dict

    def test_it_survives_a_json_round_trip_exactly(self) -> None:
        original = point(parameters={"x": 0.1 + 0.2, "i": 3, "f": False})

        restored = LevelSetPoint.model_validate_json(
            json.dumps(original.model_dump(mode="json"))
        )

        assert restored == original
