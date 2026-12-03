"""Unit tests for `levelSetLabel` (roadmap task P7-04, specification 5.10, FR20).

The rule: above when the whole band is above the level, below when the whole band is below
it, uncertain when the band holds it, with strict comparisons.
"""

from __future__ import annotations

import pytest

from planexs.analyses.levelSetLabel import levelSetLabel


class TestTheRule:
    @pytest.mark.parametrize(
        ("lower", "upper", "level", "label"),
        [
            (0.6, 0.9, 0.5, "above"),
            (0.1, 0.4, 0.5, "below"),
            (0.4, 0.6, 0.5, "uncertain"),
            (-0.3, 0.3, 0.0, "uncertain"),
            (-3.0, -1.0, -0.5, "below"),
            (1.0, 2.0, -0.5, "above"),
            (-3.0, -1.0, -2.0, "uncertain"),
        ],
    )
    def test_each_side_of_the_level(
        self, lower: float, upper: float, level: float, label: str
    ) -> None:
        assert levelSetLabel(lower, upper, level) == label


class TestStrictness:
    """A band that ends exactly at the level holds it: the model has not ruled it out."""

    def test_a_band_that_starts_at_the_level_is_uncertain(self) -> None:
        assert levelSetLabel(0.5, 0.9, 0.5) == "uncertain"

    def test_a_band_that_ends_at_the_level_is_uncertain(self) -> None:
        assert levelSetLabel(0.1, 0.5, 0.5) == "uncertain"

    def test_a_band_of_no_width_at_the_level_is_uncertain(self) -> None:
        assert levelSetLabel(0.5, 0.5, 0.5) == "uncertain"

    def test_a_band_of_no_width_off_the_level_is_decided(self) -> None:
        assert levelSetLabel(0.7, 0.7, 0.5) == "above"
        assert levelSetLabel(0.3, 0.3, 0.5) == "below"

    def test_the_smallest_step_past_the_level_decides(self) -> None:
        above = 0.5 + 1e-12
        assert levelSetLabel(above, above + 1.0, 0.5) == "above"
        assert levelSetLabel(0.0, 0.5 - 1e-12, 0.5) == "below"
