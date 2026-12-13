"""Checking that the outcomes an analysis reads exist (roadmap task P7-03, spec 5.7)."""

from __future__ import annotations

import pytest

from planexs.analyses.requireOutcomesCovered import requireOutcomesCovered
from planexs.core.ConfigError import ConfigError

COMPONENT = "analysis 'pareto_front_v1'"


class TestRequireOutcomesCovered:
    """What is missing is named, with what exists and who was asked."""

    def test_nothing_is_raised_when_every_outcome_exists(self) -> None:
        requireOutcomesCovered(
            ["a", "b"], ["b", "a", "c"], component=COMPONENT, covered_by="the problem"
        )

    def test_nothing_is_needed_of_an_empty_list(self) -> None:
        requireOutcomesCovered([], [], component=COMPONENT, covered_by="the problem")

    def test_the_missing_outcomes_are_named_in_the_order_asked(self) -> None:
        with pytest.raises(ConfigError, match=r"\['z', 'y'\]"):
            requireOutcomesCovered(
                ["a", "z", "y"], ["a"], component=COMPONENT, covered_by="the problem"
            )

    def test_the_message_lists_what_exists_and_what_it_comes_from(self) -> None:
        with pytest.raises(ConfigError) as caught:
            requireOutcomesCovered(
                ["z"], ["a", "b"], component=COMPONENT, covered_by="the surrogate"
            )
        message = str(caught.value)
        assert "'a', 'b'" in message
        assert "the surrogate" in message
        assert caught.value.field_path == "goal.outcomes"
        assert caught.value.component == COMPONENT

    def test_a_source_that_covers_nothing_says_none(self) -> None:
        with pytest.raises(ConfigError, match="It covers: none"):
            requireOutcomesCovered(["z"], [], component=COMPONENT, covered_by="the problem")
