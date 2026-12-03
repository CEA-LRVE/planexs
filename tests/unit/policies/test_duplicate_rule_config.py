"""Unit tests for `DuplicateRuleConfig` (roadmap task P6-02, specification 5.9, 5.4, 3.4)."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from planexs.domain.TrialState import TrialState
from planexs.policies.DuplicateRuleConfig import DuplicateRuleConfig

ALL = (TrialState.pending, TrialState.completed, TrialState.failed, TrialState.abandoned)


def stored(rule: DuplicateRuleConfig) -> dict[str, object]:
    """The JSON-compatible form of a rule, as a study stores it."""
    return rule.model_dump(mode="json")


class TestTheDefault:
    """By default a study never suggests the same experiment twice."""

    def test_every_state_is_avoided(self) -> None:
        assert DuplicateRuleConfig().avoid_states == ALL

    def test_the_default_is_the_four_states_of_the_lifecycle_and_nothing_else(self) -> None:
        assert set(DuplicateRuleConfig().avoid_states) == set(TrialState)

    def test_the_field_says_what_it_means_and_why_the_default(self) -> None:
        description = DuplicateRuleConfig.model_fields["avoid_states"].description
        assert description is not None
        assert "exactly" in description  # what a duplicate is
        assert "noisy" in description  # when to change the default
        assert len(description) > 200


class TestWhatCanBeAvoided:
    """Any subset of the states, from none to all."""

    @pytest.mark.parametrize(
        "states",
        [
            [],
            ["pending"],
            ["pending", "failed", "abandoned"],
            ["completed"],
            ["pending", "completed", "failed", "abandoned"],
        ],
    )
    def test_a_subset_is_kept(self, states: list[str]) -> None:
        rule = DuplicateRuleConfig(avoid_states=states)

        assert [state.value for state in rule.avoid_states] == states

    def test_an_empty_list_allows_every_duplicate(self) -> None:
        assert DuplicateRuleConfig(avoid_states=[]).avoid_states == ()

    def test_the_states_may_be_given_as_members_or_as_names(self) -> None:
        by_name = DuplicateRuleConfig(avoid_states=["pending", "failed"])
        by_member = DuplicateRuleConfig(avoid_states=[TrialState.pending, TrialState.failed])

        assert by_name == by_member

    def test_the_states_are_stored_in_the_order_of_the_lifecycle(self) -> None:
        rule = DuplicateRuleConfig(
            avoid_states=["abandoned", "pending", "failed", "completed"]
        )

        assert rule.avoid_states == ALL

    def test_two_lists_with_the_same_meaning_are_equal(self) -> None:
        a = DuplicateRuleConfig(avoid_states=["failed", "pending"])
        b = DuplicateRuleConfig(avoid_states=["pending", "failed"])

        assert a == b
        assert stored(a) == stored(b)


class TestWhatIsRefused:
    """A mistake is refused with the name of the field."""

    def test_a_state_listed_twice_is_refused_and_named(self) -> None:
        with pytest.raises(ValidationError) as caught:
            DuplicateRuleConfig(avoid_states=["pending", "failed", "pending"])

        text = str(caught.value)
        # Exactly this: only the state that is repeated is reported as repeated.
        assert "avoid_states lists 'pending' more than once" in text

    def test_every_repeated_state_is_named(self) -> None:
        with pytest.raises(ValidationError, match=r"'failed', 'pending'"):
            DuplicateRuleConfig(avoid_states=["pending", "failed", "failed", "pending"])

    @pytest.mark.parametrize("bad", ["lost", "PENDING", "", 3, None])
    def test_a_state_that_does_not_exist_is_refused(self, bad: object) -> None:
        with pytest.raises(ValidationError, match=r"avoid_states\.0"):
            DuplicateRuleConfig(avoid_states=[bad])

    def test_a_single_state_that_is_not_in_a_list_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="avoid_states"):
            DuplicateRuleConfig(avoid_states="pending")  # type: ignore[arg-type]

    def test_an_unknown_setting_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="surprise"):
            DuplicateRuleConfig(surprise=True)  # type: ignore[call-arg]


class TestTheStoredForm:
    """It is plain data: JSON in, JSON out, and the same meaning either way."""

    def test_it_is_written_as_a_list_of_names(self) -> None:
        assert stored(DuplicateRuleConfig()) == {
            "avoid_states": ["pending", "completed", "failed", "abandoned"],
            "max_redraws": 10,
        }

    def test_the_round_trip_through_json_is_exact(self) -> None:
        rule = DuplicateRuleConfig(avoid_states=["failed", "pending"])

        loaded = DuplicateRuleConfig.model_validate(json.loads(json.dumps(stored(rule))))

        assert loaded == rule

    def test_it_is_frozen(self) -> None:
        rule = DuplicateRuleConfig()

        with pytest.raises(ValidationError, match="frozen"):
            rule.avoid_states = ()  # type: ignore[misc]

    def test_it_is_not_a_component_and_has_no_type(self) -> None:
        # One rule with one meaning is not a seam (specification 3.10).
        assert "type" not in DuplicateRuleConfig.model_fields


class TestMaxRedraws:
    """How many times the policy draws again to replace a duplicate (roadmap task P6-03)."""

    def test_the_default_is_the_one_random_search_uses(self) -> None:
        from planexs.policies.RandomPolicyConfig import RandomPolicyConfig

        assert DuplicateRuleConfig().max_redraws == 10
        assert (
            DuplicateRuleConfig().max_redraws
            == RandomPolicyConfig.model_fields["max_redraws"].default
        )

    @pytest.mark.parametrize("value", [0, 1, 10, 500])
    def test_a_count_of_zero_or_more_is_kept(self, value: int) -> None:
        assert DuplicateRuleConfig(max_redraws=value).max_redraws == value

    @pytest.mark.parametrize("bad", [-1, 1.5, True, "3", None])
    def test_anything_else_is_refused_with_the_field(self, bad: object) -> None:
        with pytest.raises(ValidationError, match="max_redraws"):
            DuplicateRuleConfig(max_redraws=bad)  # type: ignore[arg-type]

    def test_the_field_says_what_it_counts_and_what_happens_when_it_runs_out(self) -> None:
        description = DuplicateRuleConfig.model_fields["max_redraws"].description

        assert description is not None
        assert "draws" in description
        assert "raises an error" in description
        assert "0 makes the first draw the only one" in description

    def test_it_round_trips_through_json_with_the_states(self) -> None:
        rule = DuplicateRuleConfig(avoid_states=["pending"], max_redraws=3)

        loaded = DuplicateRuleConfig.model_validate(json.loads(json.dumps(stored(rule))))

        assert loaded == rule
