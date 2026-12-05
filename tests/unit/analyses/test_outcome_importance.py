"""Unit tests for `OutcomeImportance` (roadmap task P7-05, specification 5.10, FR6).

What is tested: that a record is frozen and holds read-only copies of its mappings, what it
refuses (mappings that do not name the same parameters, indices that are numbers for an outcome
with no variance or `None` for one with, non-finite numbers), that it compares and hashes by
its contents, and that it writes as plain JSON, `None` included, and reads back exactly.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from planexs.analyses.OutcomeImportance import OutcomeImportance


def record(**overrides: Any) -> OutcomeImportance:
    """A valid record for an outcome that varies, over two parameters."""
    fields: dict[str, Any] = {
        "outcome": "y",
        "variance": 4.0,
        "first_order": {"a": 0.25, "b": 0.5},
        "total_order": {"a": 0.5, "b": 0.5},
    }
    fields.update(overrides)
    return OutcomeImportance(**fields)


def flat(**overrides: Any) -> OutcomeImportance:
    """A valid record for an outcome with no variance: every index is `None`."""
    fields: dict[str, Any] = {
        "variance": 0.0,
        "first_order": {"a": None, "b": None},
        "total_order": {"a": None, "b": None},
    }
    fields.update(overrides)
    return record(**fields)


class TestFrozen:
    @pytest.mark.parametrize("field", ["outcome", "variance", "first_order", "total_order"])
    def test_no_field_can_be_assigned(self, field: str) -> None:
        with pytest.raises(ValidationError, match="frozen"):
            setattr(record(), field, getattr(record(), field))

    def test_the_mappings_are_read_only_copies(self) -> None:
        source = {"a": 0.25, "b": 0.5}
        held = record(first_order=source)

        source["a"] = 0.9

        assert held.first_order["a"] == 0.25
        with pytest.raises(TypeError):
            held.first_order["a"] = 0.1  # type: ignore[index]
        with pytest.raises(TypeError):
            held.total_order["a"] = 0.1  # type: ignore[index]

    def test_the_parameters_are_in_the_order_given(self) -> None:
        held = record(first_order={"z": 0.1, "a": 0.2}, total_order={"z": 0.3, "a": 0.4})

        assert held.parameters == ("z", "a")
        assert list(held.first_order) == ["z", "a"]


class TestWhatItRefuses:
    def test_mappings_that_name_other_parameters(self) -> None:
        with pytest.raises(ValidationError, match="same parameters in the same order"):
            record(total_order={"a": 0.5, "c": 0.5})

    def test_mappings_that_name_the_parameters_in_another_order(self) -> None:
        with pytest.raises(ValidationError, match="same parameters in the same order"):
            record(total_order={"b": 0.5, "a": 0.5})

    def test_no_parameter_at_all(self) -> None:
        with pytest.raises(ValidationError, match="at least one parameter"):
            record(first_order={}, total_order={})

    def test_a_none_index_for_an_outcome_that_varies(self) -> None:
        with pytest.raises(ValidationError, match=r"numbers if the outcome varies"):
            record(first_order={"a": None, "b": 0.5})

    def test_a_number_for_an_outcome_that_does_not_vary(self) -> None:
        with pytest.raises(ValidationError, match=r"None if it does not"):
            flat(total_order={"a": None, "b": 0.5})

    def test_some_indices_numbers_and_some_none(self) -> None:
        with pytest.raises(ValidationError):
            record(total_order={"a": 0.5, "b": None})

    def test_a_negative_variance(self) -> None:
        with pytest.raises(ValidationError) as caught:
            record(variance=-1.0)

        assert caught.value.errors()[0]["loc"] == ("variance",)

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_a_variance_or_an_index_that_is_not_finite(self, bad: float) -> None:
        with pytest.raises(ValidationError):
            record(variance=bad)
        with pytest.raises(ValidationError):
            record(first_order={"a": bad, "b": 0.5})

    def test_an_outcome_that_is_not_a_string(self) -> None:
        with pytest.raises(ValidationError):
            record(outcome=3)

    def test_an_extra_field(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            record(rank=1)

    def test_indices_outside_zero_and_one_are_kept_as_they_are(self) -> None:
        # Estimates are not clipped: sampling error can put one slightly outside.
        held = record(first_order={"a": -0.02, "b": 1.03}, total_order={"a": 0.1, "b": 1.1})

        assert held.first_order["a"] == -0.02 and held.total_order["b"] == 1.1


class TestNoVariance:
    def test_every_index_is_none_when_the_outcome_does_not_vary(self) -> None:
        held = flat()

        assert held.variance == 0.0
        assert set(held.first_order.values()) == set(held.total_order.values()) == {None}


class TestComparisonAndHash:
    def test_equal_records_are_equal_and_hash_alike(self) -> None:
        assert record() == record()
        assert hash(record()) == hash(record())

    def test_a_different_index_makes_a_different_record(self) -> None:
        other = record(first_order={"a": 0.26, "b": 0.5})

        assert other != record()
        assert hash(other) != hash(record())

    def test_a_different_outcome_makes_a_different_record(self) -> None:
        assert record(outcome="z") != record()

    def test_records_work_as_set_members(self) -> None:
        assert len({record(), record(), record(outcome="z")}) == 2

    def test_a_record_with_no_variance_hashes(self) -> None:
        assert hash(flat()) == hash(flat())


class TestJson:
    def test_it_dumps_as_plain_json_compatible_data(self) -> None:
        dumped = record().model_dump(mode="json")

        assert dumped == {
            "outcome": "y",
            "variance": 4.0,
            "first_order": {"a": 0.25, "b": 0.5},
            "total_order": {"a": 0.5, "b": 0.5},
        }
        assert type(dumped["first_order"]) is dict

    def test_none_is_written_as_null_and_read_back(self) -> None:
        dumped = flat().model_dump(mode="json")

        assert dumped["first_order"] == {"a": None, "b": None}
        assert OutcomeImportance.model_validate_json(json.dumps(dumped)) == flat()

    def test_it_survives_a_json_round_trip_exactly(self) -> None:
        original = record(
            first_order={"a": 0.1 + 0.2, "b": 1 / 3}, total_order={"a": 0.7, "b": 0.5}
        )

        restored = OutcomeImportance.model_validate_json(
            json.dumps(original.model_dump(mode="json"))
        )

        assert restored == original

    def test_the_order_of_the_parameters_survives_a_round_trip(self) -> None:
        original = record(first_order={"z": 0.1, "a": 0.2}, total_order={"z": 0.3, "a": 0.4})

        restored = OutcomeImportance.model_validate_json(original.model_dump_json())

        assert restored.parameters == ("z", "a")
