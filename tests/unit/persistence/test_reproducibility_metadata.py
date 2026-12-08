"""Unit tests for `ReproducibilityMetadata` (roadmap task P8-02, ADR-0014 decision 4)."""

from __future__ import annotations

import importlib.metadata
import json
from datetime import UTC, datetime, timedelta, timezone
from importlib.metadata import PackageNotFoundError
from typing import Any

import pytest
from pydantic import ValidationError

from planexs.persistence.ReproducibilityMetadata import (
    TRACKED_PACKAGES,
    ReproducibilityMetadata,
)

CREATED = datetime(2026, 9, 25, 12, 30, 15, 250000, tzinfo=UTC)

#: What `Study` draws from the operating system when the caller gives no seed: 128 bits, far
#: beyond what a 64-bit integer holds, which is what a reader other than Python must handle.
BIG_ENTROPY = 2**127 + 123456789


def record(**changes: Any) -> ReproducibilityMetadata:
    """A valid record, with `changes` applied to the fields."""
    fields: dict[str, Any] = {
        "seed_entropy": 42,
        "random_seed": 42,
        "library_versions": {"planexs": "0.2.0", "torch": "not installed"},
        "planexs_version": "0.2.0",
        "created_at": CREATED,
    }
    fields.update(changes)
    return ReproducibilityMetadata(**fields)


def document(**changes: Any) -> dict[str, Any]:
    """The JSON form of a valid record, with `changes` applied: for a file read back."""
    fields = json.loads(record().model_dump_json())
    fields.update(changes)
    return fields


class TestTheTwoSeeds:
    def test_a_seed_the_caller_gave_is_the_entropy(self) -> None:
        metadata = record(seed_entropy=7, random_seed=7)

        assert metadata.seed_entropy == 7 and metadata.random_seed == 7

    def test_a_study_that_was_given_no_seed_has_an_entropy_and_no_random_seed(self) -> None:
        metadata = record(seed_entropy=BIG_ENTROPY, random_seed=None)

        assert metadata.seed_entropy == BIG_ENTROPY
        assert metadata.random_seed is None

    def test_random_seed_may_be_null_but_may_not_be_left_out(self) -> None:
        # `null` says that no seed was given. A missing key says nothing, so it is a mistake.
        fields = document()
        del fields["random_seed"]

        with pytest.raises(ValidationError, match="random_seed"):
            ReproducibilityMetadata.model_validate(fields)

    def test_a_record_whose_two_seeds_differ_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="random_seed is 1 but seed_entropy is 2"):
            record(seed_entropy=2, random_seed=1)

    def test_the_entropy_is_required(self) -> None:
        # A record without it cannot rebuild the random streams of the study.
        fields = document()
        del fields["seed_entropy"]

        with pytest.raises(ValidationError, match="seed_entropy"):
            ReproducibilityMetadata.model_validate(fields)

    @pytest.mark.parametrize("bad", [-1, 1.5, "7", True, None])
    def test_the_entropy_is_a_non_negative_integer(self, bad: object) -> None:
        with pytest.raises(ValidationError, match="seed_entropy"):
            record(seed_entropy=bad, random_seed=None)

    @pytest.mark.parametrize("bad", [-1, 1.5, "7", True])
    def test_a_random_seed_that_is_given_is_a_non_negative_integer(self, bad: object) -> None:
        with pytest.raises(ValidationError, match="random_seed"):
            record(seed_entropy=7, random_seed=bad)

    def test_zero_is_a_valid_seed(self) -> None:
        assert record(seed_entropy=0, random_seed=0).seed_entropy == 0


class TestTheJsonRoundTrip:
    @pytest.mark.parametrize(
        "changes",
        [{}, {"seed_entropy": BIG_ENTROPY, "random_seed": None}],
        ids=["a seed the caller gave", "an entropy of 128 bits"],
    )
    def test_the_record_is_written_and_read_back_equal(self, changes: dict[str, Any]) -> None:
        original = record(**changes)

        reloaded = ReproducibilityMetadata.model_validate_json(original.model_dump_json())

        assert reloaded == original

    def test_a_128_bit_entropy_is_written_as_an_exact_json_integer(self) -> None:
        text = record(seed_entropy=BIG_ENTROPY, random_seed=None).model_dump_json()

        assert json.loads(text)["seed_entropy"] == BIG_ENTROPY
        assert f'"seed_entropy":{BIG_ENTROPY}' in text

    def test_the_fields_are_written_in_the_order_of_adr_0014(self) -> None:
        assert list(json.loads(record().model_dump_json())) == [
            "seed_entropy",
            "random_seed",
            "library_versions",
            "planexs_version",
            "created_at",
        ]

    def test_an_absent_random_seed_is_written_as_null(self) -> None:
        text = record(seed_entropy=5, random_seed=None).model_dump_json()

        assert json.loads(text)["random_seed"] is None


class TestUnknownFields:
    def test_an_unknown_field_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="surprise"):
            ReproducibilityMetadata.model_validate(document(surprise=1))

    def test_a_missing_field_is_an_error(self) -> None:
        fields = document()
        del fields["library_versions"]

        with pytest.raises(ValidationError, match="library_versions"):
            ReproducibilityMetadata.model_validate(fields)


class TestTheCreationTime:
    def test_a_time_with_no_time_zone_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="no time zone"):
            record(created_at=datetime(2026, 9, 25, 12, 0, 0))

    def test_an_iso_text_with_no_time_zone_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="no time zone"):
            ReproducibilityMetadata.model_validate(document(created_at="2026-09-25T12:00:00"))

    def test_a_time_in_another_zone_is_converted_to_utc(self) -> None:
        paris = timezone(timedelta(hours=1))

        metadata = record(created_at=datetime(2026, 9, 25, 13, 0, 0, tzinfo=paris))

        assert metadata.created_at == datetime(2026, 9, 25, 12, 0, 0, tzinfo=UTC)
        assert metadata.created_at.utcoffset() == timedelta(0)

    def test_the_time_is_written_in_utc_and_read_back_to_the_same_instant(self) -> None:
        text = record().model_dump_json()

        assert json.loads(text)["created_at"] == "2026-09-25T12:30:15.250000Z"
        assert ReproducibilityMetadata.model_validate_json(text).created_at == CREATED


class TestTheRecordIsImmutable:
    def test_no_field_can_be_assigned(self) -> None:
        metadata = record()

        with pytest.raises(ValidationError, match="frozen"):
            metadata.seed_entropy = 1  # type: ignore[misc]


class TestCaptureCurrentEnvironment:
    def test_the_seed_is_recorded_as_both_the_seed_and_the_entropy(self) -> None:
        metadata = ReproducibilityMetadata.captureCurrentEnvironment(1234)

        assert metadata.random_seed == 1234
        assert metadata.seed_entropy == 1234

    def test_every_tracked_package_has_an_entry_and_planexs_is_installed(self) -> None:
        metadata = ReproducibilityMetadata.captureCurrentEnvironment(0)

        assert set(metadata.library_versions) == set(TRACKED_PACKAGES)
        assert all(text for text in metadata.library_versions.values())
        assert metadata.library_versions["planexs"] != "not installed"
        assert metadata.planexs_version == metadata.library_versions["planexs"]

    def test_a_package_that_is_not_installed_is_recorded_as_such(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def versionWithoutBotorch(name: str) -> str:
            if name == "botorch":
                raise PackageNotFoundError(name)
            return importlib.metadata.version(name)

        monkeypatch.setattr(
            "planexs.persistence.ReproducibilityMetadata.version", versionWithoutBotorch
        )

        metadata = ReproducibilityMetadata.captureCurrentEnvironment(0)

        assert metadata.library_versions["botorch"] == "not installed"
        assert metadata.library_versions["pydantic"] != "not installed"
        assert set(metadata.library_versions) == set(TRACKED_PACKAGES)

    def test_the_time_is_now_and_in_utc(self) -> None:
        before = datetime.now(UTC)

        metadata = ReproducibilityMetadata.captureCurrentEnvironment(0)

        assert before <= metadata.created_at <= datetime.now(UTC)
        assert metadata.created_at.utcoffset() == timedelta(0)

    def test_a_captured_record_survives_the_json_round_trip(self) -> None:
        metadata = ReproducibilityMetadata.captureCurrentEnvironment(99)

        assert (
            ReproducibilityMetadata.model_validate_json(metadata.model_dump_json()) == metadata
        )
