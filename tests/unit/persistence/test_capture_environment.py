"""Unit tests for `ReproducibilityMetadata.captureEnvironment` (roadmap task P8-07,
ADR-0014 decision 4).

What is tested: the record pairs the entropy of a study with the seed only when the caller gave
it; the versions are those installed, in the order of the tracked packages; the time is now, in
UTC; and `captureCurrentEnvironment`, which the 0.1.0 code uses, still means a seed that was
given.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from planexs.persistence.installedVersion import installedVersion
from planexs.persistence.ReproducibilityMetadata import (
    TRACKED_PACKAGES,
    ReproducibilityMetadata,
)


class TestCaptureEnvironment:
    """The record of a study whose seed may have been drawn."""

    def test_a_seed_that_was_given_is_recorded_twice(self) -> None:
        record = ReproducibilityMetadata.captureEnvironment(42, seed_given=True)
        assert (record.seed_entropy, record.random_seed) == (42, 42)

    def test_a_seed_that_was_drawn_is_recorded_as_the_entropy_alone(self) -> None:
        record = ReproducibilityMetadata.captureEnvironment(2**100, seed_given=False)
        assert record.seed_entropy == 2**100
        assert record.random_seed is None

    def test_the_versions_are_those_installed_in_the_order_of_the_tracked_packages(
        self,
    ) -> None:
        record = ReproducibilityMetadata.captureEnvironment(1, seed_given=True)
        assert tuple(record.library_versions) == TRACKED_PACKAGES
        for package in TRACKED_PACKAGES:
            assert record.library_versions[package] == installedVersion(package)
        assert record.planexs_version == installedVersion("planexs")

    def test_the_time_is_now_in_utc(self) -> None:
        before = datetime.now(UTC)
        record = ReproducibilityMetadata.captureEnvironment(1, seed_given=False)
        assert before <= record.created_at <= datetime.now(UTC)
        assert record.created_at.utcoffset() == timedelta(0)

    def test_a_negative_entropy_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            ReproducibilityMetadata.captureEnvironment(-1, seed_given=False)

    def test_the_seed_flag_is_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            ReproducibilityMetadata.captureEnvironment(1, True)  # type: ignore[misc]

    def test_the_record_round_trips_through_json(self) -> None:
        record = ReproducibilityMetadata.captureEnvironment(7, seed_given=False)
        again = ReproducibilityMetadata.model_validate_json(record.model_dump_json())
        assert again == record


class TestCaptureCurrentEnvironment:
    """The older entry point still means a seed that was given."""

    def test_it_records_the_seed_as_both(self) -> None:
        record = ReproducibilityMetadata.captureCurrentEnvironment(11)
        assert (record.seed_entropy, record.random_seed) == (11, 11)

    def test_it_agrees_with_capture_environment_on_everything_but_the_time(self) -> None:
        old = ReproducibilityMetadata.captureCurrentEnvironment(11)
        new = ReproducibilityMetadata.captureEnvironment(11, seed_given=True)
        assert old.model_copy(update={"created_at": new.created_at}) == new
