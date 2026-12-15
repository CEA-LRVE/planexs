"""Unit tests for the reproducibility record of a study (roadmap task P8-07, spec 5.11;
ADR-0014 decision 4).

What is tested: the record is captured when the study is built; it holds the entropy that keys
the random streams, and the seed only when the caller gave one; it says when and with which
libraries; it is not part of the configuration; and each study has its own.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from study_fakes import maximize, problemOf

from planexs.persistence.ReproducibilityMetadata import (
    TRACKED_PACKAGES,
    ReproducibilityMetadata,
)
from planexs.study.Study import Study


class TestTheRecord:
    """Captured when the study is built."""

    def test_it_is_a_reproducibility_record(self) -> None:
        study = Study(problemOf(), maximize(), seed=5)
        assert isinstance(study.reproducibility, ReproducibilityMetadata)

    def test_a_given_seed_is_recorded_as_the_entropy_and_as_given(self) -> None:
        record = Study(problemOf(), maximize(), seed=5).reproducibility
        assert (record.seed_entropy, record.random_seed) == (5, 5)

    def test_a_seed_that_was_drawn_is_recorded_as_the_entropy_only(self) -> None:
        study = Study(problemOf(), maximize())
        assert study.reproducibility.seed_entropy == study.seed
        assert study.reproducibility.random_seed is None

    def test_the_seed_zero_is_a_seed_that_was_given(self) -> None:
        record = Study(problemOf(), maximize(), seed=0).reproducibility
        assert (record.seed_entropy, record.random_seed) == (0, 0)

    def test_it_says_when_the_study_was_built_in_utc(self) -> None:
        before = datetime.now(UTC)
        record = Study(problemOf(), maximize(), seed=1).reproducibility
        after = datetime.now(UTC)
        assert record.created_at.utcoffset() == timedelta(0)
        assert before <= record.created_at <= after

    def test_it_lists_the_tracked_libraries_and_the_version_of_planexs(self) -> None:
        record = Study(problemOf(), maximize(), seed=1).reproducibility
        assert tuple(record.library_versions) == TRACKED_PACKAGES
        assert record.planexs_version == record.library_versions["planexs"]
        assert record.library_versions["torch"] != "not installed"

    def test_each_study_has_a_record_of_its_own(self) -> None:
        a = Study(problemOf(), maximize(), seed=1)
        b = Study(problemOf(), maximize(), seed=2)
        assert a.reproducibility is not b.reproducibility
        assert a.reproducibility.seed_entropy != b.reproducibility.seed_entropy

    def test_a_study_built_from_a_configuration_captures_its_own(self) -> None:
        config = Study(problemOf(), maximize(), seed=9).toConfig()
        record = Study.fromConfig(config).reproducibility
        assert (record.seed_entropy, record.random_seed) == (9, 9)

    def test_it_is_not_part_of_the_configuration(self) -> None:
        # What the study is made of does not depend on when it was built.
        a = Study(problemOf(), maximize(), seed=1).toConfig()
        b = Study(problemOf(), maximize(), seed=1).toConfig()
        assert a == b
        assert "reproducibility" not in a

    def test_the_record_does_not_change_while_the_study_is_used(self) -> None:
        study = Study(problemOf(), maximize(), seed=1)
        before = study.reproducibility
        study.ask(2)
        assert study.reproducibility == before

    def test_there_is_no_difference_of_environment_for_a_study_that_was_built(self) -> None:
        assert Study(problemOf(), maximize(), seed=1).environment_differences == ()
