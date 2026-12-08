"""Unit tests for `EnvironmentDifference` (roadmap task P8-04, ADR-0014 decision 4)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from planexs.persistence.EnvironmentDifference import EnvironmentDifference


class TestDescribe:
    def test_two_versions_are_told_as_versions(self) -> None:
        difference = EnvironmentDifference(package="torch", saved="2.4.0", installed="2.5.1")

        assert difference.describe() == (
            "torch was version 2.4.0 when the study was created and is version 2.5.1 now"
        )

    def test_a_package_that_was_absent_is_told_as_such(self) -> None:
        difference = EnvironmentDifference(
            package="botorch", saved="not installed", installed="0.12.0"
        )

        assert difference.describe() == (
            "botorch was not installed when the study was created and is version 0.12.0 now"
        )

    def test_a_package_that_is_absent_now_is_told_as_such(self) -> None:
        difference = EnvironmentDifference(
            package="gpytorch", saved="1.13", installed="not installed"
        )

        assert difference.describe() == (
            "gpytorch was version 1.13 when the study was created and is not installed now"
        )


class TestTheRecord:
    def test_it_is_plain_data_that_survives_the_json_round_trip(self) -> None:
        difference = EnvironmentDifference(package="torch", saved="2.4.0", installed="2.5.1")

        assert EnvironmentDifference.model_validate_json(difference.model_dump_json()) == (
            difference
        )

    def test_it_is_immutable(self) -> None:
        difference = EnvironmentDifference(package="torch", saved="2.4.0", installed="2.5.1")

        with pytest.raises(ValidationError, match="frozen"):
            difference.installed = "9"  # type: ignore[misc]

    def test_an_unknown_field_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="severity"):
            EnvironmentDifference(
                package="torch",
                saved="1",
                installed="2",
                severity="high",  # type: ignore[call-arg]
            )
