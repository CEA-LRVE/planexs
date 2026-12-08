"""Unit tests for `installedVersion` (roadmap task P8-04, ADR-0014 decision 4)."""

from __future__ import annotations

import importlib.metadata

import pytest

from planexs.persistence.installedVersion import NOT_INSTALLED, installedVersion


class TestInstalledVersion:
    def test_an_installed_package_gives_the_version_the_environment_reports(self) -> None:
        assert installedVersion("pydantic") == importlib.metadata.version("pydantic")

    def test_planexs_itself_is_installed(self) -> None:
        assert installedVersion("planexs") == importlib.metadata.version("planexs")
        assert installedVersion("planexs") != NOT_INSTALLED

    def test_a_package_that_is_not_installed_is_recorded_as_such(self) -> None:
        assert installedVersion("planexs-surely-not-installed") == NOT_INSTALLED

    def test_the_text_is_the_one_that_the_format_uses(self) -> None:
        assert NOT_INSTALLED == "not installed"

    @pytest.mark.parametrize("name", ["", " ", "\n", "a b", "../x", "x/y", "\x00"])
    def test_a_name_that_no_distribution_can_have_is_a_package_that_is_not_installed(
        self, name: str
    ) -> None:
        # A document read from a file may hold any text as a package name: asking for it must
        # not crash the load.
        assert installedVersion(name) == NOT_INSTALLED

    def test_the_name_is_matched_as_pip_matches_it(self) -> None:
        assert installedVersion("Pydantic") == installedVersion("pydantic")
