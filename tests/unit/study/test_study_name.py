"""Unit tests for the name of a study (roadmap task P8-07, specification 5.11; ADR-0014).

What is tested: a study may be named and has none by default; a name must say something; it is
part of the resolved configuration, written first, and survives `fromConfig` and a YAML file;
nothing else in the study depends on it.
"""

from __future__ import annotations

import pytest
from study_fakes import maximize, problemOf

from planexs.core.ConfigError import ConfigError
from planexs.core.configFiles import dumpConfig, parseConfig
from planexs.study.Study import Study


def study(**kwargs: object) -> Study:
    """A study over the default problem and goal."""
    return Study(problemOf(), maximize(), seed=1, **kwargs)  # type: ignore[arg-type]


class TestTheName:
    """A label for the people who keep several studies."""

    def test_a_study_has_no_name_unless_it_is_given_one(self) -> None:
        assert study().name is None

    def test_a_name_is_kept_as_it_was_given(self) -> None:
        assert study(name=" Yield campaign 3 ").name == " Yield campaign 3 "

    @pytest.mark.parametrize("bad", ["", "   ", "\t\n", 3, 2.5, ["a"], True, b"name"])
    def test_a_name_that_says_nothing_is_refused_with_its_field(self, bad: object) -> None:
        with pytest.raises(ConfigError) as caught:
            study(name=bad)
        assert caught.value.field_path == "name"
        assert caught.value.component == "study"
        assert "None" in str(caught.value)

    def test_the_name_is_checked_before_the_goal_is_validated(self) -> None:
        # A cheap argument check comes first: the mistake that is named is the name.
        with pytest.raises(ConfigError) as caught:
            Study(problemOf(), maximize("gone"), name="")
        assert caught.value.field_path == "name"

    def test_the_name_changes_nothing_else(self) -> None:
        named, unnamed = study(name="x"), study()
        assert {k: v for k, v in named.toConfig().items() if k != "name"} == {
            k: v for k, v in unnamed.toConfig().items() if k != "name"
        }
        assert [dict(t.parameters) for t in named.ask(2)] == [
            dict(t.parameters) for t in unnamed.ask(2)
        ]


class TestTheNameInTheConfiguration:
    """It is configuration: written first, read back, and kept in a file."""

    def test_the_resolved_configuration_has_the_name_first(self) -> None:
        config = study(name="run-1").toConfig()
        assert next(iter(config)) == "name"
        assert config["name"] == "run-1"

    def test_a_study_with_no_name_writes_null(self) -> None:
        assert study().toConfig()["name"] is None

    def test_from_config_gives_the_study_its_name(self) -> None:
        data = study(name="run-1").toConfig()
        assert Study.fromConfig(data).name == "run-1"

    def test_the_configuration_is_a_fixed_point_with_a_name(self) -> None:
        config = study(name="run-1").toConfig()
        assert Study.fromConfig(config).toConfig() == config

    def test_a_blank_name_in_a_configuration_is_refused_with_its_field(self) -> None:
        data = {**study().toConfig(), "name": "  "}
        with pytest.raises(ConfigError) as caught:
            Study.fromConfig(data)
        assert caught.value.field_path == "name"

    def test_a_name_survives_a_yaml_file(self) -> None:
        config = study(name="run-1").toConfig()
        text = dumpConfig(config, "yaml")
        assert text.splitlines()[0] == "name: run-1"
        assert Study.fromConfig(parseConfig(text, "yaml")).name == "run-1"
