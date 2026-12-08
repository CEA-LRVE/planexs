"""Unit tests for `ManifestEntry` and `PluginOrigin` (roadmap task P8-02, ADR-0014)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from planexs.persistence.ManifestEntry import ManifestEntry
from planexs.persistence.PluginOrigin import PluginOrigin

#: Names that no registry accepts, each with what is wrong with it.
BAD_NAMES = {
    "uppercase": "Surrogate",
    "hyphen": "single-task-gp",
    "leading digit": "1gp",
    "leading underscore": "_gp",
    "trailing underscore": "gp_",
    "double underscore": "single__gp",
    "space": "single task",
    "empty": "",
    "trailing newline": "gp\n",
}


class TestPluginOrigin:
    def test_both_facts_can_be_known(self) -> None:
        origin = PluginOrigin(distribution="planexs-extras", version="1.4.0")

        assert origin.distribution == "planexs-extras" and origin.version == "1.4.0"

    @pytest.mark.parametrize(
        "facts",
        [
            {"distribution": "planexs-extras", "version": None},
            {"distribution": None, "version": "1.4.0"},
            {"distribution": None, "version": None},
        ],
        ids=["version unknown", "distribution unknown", "nothing known"],
    )
    def test_either_fact_can_be_unknown(self, facts: dict[str, Any]) -> None:
        assert PluginOrigin(**facts).model_dump() == facts

    @pytest.mark.parametrize("missing", ["distribution", "version"])
    def test_a_key_that_is_left_out_is_an_error_and_not_an_unknown(self, missing: str) -> None:
        # The two keys are always written: "unknown" is `null`, never a missing key.
        facts: dict[str, Any] = {"distribution": "planexs-extras", "version": "1.4.0"}
        del facts[missing]

        with pytest.raises(ValidationError, match=missing):
            PluginOrigin.model_validate(facts)

    @pytest.mark.parametrize("field", ["distribution", "version"])
    def test_a_blank_fact_is_an_error(self, field: str) -> None:
        facts: dict[str, Any] = {"distribution": "planexs-extras", "version": "1.4.0"}
        facts[field] = ""

        with pytest.raises(ValidationError, match=field):
            PluginOrigin.model_validate(facts)

    def test_an_unknown_field_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="url"):
            PluginOrigin.model_validate({"distribution": "p", "version": "1", "url": "x"})

    def test_it_is_immutable(self) -> None:
        origin = PluginOrigin(distribution="p", version="1")

        with pytest.raises(ValidationError, match="frozen"):
            origin.version = "2"  # type: ignore[misc]


class TestManifestEntry:
    def test_a_component_of_planexs_has_no_plugin(self) -> None:
        entry = ManifestEntry(kind="surrogate", name="single_task_gp_v1", plugin=None)

        assert entry.plugin is None

    def test_a_component_of_a_plugin_names_it(self) -> None:
        origin = PluginOrigin(distribution="planexs-extras", version="1.4.0")

        entry = ManifestEntry(kind="surrogate", name="deep_kernel_gp", plugin=origin)

        assert entry.plugin == origin

    def test_the_plugin_key_is_always_written(self) -> None:
        # "A component of planexs" is a statement in the document: `plugin` is `null`.
        entry = ManifestEntry(kind="surrogate", name="single_task_gp_v1", plugin=None)

        assert json.loads(entry.model_dump_json()) == {
            "kind": "surrogate",
            "name": "single_task_gp_v1",
            "plugin": None,
        }
        with pytest.raises(ValidationError, match="plugin"):
            ManifestEntry.model_validate({"kind": "surrogate", "name": "single_task_gp_v1"})

    @pytest.mark.parametrize("plugin", [None, {"distribution": "p", "version": "1"}])
    def test_the_entry_survives_the_json_round_trip(
        self, plugin: dict[str, str] | None
    ) -> None:
        original = ManifestEntry.model_validate(
            {"kind": "outcome_kind", "name": "count_v2", "plugin": plugin}
        )

        assert ManifestEntry.model_validate_json(original.model_dump_json()) == original

    @pytest.mark.parametrize("field", ["kind", "name"])
    @pytest.mark.parametrize("bad", BAD_NAMES.values(), ids=BAD_NAMES.keys())
    def test_a_kind_or_name_that_no_registry_could_hold_is_refused(
        self, field: str, bad: str
    ) -> None:
        fields: dict[str, Any] = {
            "kind": "surrogate",
            "name": "single_task_gp_v1",
            "plugin": None,
        }
        fields[field] = bad

        with pytest.raises(ValidationError, match="not a valid component name"):
            ManifestEntry.model_validate(fields)

    @pytest.mark.parametrize("name", ["gp", "single_task_gp_v1", "a1_b2_c3", "x"])
    def test_a_registered_style_name_is_accepted(self, name: str) -> None:
        assert ManifestEntry(kind="surrogate", name=name, plugin=None).name == name

    def test_an_unknown_field_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="path"):
            ManifestEntry.model_validate(
                {"kind": "surrogate", "name": "gp", "plugin": None, "path": "x.y"}
            )

    def test_a_plugin_with_a_field_that_does_not_exist_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="license"):
            ManifestEntry.model_validate(
                {
                    "kind": "surrogate",
                    "name": "gp",
                    "plugin": {"distribution": "p", "version": "1", "license": "MIT"},
                }
            )

    def test_it_is_immutable(self) -> None:
        entry = ManifestEntry(kind="surrogate", name="gp", plugin=None)

        with pytest.raises(ValidationError, match="frozen"):
            entry.name = "other"  # type: ignore[misc]
