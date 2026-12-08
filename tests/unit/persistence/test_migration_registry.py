"""Unit tests for `MigrationRegistry` (roadmap task P8-05, specification 5.11, ADR-0014
decision 7): the migrations that bring an older snapshot document to the current format, and
what loading does with a document by its format version.

The documents are plain dictionaries and the steps are small artificial ones, so what each test
checks is the rule of the registry and not the shape of a real snapshot. The registries here
are the tests' own; the one that ships with planexs is in `test_default_migrations.py`.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

import pytest

from planexs.core.ConfigError import ConfigError
from planexs.core.RegistryError import RegistryError
from planexs.persistence.Migration import Migration
from planexs.persistence.MigrationRegistry import MigrationRegistry

WHERE = "snapshot file 'study.json'"
LOGGER = "planexs.persistence.MigrationRegistry"


def stamp(version: int, trail: list[int] | None = None) -> Migration:
    """A step from `version` that leaves a mark of its own in the document it is given, and
    notes in `trail`, when there is one, that it ran."""

    def apply(document: dict[str, Any]) -> dict[str, Any]:
        if trail is not None:
            trail.append(version)
        document.setdefault("marks", []).append(f"{version}->{version + 1}")
        document[f"saw_{version}"] = dict(document).get("format_version")
        return document

    return Migration(version, apply, f"Marks the document that it was at version {version}.")


def registryOf(current: int, *steps: Migration) -> MigrationRegistry:
    registry = MigrationRegistry(current=current)
    for step in steps:
        registry.register(step)
    return registry


def document(version: object = 1, **fields: Any) -> dict[str, Any]:
    return {"format_version": version, "name": "study", **fields}


class TestAChainOfTwoMigrations:
    def test_a_document_goes_from_the_first_version_to_the_current_one_through_both(
        self,
    ) -> None:
        registry = registryOf(3, stamp(1), stamp(2))

        migrated = registry.migrate(document(1), where=WHERE)

        assert migrated == {
            "format_version": 3,
            "name": "study",
            "marks": ["1->2", "2->3"],
            "saw_1": 1,
            "saw_2": 2,
        }

    def test_each_step_works_on_what_the_step_before_returned(self) -> None:
        # Version 1 has `title`, version 2 calls it `label`, and version 3 wraps it in a list.
        def rename(d: dict[str, Any]) -> dict[str, Any]:
            return {"format_version": d["format_version"], "label": d["title"]}

        def wrap(d: dict[str, Any]) -> dict[str, Any]:
            return {"format_version": d["format_version"], "labels": [d["label"]]}

        registry = registryOf(
            3, Migration(1, rename, "Renames `title`."), Migration(2, wrap, "Lists the label.")
        )

        migrated = registry.migrate({"format_version": 1, "title": "t"}, where=WHERE)

        assert migrated == {"format_version": 3, "labels": ["t"]}

    def test_a_document_of_the_second_version_takes_only_the_second_step(self) -> None:
        trail: list[int] = []
        registry = registryOf(3, stamp(1, trail), stamp(2, trail))

        migrated = registry.migrate(document(2), where=WHERE)

        assert trail == [2]
        assert migrated["format_version"] == 3
        assert migrated["marks"] == ["2->3"]


class TestTheOrderOfApplication:
    def test_the_steps_run_in_increasing_order_of_version(self) -> None:
        trail: list[int] = []
        registry = registryOf(
            5, stamp(1, trail), stamp(2, trail), stamp(3, trail), stamp(4, trail)
        )

        registry.migrate(document(1), where=WHERE)

        assert trail == [1, 2, 3, 4]

    def test_it_does_not_depend_on_the_order_of_registration(self) -> None:
        trail: list[int] = []
        registry = registryOf(
            5, stamp(4, trail), stamp(2, trail), stamp(1, trail), stamp(3, trail)
        )

        registry.migrate(document(1), where=WHERE)

        assert trail == [1, 2, 3, 4]

    def test_each_step_sees_the_version_that_the_step_before_it_set(self) -> None:
        registry = registryOf(4, stamp(1), stamp(2), stamp(3))

        migrated = registry.migrate(document(1), where=WHERE)

        assert [migrated["saw_1"], migrated["saw_2"], migrated["saw_3"]] == [1, 2, 3]

    def test_every_step_runs_exactly_once(self) -> None:
        trail: list[int] = []
        registry = registryOf(4, stamp(1, trail), stamp(2, trail), stamp(3, trail))

        registry.migrate(document(1), where=WHERE)

        assert sorted(trail) == [1, 2, 3]
        assert len(trail) == len(set(trail))

    def test_a_document_that_is_current_runs_no_step(self) -> None:
        trail: list[int] = []
        registry = registryOf(3, stamp(1, trail), stamp(2, trail))

        migrated = registry.migrate(document(3), where=WHERE)

        assert trail == []
        assert migrated == document(3)


class TestTheVersionAfterEachStep:
    def test_it_is_set_by_the_registry_even_if_the_step_forgets_it(self) -> None:
        forgetful = Migration(
            1,
            lambda d: {key: v for key, v in d.items() if key != "format_version"},
            "Drops it.",
        )

        assert (
            registryOf(2, forgetful).migrate(document(1), where=WHERE)["format_version"] == 2
        )

    def test_it_is_set_by_the_registry_even_if_the_step_sets_a_wrong_one(self) -> None:
        wrong = Migration(1, lambda d: {**d, "format_version": 99}, "Sets another one.")

        assert registryOf(2, wrong).migrate(document(1), where=WHERE)["format_version"] == 2

    def test_a_chain_ends_at_the_current_version_whatever_the_steps_do(self) -> None:
        wrong = Migration(1, lambda d: {**d, "format_version": 0}, "Sets another one.")

        migrated = registryOf(3, wrong, stamp(2)).migrate(document(1), where=WHERE)

        assert migrated["format_version"] == 3
        assert migrated["saw_2"] == 2


class TestTheDocumentThatIsGiven:
    def test_a_step_that_changes_what_it_is_given_does_not_change_the_callers_document(
        self,
    ) -> None:
        nested = {"format_version": 1, "trials": [{"id": 0, "values": {"x": 1}}]}
        before = copy.deepcopy(nested)

        def mutate(d: dict[str, Any]) -> dict[str, Any]:
            d["trials"][0]["values"]["x"] = 99
            d["trials"].append({"id": 1})
            del d["format_version"]
            return d

        migrated = registryOf(2, Migration(1, mutate, "Changes it in place.")).migrate(
            nested, where=WHERE
        )

        assert nested == before
        assert migrated["trials"][0]["values"]["x"] == 99

    def test_a_document_that_is_current_is_not_changed_either(self) -> None:
        given = document(2, trials=[1, 2])
        before = copy.deepcopy(given)

        result = registryOf(2, stamp(1)).migrate(given, where=WHERE)
        result["added"] = True
        del result["name"]

        assert given == before

    def test_a_document_that_is_current_comes_back_equal(self) -> None:
        given = document(2, trials=[1, 2])

        assert registryOf(2, stamp(1)).migrate(given, where=WHERE) == given


class TestADocumentOfANewerVersion:
    def test_it_is_refused_and_the_error_names_both_versions(self) -> None:
        registry = registryOf(3, stamp(1), stamp(2))

        with pytest.raises(ConfigError) as raised:
            registry.migrate(document(4), where=WHERE)

        error = raised.value
        assert error.message == (
            "Cannot load snapshot file 'study.json': it has format version 4, and this "
            "version of planexs reads format versions up to 3."
        )
        assert error.field_path == "format_version"
        assert error.suggestion == "use a newer version of planexs, one that reads this format"

    def test_the_whole_message_is_rendered_with_its_hints(self) -> None:
        with pytest.raises(ConfigError) as raised:
            registryOf(3, stamp(1), stamp(2)).migrate(document(4), where=WHERE)

        assert str(raised.value) == (
            "Cannot load snapshot file 'study.json': it has format version 4, and this "
            "version of planexs reads format versions up to 3.\n"
            "Field: format_version\n"
            "Suggestion: use a newer version of planexs, one that reads this format"
        )

    @pytest.mark.parametrize("newer", [4, 5, 1000, 2**70], ids=repr)
    def test_any_version_above_the_current_one_is_refused(self, newer: int) -> None:
        with pytest.raises(ConfigError, match=f"format version {newer},"):
            registryOf(3, stamp(1), stamp(2)).migrate(document(newer), where=WHERE)

    def test_it_is_refused_when_no_migration_exists_at_all(self) -> None:
        with pytest.raises(ConfigError, match="reads format versions up to 1"):
            registryOf(1).migrate(document(2), where=WHERE)

    def test_no_step_runs_for_it(self) -> None:
        trail: list[int] = []
        registry = registryOf(3, stamp(1, trail), stamp(2, trail))

        with pytest.raises(ConfigError):
            registry.migrate(document(4), where=WHERE)

        assert trail == []

    def test_the_next_version_is_refused_as_well_as_a_far_one(self) -> None:
        with pytest.raises(ConfigError, match="format version 2,"):
            registryOf(1).migrate(document(2), where=WHERE)


class TestADocumentOfAnOlderVersionThanAnyThatIsMigrated:
    def test_it_is_refused_with_the_oldest_version_that_is_read(self) -> None:
        registry = registryOf(4, stamp(2), stamp(3))

        with pytest.raises(ConfigError) as raised:
            registry.migrate(document(1), where=WHERE)

        assert raised.value.message == (
            "Cannot load snapshot file 'study.json': it has format version 1, older than the "
            "oldest that this version of planexs reads (2)."
        )
        assert raised.value.field_path == "format_version"
        assert raised.value.suggestion == (
            "use the version of planexs that saved it, or an older one that reads this format"
        )

    def test_with_no_migration_the_oldest_that_is_read_is_the_current_one(self) -> None:
        with pytest.raises(
            ConfigError,
            match=r"older than the oldest that this version of "
            r"planexs reads \(3\)",
        ):
            registryOf(3).migrate(document(2), where=WHERE)

    @pytest.mark.parametrize("old", [0, -1, -100])
    def test_a_version_below_every_known_one_is_refused(self, old: int) -> None:
        with pytest.raises(ConfigError, match="older than the oldest"):
            registryOf(3, stamp(1), stamp(2)).migrate(document(old), where=WHERE)

    def test_no_step_runs_for_it(self) -> None:
        trail: list[int] = []

        with pytest.raises(ConfigError):
            registryOf(4, stamp(2, trail), stamp(3, trail)).migrate(document(1), where=WHERE)

        assert trail == []

    def test_a_version_that_has_all_its_steps_is_not_old(self) -> None:
        migrated = registryOf(4, stamp(2), stamp(3)).migrate(document(2), where=WHERE)

        assert migrated["format_version"] == 4


class TestAGapInTheChain:
    def test_it_is_a_defect_of_planexs_that_the_message_says_so(self) -> None:
        # Steps 1 and 3 exist, step 2 does not.
        registry = registryOf(4, stamp(1), stamp(3))

        with pytest.raises(ConfigError) as raised:
            registry.migrate(document(1), where=WHERE)

        assert raised.value.message == (
            "Cannot load snapshot file 'study.json': this version of planexs has no migration "
            "from format version 2 to 3, so it cannot bring format version 1 to 4."
        )
        assert raised.value.field_path == "format_version"
        assert (
            raised.value.suggestion == "this is a defect of this version of planexs: report it"
        )

    def test_a_document_that_starts_after_the_gap_is_migrated(self) -> None:
        migrated = registryOf(4, stamp(1), stamp(3)).migrate(document(3), where=WHERE)

        assert migrated["format_version"] == 4


class TestAStepThatFails:
    @pytest.mark.parametrize(
        "failure",
        [
            KeyError("trials"),
            TypeError("bad"),
            ValueError("bad"),
            AttributeError("bad"),
            IndexError("bad"),
        ],
        ids=lambda failure: type(failure).__name__,
    )
    def test_it_is_reported_as_a_document_that_cannot_be_loaded_with_the_step_named(
        self, failure: Exception
    ) -> None:
        def broken(_: dict[str, Any]) -> dict[str, Any]:
            raise failure

        registry = registryOf(2, Migration(1, broken, "Moves the trials."))

        with pytest.raises(ConfigError) as raised:
            registry.migrate(document(1), where=WHERE)

        assert raised.value.message == (
            "Cannot load snapshot file 'study.json': migrating it from format version 1 to 2 "
            f"failed (Moves the trials.): {type(failure).__name__}: {failure}."
        )
        assert raised.value.__cause__ is failure
        assert raised.value.suggestion == (
            "the document may be damaged or edited by hand: restore it from a copy, and if "
            "planexs wrote it as it is, report this"
        )

    def test_the_step_that_fails_is_the_one_that_is_named_in_a_chain(self) -> None:
        def broken(_: dict[str, Any]) -> dict[str, Any]:
            raise KeyError("x")

        registry = registryOf(4, stamp(1), Migration(2, broken, "Breaks."), stamp(3))

        with pytest.raises(ConfigError, match="from format version 2 to 3 failed"):
            registry.migrate(document(1), where=WHERE)

    def test_the_steps_after_it_do_not_run(self) -> None:
        trail: list[int] = []

        def broken(_: dict[str, Any]) -> dict[str, Any]:
            raise KeyError("x")

        registry = registryOf(
            4, stamp(1, trail), Migration(2, broken, "Breaks."), stamp(3, trail)
        )

        with pytest.raises(ConfigError):
            registry.migrate(document(1), where=WHERE)

        assert trail == [1]

    def test_another_kind_of_error_is_a_defect_and_rises_as_it_is(self) -> None:
        def broken(_: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("a bug")

        with pytest.raises(RuntimeError, match="a bug"):
            registryOf(2, Migration(1, broken, "Breaks.")).migrate(document(1), where=WHERE)

    def test_a_step_that_returns_no_dictionary_is_a_defect_of_the_step(self) -> None:
        returnsNone = Migration(1, lambda d: None, "Forgets to return.")  # type: ignore[arg-type,return-value]

        with pytest.raises(
            TypeError,
            match=r"from format version 1 \(Forgets to return\.\) "
            r"must return a dictionary, not NoneType",
        ):
            registryOf(2, returnsNone).migrate(document(1), where=WHERE)

    def test_nothing_is_logged_as_migrated(self, caplog: pytest.LogCaptureFixture) -> None:
        def broken(_: dict[str, Any]) -> dict[str, Any]:
            raise KeyError("x")

        with caplog.at_level(logging.DEBUG, logger=LOGGER), pytest.raises(ConfigError):
            registryOf(2, Migration(1, broken, "Breaks.")).migrate(document(1), where=WHERE)

        assert caplog.records == []


class TestLogging:
    def test_a_migration_is_logged_once_at_info_with_both_versions(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            registryOf(3, stamp(1), stamp(2)).migrate(document(1), where=WHERE)

        assert [(r.levelno, r.name, r.getMessage()) for r in caplog.records] == [
            (
                logging.INFO,
                LOGGER,
                "Migrated snapshot file 'study.json' from format version 1 to 3 in memory; "
                "the stored document is not changed.",
            )
        ]

    def test_a_document_that_is_current_logs_nothing(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            registryOf(3, stamp(1), stamp(2)).migrate(document(3), where=WHERE)

        assert caplog.records == []


class TestADocumentWithoutAFormatVersion:
    def test_it_comes_back_as_it_is_for_the_schema_to_report(self) -> None:
        given = {"name": "study", "trials": []}

        assert registryOf(2, stamp(1)).migrate(given, where=WHERE) == given

    @pytest.mark.parametrize("key", ["search_space", "backend_state"])
    def test_a_snapshot_of_planexs_0_1_0_is_refused_and_says_so(self, key: str) -> None:
        legacy = {"name": "study", key: {}, "trials": []}

        with pytest.raises(ConfigError) as raised:
            registryOf(2, stamp(1)).migrate(legacy, where=WHERE)

        assert raised.value.message == (
            "Cannot load snapshot file 'study.json': it is a snapshot of planexs 0.1.0, which "
            f"this version does not read (it has no format_version and holds {key!r})."
        )
        assert raised.value.suggestion == (
            "build a new study and attach the observations of the old one"
        )

    def test_both_keys_are_named_when_both_are_there(self) -> None:
        legacy = {
            "name": "study",
            "search_space": {},
            "backend_state": {},
            "backend_kind": "ax",
        }

        with pytest.raises(ConfigError, match=r"holds 'search_space', 'backend_state'\)"):
            registryOf(1).migrate(legacy, where=WHERE)

    def test_a_document_that_has_a_version_is_not_taken_for_a_0_1_0_one(self) -> None:
        # The keys alone do not make it one: a 0.1.0 document has no `format_version`.
        given = document(1, search_space={})

        assert registryOf(2, stamp(1)).migrate(given, where=WHERE)["format_version"] == 2

    def test_the_message_does_not_ask_for_a_newer_planexs(self) -> None:
        with pytest.raises(ConfigError) as raised:
            registryOf(1).migrate({"backend_state": {}}, where=WHERE)

        assert "newer" not in str(raised.value)
        assert raised.value.field_path is None


class TestAVersionThatIsNotAnInteger:
    @pytest.mark.parametrize(
        "bad", ["1", 1.0, 1.5, None, True, False, [1], {"v": 1}], ids=repr
    )
    def test_it_comes_back_as_it_is_for_the_schema_to_report(self, bad: object) -> None:
        given = {"format_version": bad, "name": "study"}

        assert registryOf(3, stamp(1), stamp(2)).migrate(given, where=WHERE) == given

    def test_no_step_runs_for_it(self) -> None:
        trail: list[int] = []

        registryOf(3, stamp(1, trail), stamp(2, trail)).migrate(
            {"format_version": "1"}, where=WHERE
        )

        assert trail == []


class TestRegistering:
    def test_the_versions_that_have_a_step_are_listed_in_increasing_order(self) -> None:
        assert registryOf(5, stamp(3), stamp(1), stamp(2)).versions() == [1, 2, 3]

    def test_a_new_registry_has_no_step(self) -> None:
        assert registryOf(2).versions() == []

    def test_it_knows_the_version_it_ends_at(self) -> None:
        assert registryOf(7).current == 7

    def test_registries_do_not_share_their_steps(self) -> None:
        first, second = registryOf(3, stamp(1)), registryOf(3)

        assert first.versions() == [1]
        assert second.versions() == []

    def test_version_zero_is_a_version_that_a_step_can_read(self) -> None:
        # The first real version is 1, but the framework counts from 0 so that an artificial
        # document of version 0 can be migrated in a test.
        assert registryOf(1, stamp(0)).migrate(document(0), where=WHERE)["format_version"] == 1

    def test_a_second_step_from_the_same_version_is_refused_and_the_first_is_kept(
        self,
    ) -> None:
        registry = registryOf(2, stamp(1))

        with pytest.raises(RegistryError) as raised:
            registry.register(
                Migration(
                    1, lambda d: {**d, "other": True}, "A second way to leave version 1."
                )
            )

        assert raised.value.message == (
            "A migration from format version 1 is already registered "
            "('Marks the document that it was at version 1.')."
        )
        assert raised.value.component == "migration"
        assert raised.value.suggestion is not None
        assert "other" not in registry.migrate(document(1), where=WHERE)

    @pytest.mark.parametrize("version", [3, 4, 100])
    def test_a_step_from_the_current_version_or_later_is_refused(self, version: int) -> None:
        registry = MigrationRegistry(current=3)

        with pytest.raises(RegistryError) as raised:
            registry.register(stamp(version))

        assert raised.value.message == (
            f"Cannot register a migration from format version {version}: the current version "
            "is 3, and a migration leads to the next version, so it can read 2 at most."
        )
        assert raised.value.suggestion == (
            "raise the current format version together with the migration"
        )
        assert registry.versions() == []

    @pytest.mark.parametrize("version", [-1, True, 1.0, "1", None], ids=repr)
    def test_a_version_that_is_not_a_non_negative_integer_is_refused(
        self, version: Any
    ) -> None:
        registry = MigrationRegistry(current=3)

        with pytest.raises(RegistryError, match="non-negative integer"):
            registry.register(Migration(version, lambda d: d, "Reads nothing."))

        assert registry.versions() == []

    @pytest.mark.parametrize("blank", ["", "   ", "\n"], ids=repr)
    def test_a_step_without_a_description_is_refused(self, blank: str) -> None:
        registry = MigrationRegistry(current=3)

        with pytest.raises(RegistryError, match="has no description"):
            registry.register(Migration(1, lambda d: d, blank))

        assert registry.versions() == []
