"""Unit tests for the `json_v1` repository (roadmap task P8-03, specification 5.11, ADR-0014
decision 9).

What both repositories do is tested in `test_repository_contract.py`. Here is what only the
file does: the form of the file, the replacement of the file so that a save that fails leaves
the old one, the permissions, and the errors of a file that is missing, damaged or not a
snapshot, each of which names the path.
"""

from __future__ import annotations

import errno
import json
import math
import os
import stat
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from snapshot_cases import loadableSnapshot

from planexs.core.ConfigError import ConfigError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.persistence.JsonRepository import JsonRepository
from planexs.persistence.JsonRepositoryConfig import JsonRepositoryConfig
from planexs.persistence.repositoryRegistry import repositoryRegistry

COMPONENT = "repository 'json_v1'"


def repositoryAt(path: Path | str) -> JsonRepository:
    return JsonRepository(JsonRepositoryConfig(path=str(path)))


@pytest.fixture
def target(tmp_path: Path) -> Path:
    return tmp_path / "study.json"


def listing(directory: Path) -> list[str]:
    """The names in `directory`, hidden files included: a stray temporary file shows here."""
    return sorted(entry.name for entry in directory.iterdir())


class TestTheFile:
    def test_it_is_utf_8_json_indented_by_two_spaces_with_a_final_newline(
        self, target: Path
    ) -> None:
        repositoryAt(target).save(loadableSnapshot())

        text = target.read_bytes().decode("utf-8")

        assert text.startswith('{\n  "format_version": 1,\n  "name": "reactor study",\n')
        assert text.endswith("}\n") and not text.endswith("\n\n")
        assert json.loads(text)["format_version"] == 1

    def test_it_is_pretty_printed_and_not_one_line(self, target: Path) -> None:
        repositoryAt(target).save(loadableSnapshot())

        assert len(target.read_text(encoding="utf-8").splitlines()) > 100

    def test_the_fields_are_in_the_order_of_the_document(self, target: Path) -> None:
        repositoryAt(target).save(loadableSnapshot())

        assert list(json.loads(target.read_text(encoding="utf-8"))) == [
            "format_version",
            "name",
            "problem",
            "goal",
            "policy",
            "analyses",
            "stopping",
            "runtime",
            "parameterization_check",
            "recipe_position",
            "trials",
            "history_version",
            "ask_count",
            "component_states",
            "reproducibility",
            "manifest",
        ]

    def test_it_has_no_carriage_return_so_that_it_is_the_same_on_every_platform(
        self, target: Path
    ) -> None:
        repositoryAt(target).save(loadableSnapshot())

        assert b"\r" not in target.read_bytes()

    def test_text_that_is_not_ascii_is_written_as_typed(self, target: Path) -> None:
        repositoryAt(target).save(loadableSnapshot(name="réacteur Å, 反応"))

        raw = target.read_bytes()

        assert "réacteur Å, 反応".encode() in raw
        assert b"\\u" not in raw

    def test_a_128_bit_integer_is_written_as_an_exact_json_integer(self, target: Path) -> None:
        repositoryAt(target).save(loadableSnapshot())

        assert f'"seed_entropy": {2**127 + 987654321},' in target.read_text(encoding="utf-8")

    def test_a_plain_json_reader_can_read_it(self, target: Path) -> None:
        # No library of planexs is needed to read the file: that is what "human-inspectable"
        # and "data" mean.
        repositoryAt(target).save(loadableSnapshot())

        document = json.loads(target.read_text(encoding="utf-8"))

        assert document["trials"][2]["state"] == "failed"
        assert document["trials"][2]["reason"] == "the furnace tripped"

    def test_the_directory_holds_that_one_file_and_nothing_else(
        self, tmp_path: Path, target: Path
    ) -> None:
        repositoryAt(target).save(loadableSnapshot())
        repositoryAt(target).save(loadableSnapshot(name="second"))

        assert listing(tmp_path) == ["study.json"]


class TestReadingAFile:
    def test_a_file_that_pydantic_wrote_is_read(self, target: Path) -> None:
        target.write_text(loadableSnapshot().model_dump_json(indent=2), encoding="utf-8")

        assert repositoryAt(target).load().name == "reactor study"

    def test_a_file_whose_fields_are_in_another_order_is_read(self, target: Path) -> None:
        document = json.loads(loadableSnapshot().model_dump_json())
        reordered = {key: document[key] for key in reversed(document)}
        target.write_text(json.dumps(reordered), encoding="utf-8")

        assert repositoryAt(target).load().ask_count == 6

    def test_a_file_with_windows_line_endings_is_read(self, target: Path) -> None:
        text = loadableSnapshot().model_dump_json(indent=2).replace("\n", "\r\n")
        target.write_bytes(text.encode("utf-8"))

        assert repositoryAt(target).load().name == "reactor study"

    def test_a_file_with_white_space_around_it_is_read(self, target: Path) -> None:
        target.write_text(
            "\n\n  " + loadableSnapshot().model_dump_json() + "\n\n\n", encoding="utf-8"
        )

        assert repositoryAt(target).load().name == "reactor study"

    def test_reading_leaves_the_file_as_it_was(self, target: Path) -> None:
        repositoryAt(target).save(loadableSnapshot())
        before = (target.read_bytes(), target.stat().st_mtime_ns)

        repositoryAt(target).load()

        assert (target.read_bytes(), target.stat().st_mtime_ns) == before

    def test_another_repository_on_the_same_file_reads_what_the_first_saved(
        self, target: Path
    ) -> None:
        # The file is the medium: the repository object holds nothing but where it is.
        repositoryAt(target).save(loadableSnapshot(name="shared"))

        assert repositoryAt(target).load().name == "shared"

    def test_a_relative_path_is_read_against_the_working_directory_of_the_call(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        repository = repositoryAt("relative.json")

        repository.save(loadableSnapshot())

        assert (tmp_path / "relative.json").exists()
        assert repository.load().name == "reactor study"


def corrupt(kind: str, valid: str) -> bytes:
    """The bytes of a damaged copy of a valid file, damaged in the way `kind` says."""
    document = json.loads(valid)
    damaged: dict[str, Callable[[], bytes]] = {
        "empty": lambda: b"",
        "blank": lambda: b"  \n\n",
        "cut in half": lambda: valid[: len(valid) // 2].encode(),
        "cut at the last brace": lambda: valid.rstrip()[:-1].encode(),
        "binary": lambda: bytes(range(256)),
        "a pickle": lambda: b"\x80\x04\x95\x10\x00\x00\x00\x00\x00\x00\x00\x8c\x04nt\x94.",
        "invalid utf-8": lambda: b'{"format_version": 1, "name": "\xff\xfe"}',
        "an array": lambda: b"[1, 2, 3]",
        "a number": lambda: b"42",
        "null": lambda: b"null",
        "a duplicate key": lambda: valid.replace(
            '"ask_count": 6,', '"ask_count": 6, "ask_count": 7,'
        ).encode(),
        "NaN": lambda: valid.replace('"weight": 1.0', '"weight": NaN').encode(),
        "an unknown field": lambda: json.dumps({**document, "surprise": 1}).encode(),
        "a missing version": lambda: json.dumps(
            {k: v for k, v in document.items() if k != "format_version"}
        ).encode(),
        "a version that is text": lambda: json.dumps(
            {**document, "format_version": "1"}
        ).encode(),
        "a trial in an unknown state": lambda: valid.replace(
            '"state": "failed"', '"state": "finished"'
        ).encode(),
        "an empty object": lambda: b"{}",
    }
    return damaged[kind]()


CORRUPTIONS = [
    "empty",
    "blank",
    "cut in half",
    "cut at the last brace",
    "binary",
    "a pickle",
    "invalid utf-8",
    "an array",
    "a number",
    "null",
    "a duplicate key",
    "NaN",
    "an unknown field",
    "a missing version",
    "a version that is text",
    "a trial in an unknown state",
    "an empty object",
]


class TestACorruptedFile:
    """The error is a `ConfigError` that names the path, whatever was done to the file."""

    @pytest.mark.parametrize("kind", CORRUPTIONS)
    def test_it_raises_a_config_error_with_the_path(self, target: Path, kind: str) -> None:
        valid = loadableSnapshot().model_dump_json(indent=2)
        assert json.loads(valid)  # the starting point is a valid document
        target.write_bytes(corrupt(kind, valid))

        with pytest.raises(ConfigError) as caught:
            repositoryAt(target).load()

        assert str(target) in caught.value.message
        assert str(target) in str(caught.value)
        assert caught.value.component == COMPONENT or str(target) in caught.value.component

    @pytest.mark.parametrize("kind", CORRUPTIONS)
    def test_the_file_is_left_as_it_was(self, target: Path, kind: str) -> None:
        # A failed load never repairs, truncates or removes what it could not read.
        damaged = corrupt(kind, loadableSnapshot().model_dump_json(indent=2))
        target.write_bytes(damaged)

        with pytest.raises(ConfigError):
            repositoryAt(target).load()

        assert target.read_bytes() == damaged

    def test_a_missing_file_says_so(self, tmp_path: Path) -> None:
        missing = tmp_path / "absent.json"

        with pytest.raises(ConfigError) as caught:
            repositoryAt(missing).load()

        assert str(missing) in caught.value.message
        assert "does not exist" in caught.value.message
        assert caught.value.suggestion is not None
        assert not missing.exists()  # a load never creates the file

    def test_a_directory_in_place_of_the_file_is_refused_with_its_path(
        self, tmp_path: Path
    ) -> None:
        directory = tmp_path / "study.json"
        directory.mkdir()

        with pytest.raises(ConfigError) as caught:
            repositoryAt(directory).load()

        assert str(directory) in caught.value.message
        assert "Is a directory" in caught.value.message

    def test_a_file_that_is_not_utf_8_is_named_as_such(self, target: Path) -> None:
        target.write_bytes(corrupt("invalid utf-8", "{}"))

        with pytest.raises(ConfigError, match="not UTF-8 text") as caught:
            repositoryAt(target).load()

        assert isinstance(caught.value.__cause__, UnicodeDecodeError)

    def test_a_truncated_file_gives_the_line_and_column_of_the_break(
        self, target: Path
    ) -> None:
        text = loadableSnapshot().model_dump_json(indent=2)
        target.write_text(text[: len(text) // 2], encoding="utf-8")

        with pytest.raises(ConfigError, match=r"line \d+, column \d+") as caught:
            repositoryAt(target).load()

        assert "not valid JSON" in caught.value.message

    def test_a_duplicate_key_names_the_key(self, target: Path) -> None:
        target.write_text(
            loadableSnapshot()
            .model_dump_json()
            .replace('"ask_count":6', '"ask_count":6,"ask_count":9'),
            encoding="utf-8",
        )

        with pytest.raises(ConfigError, match="'ask_count' is written twice"):
            repositoryAt(target).load()

    def test_a_file_that_is_not_a_snapshot_names_the_field(self, target: Path) -> None:
        document = json.loads(loadableSnapshot().model_dump_json())
        document["trials"][3]["state"] = "finished"
        target.write_text(json.dumps(document), encoding="utf-8")

        with pytest.raises(ConfigError) as caught:
            repositoryAt(target).load()

        assert str(target) in caught.value.message
        assert caught.value.field_path is not None
        assert caught.value.field_path.startswith("trials[3]")

    def test_an_error_is_never_a_bare_exception_of_the_standard_library(
        self, target: Path
    ) -> None:
        # Whatever is wrong with the file, a caller that catches `ConfigError` catches it.
        for kind in CORRUPTIONS:
            target.write_bytes(corrupt(kind, loadableSnapshot().model_dump_json(indent=2)))
            try:
                repositoryAt(target).load()
            except ConfigError:
                continue
            pytest.fail(f"a file that is {kind} was loaded")


class TestLoadingRunsNoCode:
    def test_a_file_whose_text_looks_like_code_is_data(
        self, tmp_path: Path, target: Path
    ) -> None:
        marker = tmp_path / "pwned"
        payload = f"__import__('pathlib').Path({str(marker)!r}).write_text('x')"
        target.write_text(
            loadableSnapshot(name=payload).model_dump_json(indent=2), encoding="utf-8"
        )

        loaded = repositoryAt(target).load()

        assert loaded.name == payload
        assert not marker.exists()

    def test_a_pickle_in_the_place_of_the_file_is_refused_and_not_run(
        self, tmp_path: Path, target: Path
    ) -> None:
        import pickle

        marker = tmp_path / "pwned"

        class Boom:
            def __reduce__(self) -> tuple[Any, ...]:
                return (marker.write_text, ("x",))

        target.write_bytes(pickle.dumps(Boom()))

        with pytest.raises(ConfigError, match=r"Cannot read"):
            repositoryAt(target).load()

        assert not marker.exists()


class TestAFailedSaveLeavesTheOldFile:
    def seeded(self, target: Path) -> bytes:
        repositoryAt(target).save(loadableSnapshot(name="old"))
        return target.read_bytes()

    def test_a_number_that_is_not_finite_is_refused_before_the_file_is_touched(
        self, tmp_path: Path, target: Path
    ) -> None:
        old = self.seeded(target)
        snapshot = loadableSnapshot(name="new")
        snapshot.goal["objectives"][0]["weight"] = math.nan  # type: ignore[index]

        with pytest.raises(ConfigError) as caught:
            repositoryAt(target).save(snapshot)

        assert str(target) in caught.value.message
        assert caught.value.field_path == "goal.objectives[0].weight"
        assert target.read_bytes() == old
        assert listing(tmp_path) == ["study.json"]

    def test_a_failure_while_writing_leaves_the_old_file_and_no_stray_file(
        self, tmp_path: Path, target: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        old = self.seeded(target)

        def diskFull(descriptor: int) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(os, "fsync", diskFull)

        with pytest.raises(ConfigError) as caught:
            repositoryAt(target).save(loadableSnapshot(name="new"))

        assert str(target) in caught.value.message
        assert "No space left on device" in caught.value.message
        assert isinstance(caught.value.__cause__, OSError)
        assert target.read_bytes() == old
        assert listing(tmp_path) == ["study.json"]

    def test_a_failure_to_replace_the_file_leaves_the_old_file_and_no_stray_file(
        self, tmp_path: Path, target: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        old = self.seeded(target)

        def refused(source: object, destination: object) -> None:
            raise PermissionError(errno.EACCES, "Permission denied")

        monkeypatch.setattr(os, "replace", refused)

        with pytest.raises(ConfigError, match="Permission denied") as caught:
            repositoryAt(target).save(loadableSnapshot(name="new"))

        assert str(target) in caught.value.message
        assert target.read_bytes() == old
        assert listing(tmp_path) == ["study.json"]

    def test_an_interruption_leaves_the_old_file_and_no_stray_file(
        self, tmp_path: Path, target: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Ctrl-C arrives between the writing of the new file and its move over the old one.
        old = self.seeded(target)

        def interrupted(source: object, destination: object) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(os, "replace", interrupted)

        with pytest.raises(KeyboardInterrupt):
            repositoryAt(target).save(loadableSnapshot(name="new"))

        assert target.read_bytes() == old
        assert listing(tmp_path) == ["study.json"]

    def test_a_failed_first_save_creates_nothing(
        self, tmp_path: Path, target: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def diskFull(descriptor: int) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(os, "fsync", diskFull)

        with pytest.raises(ConfigError):
            repositoryAt(target).save(loadableSnapshot())

        assert listing(tmp_path) == []

    def test_the_old_file_is_whole_while_the_new_one_is_written_and_moved_in_one_step(
        self, tmp_path: Path, target: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # What a reader that looks at the file at the worst moment sees: after the new text
        # is complete and before the move, the target is still the old file, whole.
        old = self.seeded(target)
        real = os.replace
        calls: list[str] = []
        seen: dict[str, Any] = {}

        def spy(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> None:
            calls.append("replace")
            seen["target"] = Path(destination).read_bytes()
            seen["source"] = Path(source)
            seen["new"] = Path(source).read_bytes()
            real(source, destination)

        realSync = os.fsync

        def sync(descriptor: int) -> None:
            calls.append("fsync")
            realSync(descriptor)

        monkeypatch.setattr(os, "replace", spy)
        monkeypatch.setattr(os, "fsync", sync)

        repositoryAt(target).save(loadableSnapshot(name="new"))

        assert calls == ["fsync", "replace"]  # the text is on disk before it is moved in
        assert seen["target"] == old
        assert json.loads(seen["new"])["name"] == "new"
        assert seen["source"].parent == target.parent  # the same directory: the move is atomic
        assert seen["source"].name.startswith(".study.json.")
        assert seen["source"] != target
        assert json.loads(target.read_text(encoding="utf-8"))["name"] == "new"

    def test_two_saves_never_share_a_temporary_file(
        self, target: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = os.replace
        names: list[str] = []

        def spy(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> None:
            names.append(Path(source).name)
            real(source, destination)

        monkeypatch.setattr(os, "replace", spy)

        repositoryAt(target).save(loadableSnapshot())
        repositoryAt(target).save(loadableSnapshot())

        assert len(names) == 2 and names[0] != names[1]

    def test_a_file_that_is_already_there_under_the_temporary_name_is_not_touched(
        self, tmp_path: Path, target: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The name has a random part, so this does not happen. If it did, the save must fail
        # and leave the other file alone, and must not remove a file that it did not make.
        old = self.seeded(target)
        monkeypatch.setattr(
            "planexs.persistence.JsonRepository.uuid.uuid4",
            lambda: uuid.UUID(int=1),
        )
        occupied = tmp_path / f".study.json.{uuid.UUID(int=1).hex}.tmp"
        occupied.write_text("someone else's file", encoding="utf-8")

        with pytest.raises(ConfigError, match="File exists"):
            repositoryAt(target).save(loadableSnapshot(name="new"))

        assert occupied.read_text(encoding="utf-8") == "someone else's file"
        assert target.read_bytes() == old


class TestWhereTheFileIs:
    def test_a_directory_that_does_not_exist_is_an_error_and_is_not_created(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "missing" / "study.json"

        with pytest.raises(ConfigError) as caught:
            repositoryAt(target).save(loadableSnapshot())

        assert str(target) in caught.value.message
        assert caught.value.suggestion is not None
        assert str(tmp_path / "missing") in caught.value.suggestion
        assert not (tmp_path / "missing").exists()

    def test_a_directory_in_place_of_the_file_is_an_error_and_is_left_alone(
        self, tmp_path: Path
    ) -> None:
        directory = tmp_path / "study.json"
        directory.mkdir()

        with pytest.raises(ConfigError, match="Cannot write") as caught:
            repositoryAt(directory).save(loadableSnapshot())

        assert str(directory) in caught.value.message
        assert directory.is_dir() and listing(directory) == []
        assert listing(tmp_path) == ["study.json"]

    def test_a_symbolic_link_stays_a_link_and_the_file_it_points_to_is_replaced(
        self, tmp_path: Path
    ) -> None:
        real = tmp_path / "data" / "study.json"
        real.parent.mkdir()
        link = tmp_path / "link.json"
        link.symlink_to(real)

        repositoryAt(link).save(loadableSnapshot(name="through the link"))

        assert link.is_symlink() and link.resolve() == real
        assert json.loads(real.read_text(encoding="utf-8"))["name"] == "through the link"
        assert repositoryAt(link).load().name == "through the link"
        assert listing(real.parent) == ["study.json"]


class TestPermissions:
    def test_a_new_file_has_the_permissions_that_any_new_file_has(
        self, tmp_path: Path, target: Path
    ) -> None:
        reference = tmp_path / "reference.txt"
        reference.write_text("x", encoding="utf-8")

        repositoryAt(target).save(loadableSnapshot())

        assert stat.S_IMODE(target.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)

    @pytest.mark.parametrize("mode", [0o600, 0o640, 0o664])
    def test_a_file_that_is_replaced_keeps_its_permissions(
        self, target: Path, mode: int
    ) -> None:
        repositoryAt(target).save(loadableSnapshot())
        target.chmod(mode)

        repositoryAt(target).save(loadableSnapshot(name="second"))

        assert stat.S_IMODE(target.stat().st_mode) == mode


class TestTheConfiguration:
    def test_the_registered_name_is_the_default_of_type(self) -> None:
        assert JsonRepositoryConfig(path="x.json").type == "json_v1"

    def test_the_path_is_required(self) -> None:
        with pytest.raises(ValidationError, match="path"):
            JsonRepositoryConfig()  # type: ignore[call-arg]

    @pytest.mark.parametrize("bad", ["", None, 3, ["a.json"]])
    def test_the_path_is_a_non_empty_text(self, bad: object) -> None:
        with pytest.raises(ValidationError, match="path"):
            JsonRepositoryConfig(path=bad)  # type: ignore[arg-type]

    def test_an_unknown_field_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="directory"):
            JsonRepositoryConfig(path="x.json", directory="d")  # type: ignore[call-arg]

    def test_another_registered_name_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="type"):
            JsonRepositoryConfig(type="memory_v1", path="x.json")  # type: ignore[arg-type]

    def test_a_mapping_resolves_to_this_repository_and_is_resolved_in_full(self) -> None:
        resolved = resolveComponent(
            repositoryRegistry(), {"type": "json_v1", "path": "runs/study.json"}
        )

        assert resolved.entry.name == "json_v1"
        assert toResolvedConfig(resolved.config) == {
            "type": "json_v1",
            "path": "runs/study.json",
        }

    def test_a_mapping_without_a_path_is_an_error_that_names_the_field(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveComponent(repositoryRegistry(), {"type": "json_v1"})

        assert caught.value.field_path == "path"
        assert "repository 'json_v1'" in caught.value.message

    def test_the_builder_makes_a_json_repository_and_touches_no_file(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "later.json"
        resolved = resolveComponent(
            repositoryRegistry(), {"type": "json_v1", "path": str(target)}
        )

        repository = resolved.entry.builder(resolved.config)

        assert isinstance(repository, JsonRepository)
        assert repository.location == f"snapshot file {str(target)!r}"
        assert listing(tmp_path) == []
