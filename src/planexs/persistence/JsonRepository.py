"""A repository that keeps the snapshot in one JSON file."""

from __future__ import annotations

import contextlib
import os
import shutil
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from planexs.core.ConfigError import ConfigError
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.dumpDocument import dumpDocument
from planexs.persistence.JsonRepositoryConfig import JsonRepositoryConfig
from planexs.persistence.parseDocument import parseDocument
from planexs.persistence.registerRepository import registerRepository

_COMPONENT = "repository 'json_v1'"


@registerRepository(
    "json_v1",
    config=JsonRepositoryConfig,
    description="One pretty-printed UTF-8 JSON file, replaced atomically on each save.",
)
class JsonRepository(AbstractRepository[JsonRepositoryConfig]):
    """Keeps the snapshot in one human-inspectable file (specification 5.11, FR11).

    **The file.** It is UTF-8 JSON, indented by two spaces, with the keys in the order of the
    document and a newline at the end, written byte for byte the same on every platform. A
    person can read it, compare two of them with a diff and edit it.

    **Writing.** The text is made first, so a document that cannot be written as JSON (a
    number that is not finite) is refused before the file is touched. It is written to a new
    file next to the target, flushed to disk, and then moved over the target in one step, so
    a save that fails or is interrupted leaves the previous file intact and never a half of
    one. The file keeps the permissions of the file it replaces, and is made as any new file
    is made when there is none. If the path is a symbolic link, the file it points to is
    replaced and the link stays. The directory of the file must exist: it is not created.

    **Reading.** The file is read as UTF-8 and parsed as plain data (`parseDocument`), so
    reading it runs no code. A file that is missing, unreadable, not valid JSON, not an object,
    or not a valid snapshot raises `ConfigError` with the path of the file.
    """

    @property
    def location(self) -> str:
        """What the medium is, written for a message: the file and its path."""
        return f"snapshot file {self.config.path!r}"

    def writeDocument(self, document: Mapping[str, Any]) -> None:
        """Writes the document to the file, replacing what it held, whole or not at all.

        Args:
            document: The JSON form of a snapshot.

        Raises:
            ConfigError: if the document holds a number that JSON cannot hold, or the file
                cannot be written (no such directory, no permission, a disk that is full, a
                directory in place of the file). The file is then as it was before.
        """
        text = dumpDocument(document, where=self.location, component=_COMPONENT)
        target = Path(self.config.path).resolve()
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        created = False
        try:
            # Mode "x" creates the file and fails if it exists, so a save never writes into a
            # file that it did not make. The new file gets the permissions that any new file
            # gets. `newline="\n"` writes the text as it is, on every platform.
            with open(temporary, "x", encoding="utf-8", newline="\n") as handle:
                created = True
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            if target.exists():
                shutil.copymode(target, temporary)
            os.replace(temporary, target)
        except OSError as error:
            raise ConfigError(
                f"Cannot write {self.location}: {error.strerror or error}.",
                component=_COMPONENT,
                suggestion=(
                    f"create the directory {str(target.parent)!r} first"
                    if isinstance(error, FileNotFoundError)
                    else None
                ),
            ) from error
        finally:
            # After a successful move the temporary name is gone and this does nothing. After
            # a failure, or an interruption such as Ctrl-C, it leaves no stray file behind. A
            # file that was already there under that name is not this save's to remove.
            if created:
                with contextlib.suppress(OSError):
                    temporary.unlink(missing_ok=True)

    def readDocument(self) -> dict[str, Any]:
        """Reads the file and parses it.

        Returns:
            The JSON form of the snapshot that the file holds.

        Raises:
            ConfigError: if the file does not exist or cannot be read, is not UTF-8 text, is
                not valid JSON, repeats a key, or does not hold an object. The message names
                the path.
        """
        try:
            text = Path(self.config.path).read_text(encoding="utf-8")
        except FileNotFoundError as error:
            raise ConfigError(
                f"Cannot read {self.location}: the file does not exist.",
                component=_COMPONENT,
                suggestion="check the path, and that a snapshot was saved there",
            ) from error
        except UnicodeDecodeError as error:
            raise ConfigError(
                f"Cannot read {self.location}: it is not UTF-8 text ({error.reason}).",
                component=_COMPONENT,
                suggestion="a snapshot is a JSON file; this may be another kind of file",
            ) from error
        except OSError as error:
            raise ConfigError(
                f"Cannot read {self.location}: {error.strerror or error}.",
                component=_COMPONENT,
            ) from error
        return parseDocument(text, where=self.location, component=_COMPONENT)
