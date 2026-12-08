"""The contract of the `repository` kind of components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, Generic, Self, TypeVar

from pydantic import ValidationError

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.configErrors import toConfigError
from planexs.persistence.checkEnvironment import checkEnvironment
from planexs.persistence.checkManifest import checkManifest
from planexs.persistence.defaultMigrations import defaultMigrations
from planexs.persistence.LoadedSnapshot import LoadedSnapshot
from planexs.persistence.Snapshot import Snapshot

ConfigT = TypeVar("ConfigT", bound=ComponentConfig)


class AbstractRepository(ABC, Generic[ConfigT]):
    """A storage medium for one snapshot document (specification 5.11, 6; ADR-0014 decision 9).

    A repository saves a `Snapshot` and loads it back, and knows nothing of what is inside:
    the components that the document names, and the state that they exported, are the study's
    business. Which medium is used is a choice of configuration (specification 3.3), so a
    concrete repository is a subclass of this class, registered under a permanent name with
    `registerRepository`, together with the configuration schema that holds its settings (a
    file path, for a file). The medium holds one document: saving again replaces it.

    What every repository guarantees, and a plugin's must too:

    - **Data only.** Loading reads data and executes no code from the medium (specification
      5.11): no pickle, no `eval`, no class looked up by a path in the document.
    - **A save is whole or it is nothing.** A save that fails, or is interrupted, leaves the
      document that was stored before it intact.
    - **Fidelity.** What is loaded is the snapshot that was saved: it holds the same
      document, so saving it again stores the same data, and nothing is lost or changed on
      the way (an integer of any size is exact).
    - **A clear error.** A medium that cannot be read or written, or whose document is not a
      valid snapshot, raises `ConfigError` with a message that names the medium (for a file,
      its path). A document that names a component that is not registered raises
      `RegistryError` that names the component and, when known, its plugin.

    A subclass provides three things: `location`, which names the medium for messages, and
    the two plain-data steps `writeDocument` and `readDocument`. They deal in the JSON form of
    the document (a mapping of plain values) and not in the `Snapshot` model, because a
    document has to be read as plain data first: whatever must happen to it before it is
    validated as a `Snapshot` (the check of the manifest, the migrations of an older format)
    works on that data, and happens once, here, for every repository. `save`, `load` and
    `loadWithReport` are the entry points, and they are not overridden: they convert between
    the model and the plain data, and check the document, in the same way for every medium.

    The registry entry's builder is `fromConfig`, as for every kind that makes an object from
    a validated configuration.

    Args:
        config: The validated configuration of the repository, an instance of the schema it is
            registered with.

    Attributes:
        config: The configuration the repository was made with. It is a read-only attribute.
    """

    def __init__(self, config: ConfigT) -> None:
        """Keeps the validated configuration."""
        self._config = config

    @property
    def config(self) -> ConfigT:
        """The configuration this repository was made with (a stored value: cheap)."""
        return self._config

    @classmethod
    def fromConfig(cls, config: ConfigT) -> Self:
        """The builder of a registered repository: makes the repository object that a
        validated configuration describes.

        This is what the registry entry stores as its builder, so
        `resolveComponent(registry, {...})` followed by `entry.builder(config)` gives the
        repository. Making it touches nothing: the medium is first used by `save` or `load`.

        Args:
            config: The configuration, an instance of the schema that the repository is
                registered with.

        Returns:
            The repository, an instance of the class this is called on.
        """
        return cls(config)

    @property
    @abstractmethod
    def location(self) -> str:
        """What the medium is, written for a message: for a file, `snapshot file 'x.json'`."""

    @abstractmethod
    def writeDocument(self, document: Mapping[str, Any]) -> None:
        """Stores the document, replacing the one that is stored, whole or not at all.

        Args:
            document: The JSON form of a snapshot: mappings with text keys, lists, text,
                numbers, booleans and `None`.

        Raises:
            ConfigError: if the medium cannot be written, or the document holds something that
                the medium cannot store. The stored document is then unchanged.
        """

    @abstractmethod
    def readDocument(self) -> dict[str, Any]:
        """The stored document, as plain data, parsed and not yet validated.

        Returns:
            The JSON form of a snapshot, as it was stored.

        Raises:
            ConfigError: if nothing is stored, the medium cannot be read, or what it holds is
                not a JSON object.
        """

    def save(self, snapshot: Snapshot) -> None:
        """Saves the snapshot, replacing the document that is stored.

        Args:
            snapshot: The document to store.

        Raises:
            ConfigError: if the medium cannot be written, or the snapshot holds a number that
                JSON cannot hold. The stored document is then unchanged.
        """
        self.writeDocument(snapshot.model_dump(mode="json"))

    def load(self) -> Snapshot:
        """Loads the stored snapshot.

        It is `loadWithReport` without the report: a difference of environment is logged at
        `WARNING` all the same.

        Returns:
            The snapshot that was saved: the same document, read back.

        Raises:
            ConfigError: if nothing is stored, the medium cannot be read, or the document is
                not a valid snapshot (an unknown or missing field, a wrong type, a version
                that this planexs does not read). The message gives the path of each
                offending field.
            RegistryError: if the document names a component that is not registered here
                (specification 5.11). The message lists every such component, each with its
                plugin when known.
        """
        return self.loadWithReport().snapshot

    def loadWithReport(self) -> LoadedSnapshot:
        """Loads the stored snapshot, and says how the environment differs from the one that
        created it.

        The document is read as plain data, and then, in this order: it is brought to the
        current format version if it is older (the migrations, in memory: the stored document
        is not rewritten), its manifest is checked against the registries (`checkManifest`, so
        that every missing component is reported together, before anything is built), it is
        validated as a `Snapshot`, and the versions of the libraries and the plugins it was
        created with are compared with the installed ones (`checkEnvironment`). A difference of
        version is logged at `WARNING` and returned, and never stops the load. The migrations
        come first because they may change the layout that the later steps read, and because a
        document of a newer format is better refused for its version than reported for a
        manifest that this release cannot read.

        Returns:
            The snapshot, and the differences of environment, as data.

        Raises:
            ConfigError: if nothing is stored, the medium cannot be read, or the document is
                not a valid snapshot. The message gives the path of each offending field. A
                document of a newer format version than this planexs reads, or of one that is
                not migrated any more, is refused with both versions named.
            RegistryError: if the document names a component that is not registered here. The
                message lists every such component, each with its plugin when known.
        """
        document = defaultMigrations().migrate(self.readDocument(), where=self.location)
        checkManifest(document, where=self.location)
        try:
            snapshot = Snapshot.model_validate(document)
        except ValidationError as error:
            raise toConfigError(error, label=self.location, schema=Snapshot) from error
        return LoadedSnapshot(
            snapshot=snapshot, environment_differences=checkEnvironment(snapshot)
        )
