"""The `persistence` layer: a study saved as one snapshot document (specification 5.11).

A snapshot is the whole state of a study as data: the format version, the problem, the goal,
the resolved configuration, the full trial history, the reproducibility record and the
manifest of the components in use (`Snapshot`, `ReproducibilityMetadata`, `ManifestEntry`,
`PluginOrigin`; ADR-0014). Where it is kept is a choice of configuration, so this layer is
organized around the `repository` kind of components: the contract that every repository
honours (`AbstractRepository`), the registry (`repositoryRegistry`) and the registration
decorator (`registerRepository`). The repositories themselves are the pretty-printed JSON file
of `json_v1` (`JsonRepository`) and the in-memory `memory_v1` (`MemoryRepository`), which is
also the test double.

The rule of this layer: it may import `planexs.core` and `planexs.domain`, and no higher
layer. It does not depend on `config`: a snapshot holds configuration as plain JSON values.

A module that registers a repository must be imported here, one line per module, or the
repository is silently unregistered (specification 5.12, 10.6). Importing the package also
defines the `repository` kind, which `repositoryRegistry` is imported for.

The modules `LegacyStudySnapshot`, `StudyRepository` and `JsonStudyRepository` are the 0.1.0
format and its repository. They are not part of the kind and are not imported here; they go
with the legacy path.
"""

from planexs.persistence import JsonRepository, MemoryRepository, repositoryRegistry

__all__ = ["JsonRepository", "MemoryRepository", "repositoryRegistry"]
