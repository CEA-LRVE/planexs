"""The version of the layout of a snapshot document that this release writes and reads."""

#: The `format_version` of every document that this release of planexs saves, and the newest
#: one that it loads (ADR-0014 decision 7). The first value was 1.
#:
#: A change to the structure of the document, or to the serialized form of a stored domain
#: object, raises this number by one and ships, in the same change, with the migration from
#: the version before (`MigrationRegistry`). A test fails if a version has no migration, so the
#: two cannot drift apart. `Snapshot` accepts no other value: what the model describes is the
#: layout of this version.
CURRENT_FORMAT_VERSION = 1
