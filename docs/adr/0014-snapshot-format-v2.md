# ADR-0014: Snapshot format v2

**Status:** Accepted
**Date:** 2026-12-06
**Deciders:** project owner
**Supersedes:** ADR-0004

## Context

[ADR-0009](./0009-study-policy-and-component-architecture.md) takes persistence away from Ax,
and the roadmap (Phase 8) replaces the 0.1.0 snapshot by the document of specification 5.11.
Four earlier records each left a point to this one:

- [ADR-0011](./0011-policy-values-resolved-configuration-and-seeds.md) says that the snapshot
  holds the resolved configuration, the study seed (with the entropy drawn when none was
  given), the library versions and the ask counter.
- [ADR-0012](./0012-outcomes-trials-and-observations.md) says that outcomes and trials are
  stored as dictionaries with a `type` key for kinds, and that a later change of their
  serialized form is a change of the snapshot format and ships with a migration.
- [ADR-0013](./0013-goals-policies-and-recipes.md) says that the resolved policy is stored and
  never the recipe, and leaves open whether the snapshot also keeps the name of the recipe, as
  information only.
- [ADR-0010](./0010-registries-capability-tags-and-stable-names.md) says that a snapshot loads
  by name only, and that a missing component is an error that names the plugin when it is
  known.

Version 0.1.0 shows what the document must stop being. `LegacyStudySnapshot` holds the name,
the search space, the objective, the trials, the reproducibility record, and two fields that
make the rest depend on Ax: `backend_state` and `backend_kind`. `backend_state` is the JSON
that Ax's `Client.save_to_json_file` writes. `Client` has a file API and no in-memory one, so
`AxBackend.exportState` writes it to a temporary directory and reads it back. This is the
"Phase 1 implementation note" that [ADR-0004](./0004-json-persistence-format.md) kept in a
stub and never folded into a record. Three things follow from it:

- **Only an Ax-backed study can be saved,** and the file is as stable as Ax's own format. A
  study driven by random search, by a plugin's policy or by any composed policy has nowhere to
  put its state.
- **The document does not hold what a study is.** It has no goal, no resolved policy, no
  analyses, no stopping criteria and no ask counter. `load()` rebuilds the strategy with its
  defaults and resets the counter to 0 (ADR-0011), so a reloaded study can differ from the one
  that was saved.
- **Nothing says which layout a file has.** There is no format version, so a reader cannot
  tell an old file from a new one, and a change of the layout cannot be migrated.

ADR-0004 is a stub marked "to write in full" since 2026-09-23. Its seed context and its Phase 1
note describe exactly the design that ADR-0009 retires. Specification 11 says that a changed
decision is a new ADR that supersedes the old one, that the old one's status line says so, and
that its text is not edited. This ADR is that new record.

The specification fixes most of what the document must do (5.11, 8, 10.11; FR11 and FR12): one
human-inspectable JSON document; a given list of contents; a study rebuilt from the document
alone, which makes the same next suggestions as the uninterrupted one; a missing component
that is named, with its plugin when known; a library-version mismatch that is reported;
loading that executes no code; migrations; a repository that is a registered component. And
specification 5.1 lets `persistence` depend on `core` and `domain` only, which is why the
document holds configuration as plain JSON-compatible data and does not import `config`.

It leaves open what this record has to settle so that roadmap tasks P8-02 to P8-08 can start:
the exact fields and their meaning, what the format version counts, the shape of the manifest,
where the state of a component is filed, what is deliberately not stored, and how the medium
is kept apart from the document.

## Decision

1. **One document, one JSON object.** A study is saved as a single JSON object with the fields
   of the table below. Field names are snake_case, the order is the order of the table, and an
   unknown field is an error (specification 10.8). The table is the reference for P8-02: the
   `Snapshot` model has these fields and no others.

| Field | Content | Rule |
|---|---|---|
| `format_version` | A positive integer | Mandatory. Its first value is 1 (item 7) |
| `name` | The name the caller gave the study, or `null` | A study has a name only when the caller chooses one: a default name would be a policy value with no meaning |
| `problem` | The search space and the outcomes, each parameter, constraint and outcome with its `type` | The serialization of the domain objects, on natural values (specification 5.3). It round-trips exactly |
| `goal` | The resolved configuration of the goal | `type` and every field written out (item 2) |
| `policy` | The resolved configuration of the policy | `type`, every field and every nested component written out (item 2) |
| `analyses` | A list of resolved analysis configurations | When the caller names none, the defaults of the goal, materialized when the study is built (item 2) |
| `stopping` | A list of resolved stopping-criterion configurations | Empty when none is configured |
| `runtime` | The resolved runtime settings | Precision, device and determinism (ADR-0011) |
| `parameterization_check` | The resolved tolerances of the parameterization check | A policy value of the study, not of a component |
| `recipe_position` | An integer, or `null` | Information only (item 2) |
| `trials` | Every trial in every state, in order of id | Item 3 |
| `history_version` | A non-negative integer | Item 3 |
| `ask_count` | A non-negative integer | The number of asks made so far (item 3) |
| `component_states` | An object from component path to JSON state | Item 6 |
| `reproducibility` | The record of item 4 | Written when the study is built |
| `manifest` | A list of the components in use | Item 5 |

2. **The configuration is stored resolved, and is never resolved again on load.** `goal`,
   `policy`, `analyses`, `stopping`, `runtime` and `parameterization_check` hold every default
   and every nested `type` written out, as ADR-0011 decides. Loading validates them against
   the schemas of the installed version and rebuilds the study from them. It does not run a
   recipe, it does not ask the goal for its default analyses and it does not apply a default
   of the installed version to a field that the document holds. When the caller names no
   analyses, the study resolves the default analyses of its goal when it is built and stores
   the result, so that a later release that changes those defaults cannot change an old study
   (specification 3.4).
   - `recipe_position` answers the question left open by ADR-0013. It is the position of the
     recipe that produced the policy among the recipes of the goal, counted from 0, or `null`
     when the caller gave the policy. It is kept as information, so that `describe()` can still
     say how the policy was chosen after a reload, and it is read against the `planexs_version`
     of the reproducibility record, because a later release may reorder the recipes. It is
     never used to build anything.
   - A field added to the schema of a registered component after a document was written takes
     a default that reproduces the old behaviour. If no such default exists, the component gets
     a new name (specification 3.7, ADR-0010). The format version therefore does not track the
     schemas of components, only the structure of the document and the serialized form of the
     domain objects.
3. **The history is stored whole, and is checked when it is loaded.** `trials` holds every
   trial in every state, as `id`, `parameters`, `state`, `observation` (`values` and
   `noise_std`, or `null`), `metadata` and `reason`. The ids are exactly 0, 1, 2, ... in order,
   because the history uses an id as the position of its trial, so a document in which they
   are not is refused. The next id is the number of trials and is not stored. Each trial is
   validated by the domain, which rejects a completed trial without an observation, a failed
   one without a reason and any move that ADR-0012 does not allow. Two counters are stored
   because they cannot be derived from the trials:
   - `history_version` is what a policy and the surrogate cache see. It grows by one when a
     trial is added and by one when a trial leaves the pending state, so a trial that was
     asked and then told counts twice and one that was attached counts once, and the trials
     alone cannot say which was which. A document is valid only if the version is at least the
     number of trials and at most that number plus the number of trials that are not pending.
   - `ask_count` is the number of asks so far. Every random stream is keyed by the ask index
     and the component path (specification 5.11, ADR-0011), so restoring the counter is what
     keeps a reloaded study on the streams of an uninterrupted one. It is also what 0.1.0's
     `load()` got wrong.
4. **The reproducibility record says where the study came from, and is written once.** It
   holds `seed_entropy`, the entropy of the study's `RngTree`: the integer from which every
   stream can be rebuilt, which is the seed the caller gave or, when none was given, the
   entropy drawn from the operating system. It also holds `random_seed` (the seed the caller
   gave, or `null` when none was given: information only, and equal to `seed_entropy` when it
   is not `null`), `library_versions` (the installed version of each tracked package, or
   `"not installed"`), `planexs_version` and `created_at` (a UTC timestamp in ISO 8601). The
   study captures the record when it is built and carries it unchanged through every save and
   load, so it describes the environment that created the study and not the last one that
   saved it. Loading compares it with the installed versions, logs a `WARNING` for each
   difference and returns the differences as data (P8-04). A difference is reported and never
   fatal.
5. **The manifest lists the components in use, so that a missing one can be named.** It holds
   one entry for each distinct pair of kind and name that the problem, the goal and the
   configurations use, including the types of parameters, constraints and outcome kinds:
   `{"kind": ..., "name": ..., "plugin": ...}`. `plugin` is `null` for a component of planexs
   and, for a component that a plugin registered, an object with the `distribution` and its
   `version`, each `null` when it is not known. The manifest is derived when the study is
   saved. It is not used to build anything, since the configurations do that. Its purpose is
   the error: a configuration that names an unknown component fails validation with the list of
   the registered names, but only the saving environment knows which package provided it.
   Loading checks the manifest against the registries first and reports every missing
   component together, with the plugin and the version that provided it when they are known
   (specification 5.11). The manifest names plugins for the message and is never used to import
   one: loading a document executes no code from it (item 9).
6. **A component's own state is filed under its path.** `component_states` maps the dotted
   path of a component, the same path that keys its random stream (`policy`,
   `policy.surrogate`), to a JSON-compatible value that the component exported. Only a
   component that exports a state appears, so a component without one stores nothing. On load
   each value is given back to the component through its own import operation, which validates
   it. A path that names no component of the rebuilt study is an error that names the path,
   because dropping a state silently would break reproducibility. This replaces `backend_state`
   and `backend_kind`: the client state of the Ax adapter goes under the path of the policy
   (P10-07).
7. **The format is versioned and migrated.** `format_version` starts at 1. The "v2" of the title
   names the second design of the snapshot, after the unversioned one of 0.1.0, and is not the
   value of the field. A change to the structure of the document, or to the serialized form of
   a stored domain object (ADR-0012), raises the version by one and ships with a migration from
   N to N+1. Migrations are applied in sequence to the document as plain data before it is
   validated (P8-05). Loading never rewrites the file, and saving always writes the current
   version. A document with a newer version than the code is refused, and the error names both
   versions. A document with no `format_version` is refused. When it carries the keys of a 0.1.0
   snapshot (`search_space`, `backend_state`), the error says so, says that 0.1.0 documents
   are not read (D-2 proposes no compatibility shim), and tells the caller to build a new study
   and `attach` the observations (FR3).
8. **What is not stored.** A fitted surrogate and the tensors built from the trials are
   caches, derived from the history, the resolved configuration and the seed. The first ask
   after a load refits, with an empty cache, and gives the same fit up to the hardware
   nondeterminism that specification 5.11 documents. The registries and the code of the
   components are not stored: the document holds names, never a class path. The evaluations
   behind pending trials belong to the caller. A pending trial is stored as pending, and a
   study loaded from the document accepts `tell`, `fail` and `abandon` for it.
9. **The medium is a repository, and the document is data.** A repository (P8-03) saves and
   loads the document and knows nothing of what is inside it. `json_v1` writes one UTF-8,
   pretty-printed JSON file. It refuses non-finite numbers when it writes, so that an invalid
   value fails at the save and the file is always valid JSON (specification 8). It writes to a
   temporary file in the same directory and moves it over the target, so an interrupted save
   leaves the previous file intact. When it reads, it refuses duplicate keys, as the loader of
   configuration files does (P1-11), because a duplicate would silently drop data. A corrupted
   or invalid file raises `ConfigError` with its path. `memory_v1` keeps the document in
   memory, for tests. Loading uses a JSON parser and schema validation and nothing else: there
   is no pickle, no `eval` and no class lookup by path. A name in the document can only select
   among components that are already registered, and importing a plugin is an explicit act of
   the caller (`loadPlugins`).

## Options considered

| Option | Description | Trade-off |
|---|---|---|
| Keep wrapping Ax's state | Continue the 0.1.0 design: the document holds planexs' own fields and an opaque `backend_state` written by Ax | Reuses what Ax already serializes, and the format follows Ax. But only an Ax-backed study can be saved, `Client` forces a temporary-file bridge, the format changes whenever Ax's does, and there is still no place for the goal, the resolved policy, the ask counter or the state of any other policy. Ax is an optional adapter (ADR-0009), so the core could not save a study without it. Rejected by ADR-0009 |
| A SQL store | Trials and configuration in tables, written incrementally and queryable | Suits very long studies, concurrent readers and queries over the history. But it needs a schema and its own migrations, it is not one human-inspectable file (FR11), and nothing in the specification needs it yet. Not chosen now: the repository kind (specification 5.11) lets a SQL repository store and load this same document later, so the choice is not closed |
| A pickle of the study object | Serialize the `Study` and everything it holds with `pickle` | The least code. But loading a pickle executes code from the file (specification 8), it breaks when a class moves, it cannot be read or edited by a person, and it cannot be migrated. Rejected: it fails FR12 and the security rule |
| Several files for one study | A configuration file and a trials file, for example JSON Lines so that a trial is appended | Appending a trial is cheap, and the configuration is easy to read. But FR11 asks for a single file, two files can disagree after an interrupted save, and the repository contract (one document in, one document out) would have to change |
| Store only what the caller wrote | The document keeps the configuration as given, and defaults and recipes are applied again on load | Shorter and easier to read. But a later release that changes a default or a recipe changes how an old study behaves, which ADR-0011 and ADR-0013 rule out and specification 3.4 forbids |
| One versioned JSON document with the resolved study, its history, its counters, a manifest and the states of its components (chosen) | The decision above | Meets FR11 and FR12 and the rules of specification 5.11 for every policy, with no dependency on Ax. It makes the document longer and gives planexs a format to migrate |

## Trade-off analysis

The options differ in what they let the document be. Wrapping Ax's state makes it a copy of
somebody else's file with a few fields beside it, which cannot describe a study that Ax does
not run. A pickle is complete and unsafe. Several files and storing only what the caller wrote
each save effort by giving up a property that the specification states as a requirement: one
file, and a study that means what it meant. The chosen document is the only one that stores
everything a reload needs, as data, and it needs no code from the file. It is a plain
projection of objects that already exist (the problem, the goal, the resolved configuration,
the history), so most of it is written by serializers that the earlier phases built.

What it gives up:

- **Size and repetition.** The whole history and the fully resolved configuration are written
  at every save, and the manifest repeats names that the configuration already holds. A save is
  linear in the number of trials, which suits the budgets of specification 8 (up to a few
  thousand trials). A study that outgrows it needs a repository that stores the document in
  pieces. The manifest earns its repetition by being the only place that records the plugin
  that provided a component.
- **JSON only.** Trial metadata and the state of a component must be JSON-compatible, and a
  non-finite number is an error at the save. The seed entropy drawn from the operating system
  has 128 bits, so a reader other than Python's `json` must read integers of arbitrary size.
- **One writer.** Saving rewrites the file and takes no lock, so two processes that save the
  same file overwrite each other. A study is not a service (specification 1.2), and a caller who
  shares one file has to serialize the saves.
- **A format to maintain.** Every change of the structure, or of the serialized form of a
  domain object, needs a migration and a test fixture. The cost is accepted: it is the price
  of FR11 and of the rule that old studies stay loadable.
- **The environment is recorded once.** The reproducibility record describes the environment
  that created the study. A study that is continued in another environment makes later asks
  there, and the format does not say which. A mismatch is a warning and not a stop, because
  the specification wants it reported and an environment change is often harmless.
- **No 0.1.0 documents.** The new loader does not read them (D-2). The error points to a new
  study and `attach`, and a converter, if the owner wants one, is a separate tool that writes
  version 1, so this decision does not depend on the answer to D-2.

## Consequences

- P8-02 adds the `Snapshot` model with the fields of the table, in `persistence/` and importing
  nothing above `domain`. `ReproducibilityMetadata` stays and gains `seed_entropy`; its
  `random_seed` becomes optional. The model checks what item 3 says: the ids, the bounds on
  `history_version`, and that `random_seed`, when it is given, equals `seed_entropy`.
- P8-03 adds the `repository` kind with `json_v1` and `memory_v1`, with the writing and reading
  rules of item 9. P8-04 builds the manifest and the environment check of items 4 and 5, and
  P8-05 the migrations of item 7. P8-06 files the state of a component under its path, as in
  item 6.
- P8-07 adds `Study.save` and `Study.load`. Three things follow for the study. It gains an
  optional `name`, which it does not have yet. It captures the reproducibility record when it
  is built, and a loaded study keeps the record of the document. It stores its default analyses
  resolved when the caller names none, which P7-11 provides. The first ask after a load refits
  the surrogate, with an empty cache.
- P8-08 replays a study to check item 3: the test fails if `ask_count` is not restored.
  `describe()` (P6-15) reads `recipe_position` from the document after a load.
- The list of the table goes beyond the list of specification 5.11 in four places: `runtime`
  and `parameterization_check` (the rule of 3.4 that a study stores its whole resolved
  configuration), `history_version` (what a policy sees, needed for "the same next
  suggestions"), `recipe_position` (information that ADR-0013 left open) and the `null` name.
  They apply the rules of the specification and do not conflict with it. If the owner wants
  section 5.11 to list them, that is an edit of the specification (specification 11), and the
  document does not change.
- The 0.1.0 `LegacyStudySnapshot` and `JsonStudyRepository` stay as they are until the legacy
  path is deleted (P11-01, P11-03). They have no `format_version` and the new loader does not
  read them.
- The format stays small because the pieces that vary are registered components: a new kind of
  parameter, constraint, goal or policy adds a name to the manifest and nothing to the
  structure. A component that needs a place for its own state uses `component_states`, so a
  plugin such as the Ax adapter never needs a field of its own (UC-11, UC-12).
- A change to this ADR's table is a new ADR and a new `format_version` with its migration,
  because the table is what a saved study means.

## Action items

1. [x] Record the decision, set the status line of ADR-0004 to "Superseded by ADR-0014" and
   remove "to write" from its navigation label, and list ADR-0014 in the navigation (P8-01).
2. [x] Snapshot model and the extended reproducibility record (P8-02).
3. [x] Repository kind with `json_v1` and `memory_v1` (P8-03).
4. [x] Manifest and environment check (P8-04), and the migration framework (P8-05).
5. [ ] State of a component in the snapshot (P8-06).
6. [ ] `Study.save` and `Study.load`, with the study name, the reproducibility record captured
   at construction and the resolved default analyses (P8-07, with P7-11).
7. [ ] Replay determinism test (P8-08).
8. [ ] Delete the 0.1.0 snapshot and repository with the legacy path (P11-01, P11-03).
