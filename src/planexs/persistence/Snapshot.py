"""The document that stores a study (specification 5.11, ADR-0014)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationInfo,
    field_validator,
    model_validator,
)

from planexs.core.Registry import Registry
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.persistence.formatVersion import CURRENT_FORMAT_VERSION
from planexs.persistence.ManifestEntry import ManifestEntry
from planexs.persistence.ReproducibilityMetadata import ReproducibilityMetadata

#: The settings of one component, as plain JSON: a `type` that names it and every field.
_ComponentSettings = dict[str, JsonValue]


class Snapshot(BaseModel):
    """A study written down as one JSON-compatible document: what it is, what has happened
    to it and where it came from (specification 5.11; ADR-0014, whose table of fields this
    class follows in order).

    A snapshot is data and nothing else. It is built from a study by the study, and it is read
    back into a study by the study, which checks it against the registries that are installed
    (the manifest comes first, so that every missing component is reported together). This
    class knows no study and no registry of components, and it imports nothing above the
    domain, so a process that has no machine-learning library can read, validate and write
    one. Serialization is pydantic's: `model_dump_json` and `model_validate_json` round-trip
    it, and the fields come out in the order below.

    **Every field is required.** A document spells out everything, including what is empty
    (`stopping` is `[]` when no criterion is configured) and what is unknown (`name` and
    `recipe_position` are `null`), so that a field that is missing is a mistake and is
    reported as one, and so that no default of a later release can change what an old document
    means (specification 3.4). An unknown field is an error too (specification 10.8).

    **The configuration is stored resolved.** `goal`, `policy`, `analyses` and `stopping` are
    plain dictionaries, one for each component, each holding its registered `type` and every
    field and every nested component written out. They are plain because the code that
    knows a component's schema is in the configuration layer, which `persistence` does not
    depend on; the study validates them against the schemas of the installed version when it
    loads. `runtime` and `parameterization_check` are the study-wide settings, which live in
    layers that `persistence` may use, so they are typed. Nothing in a snapshot is a recipe: a
    recipe produces the resolved policy once, and the resolved policy is what is stored.

    **The history is stored whole.** `trials` holds every trial in every state, in order of
    id, and the ids are exactly 0, 1, 2, ... because the history uses an id as the position of
    its trial. Each trial is checked by the domain, which rejects a completed trial without an
    observation and a failed one without a reason. The snapshot does not check a trial
    against the problem: whether a parameterization is legal for it is the study's check, and
    a stored observation is not checked against the outcomes a second time. Two counters are
    stored because the trials cannot give them back. `history_version` is what a policy and
    the surrogate cache see: it grows by one when a trial is added and by one when a trial
    leaves the pending state, so a trial that was asked and then told counts twice and one that
    was attached counts once. A document is valid when the version is at least the number of
    trials and at most that number plus the number of trials that are not pending.
    `ask_count` is the number of asks so far, which keys every random stream, so restoring it
    keeps a reloaded study on the streams of an uninterrupted one.

    **What is opaque.** `component_states` maps the dotted path of a component, the one that
    keys its random stream (`policy`, `policy.surrogate`), to the state it exported. A snapshot
    does not interpret a state: it is any JSON value, and the component validates it when it is
    given back. A cache such as a fitted surrogate is never stored.

    A number that JSON cannot hold (not a number, infinity) is refused wherever the snapshot
    holds free-form JSON, because it would be written as `null` and change the study on
    save.

    Attributes:
        format_version: The version of the layout of this document, a positive integer. Its
            first value is 1, and it is always `CURRENT_FORMAT_VERSION`: this model describes
            the layout of that version, so a document of another one is migrated to it when it
            is loaded (`MigrationRegistry`) and is never validated as it is. A change to the
            structure of the document, or to the serialized form of a stored domain object,
            raises it and ships with a migration.
        name: The name the caller gave the study, or `None` when the caller gave none. Not
            blank when it is given.
        problem: The search space and the outcomes.
        goal: The resolved configuration of the goal, with its `type`.
        policy: The resolved configuration of the policy, with its `type` and every nested
            component.
        analyses: The resolved configurations of the analyses, each with its `type`. Empty
            when the study has none.
        stopping: The resolved configurations of the stopping criteria, each with its
            `type`. Empty when none is configured.
        runtime: The resolved runtime settings: precision, device and determinism.
        parameterization_check: The tolerances of the check that a parameterization is legal.
        recipe_position: The position, counted from 0, of the recipe that produced the policy
            among the recipes of the goal, or `None` when the caller gave the policy. It is
            information only and is never used to build anything.
        trials: Every trial, in every state, in order of id.
        history_version: The version of the history, between the number of trials and that
            number plus the number of trials that are not pending.
        ask_count: The number of asks made so far, a non-negative integer.
        component_states: The exported state of each component that has one, by path.
        reproducibility: Where the study came from: seed, versions and creation time.
        manifest: The registered components in use, one entry for each distinct kind and
            name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    format_version: int = Field(strict=True, ge=1)
    name: str | None
    problem: Problem
    goal: _ComponentSettings
    policy: _ComponentSettings
    analyses: tuple[_ComponentSettings, ...]
    stopping: tuple[_ComponentSettings, ...]
    runtime: RuntimeConfig
    parameterization_check: ParameterizationCheckConfig
    recipe_position: int | None = Field(strict=True, ge=0)
    trials: tuple[Trial, ...]
    history_version: int = Field(strict=True, ge=0)
    ask_count: int = Field(strict=True, ge=0)
    component_states: dict[str, JsonValue]
    reproducibility: ReproducibilityMetadata
    manifest: tuple[ManifestEntry, ...]

    @field_validator("format_version")
    @classmethod
    def _isTheCurrentVersion(cls, value: int) -> int:
        """Checks that the version is the one whose layout this model describes.

        Args:
            value: The format version.

        Returns:
            The version, unchanged.

        Raises:
            ValueError: if it is not the current format version. A snapshot of another version
                would be saved as a document that the next load migrates a second time.
        """
        if value != CURRENT_FORMAT_VERSION:
            raise ValueError(
                f"must be {CURRENT_FORMAT_VERSION}, the format version of this release of "
                "planexs; an older document is migrated when it is loaded, and a newer one "
                "is refused"
            )
        return value

    @field_validator("name")
    @classmethod
    def _nameIsNotBlank(cls, value: str | None) -> str | None:
        """Checks that a name, when there is one, says something.

        Args:
            value: The name, or `None`.

        Returns:
            The name, unchanged.

        Raises:
            ValueError: if the name is empty or only white space.
        """
        if value is not None and not value.strip():
            raise ValueError("A blank name is not a name: use null for a study that has none.")
        return value

    @field_validator("goal", "policy", "analyses", "stopping", "component_states")
    @classmethod
    def _holdsOnlyNumbersThatJsonCanWrite(cls, value: Any, info: ValidationInfo) -> Any:
        """Refuses a number that JSON cannot hold anywhere inside the free-form data.

        Args:
            value: The field's value.
            info: Carries the name of the field, for the message.

        Returns:
            The value, unchanged.

        Raises:
            ValueError: if a float inside it is not finite.
        """
        _rejectNonFinite(value, str(info.field_name))
        return value

    @field_validator("goal", "policy")
    @classmethod
    def _componentNamesItsType(cls, value: _ComponentSettings, info: ValidationInfo) -> Any:
        """Checks that a component's settings say which component they are for.

        Args:
            value: The resolved settings of a goal or a policy.
            info: Carries the name of the field, for the message.

        Returns:
            The settings, unchanged.

        Raises:
            ValueError: if there is no `type`, or it is not a registered-name syntax.
        """
        _requireType(value, str(info.field_name))
        return value

    @field_validator("analyses", "stopping")
    @classmethod
    def _everyComponentNamesItsType(
        cls, value: tuple[_ComponentSettings, ...], info: ValidationInfo
    ) -> Any:
        """Checks that the settings of every component in a list name their `type`.

        Args:
            value: The resolved settings of the analyses or of the stopping criteria.
            info: Carries the name of the field, for the message.

        Returns:
            The settings, unchanged.

        Raises:
            ValueError: if one has no `type`, or it is not a registered-name syntax.
        """
        for position, settings in enumerate(value):
            _requireType(settings, f"{info.field_name}[{position}]")
        return value

    @field_validator("component_states")
    @classmethod
    def _everyStateHasAPath(cls, value: dict[str, JsonValue]) -> dict[str, JsonValue]:
        """Checks that no state is filed under an empty path.

        Args:
            value: The exported states, by component path.

        Returns:
            The states, unchanged.

        Raises:
            ValueError: if a path is empty.
        """
        if "" in value:
            raise ValueError(
                "A component state is filed under an empty path: use the dotted path of the "
                "component, for example 'policy' or 'policy.surrogate'."
            )
        return value

    @model_validator(mode="after")
    def _historyIsConsistent(self) -> Snapshot:
        """Checks the ids of the trials and the version of the history against them.

        Returns:
            The snapshot itself.

        Raises:
            ValueError: if the ids are not 0, 1, 2, ... in order, or `history_version` is
                outside the range that the trials allow.
        """
        ids = [trial.id for trial in self.trials]
        for position, trial_id in enumerate(ids):
            if trial_id != position:
                raise ValueError(
                    f"The trials must have the ids 0, 1, 2, ... in order, because the "
                    f"history uses an id as the position of its trial, but the trial at "
                    f"position {position} has the id {trial_id}. The ids are {ids}."
                )
        count = len(self.trials)
        settled = sum(1 for trial in self.trials if trial.state is not TrialState.pending)
        if not count <= self.history_version <= count + settled:
            raise ValueError(
                f"history_version is {self.history_version}, but {count} trials of which "
                f"{settled} are not pending allow only {count} to {count + settled}: the "
                "version grows by one when a trial is added and by one when a trial leaves "
                "the pending state."
            )
        return self

    @model_validator(mode="after")
    def _manifestHasNoRepeatedComponent(self) -> Snapshot:
        """Checks that the manifest lists each kind and name once.

        Returns:
            The snapshot itself.

        Raises:
            ValueError: if a kind and name pair is listed more than once.
        """
        pairs = [(entry.kind, entry.name) for entry in self.manifest]
        repeated = sorted({pair for pair in pairs if pairs.count(pair) > 1})
        if repeated:
            raise ValueError(
                f"The manifest lists a component more than once: {repeated}. It has one "
                "entry for each distinct kind and name."
            )
        return self


def _requireType(settings: _ComponentSettings, where: str) -> None:
    """Checks that resolved settings carry a `type` that can name a registered component.

    Args:
        settings: The resolved settings of one component.
        where: Where they are in the document, for the message.

    Raises:
        ValueError: if `type` is missing, is not a string, or is not written like a name.
    """
    type_name = settings.get("type")
    if not Registry.isValidName(type_name):
        raise ValueError(
            f"{where} needs a 'type' that names a registered component, in lowercase "
            f"snake_case, but it has {type_name!r}. The resolved settings of a component "
            "start with its type."
        )


def _rejectNonFinite(value: Any, where: str) -> None:
    """Looks through JSON-like data for a float that JSON cannot write.

    Args:
        value: Any JSON-like value.
        where: The path of `value` in the document, for the message.

    Raises:
        ValueError: if a float inside it is not finite, naming its path.
    """
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(
            f"{where} holds {value!r}, which JSON cannot write: it would be saved as null "
            "and change the study. Use a finite number."
        )
    if isinstance(value, Mapping):
        for key, item in value.items():
            _rejectNonFinite(item, f"{where}.{key}")
    elif isinstance(value, list | tuple):
        for position, item in enumerate(value):
            _rejectNonFinite(item, f"{where}[{position}]")
