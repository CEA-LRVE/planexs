"""One registered component that a saved study uses."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, field_validator

from planexs.core.Registry import Registry
from planexs.persistence.PluginOrigin import PluginOrigin


class ManifestEntry(BaseModel):
    """A registered component in use by a study: its kind, its name and the plugin that
    provided it (specification 5.11, ADR-0014 decision 5).

    The manifest of a snapshot lists one entry for each distinct pair of kind and name that the
    study uses, so that a loader can check every one against the registries before it builds
    anything, and report all that are missing together, with the plugin that provided each.
    It is derived when the study is saved and is never used to build anything: the resolved
    configurations do that.

    `kind` and `name` are written as the registries write them, in lowercase snake_case with an
    optional `_vN` suffix on the name (specification 3.7); a text that is not such a name can
    never match a registry, so it is refused here.

    `plugin` is `None` for a component of planexs. For a component that a plugin registered it
    is a `PluginOrigin`. The key is always written, so that "a component of planexs" is a
    statement in the document and not a missing field.

    Attributes:
        kind: The kind of the component, for example `surrogate`.
        name: The registered name of the component, for example `single_task_gp_v1`.
        plugin: Where the component came from, or `None` for a component of planexs.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    name: str
    plugin: PluginOrigin | None

    @field_validator("kind", "name")
    @classmethod
    def _isRegisteredName(cls, value: str) -> str:
        """Checks that the text is written like a kind or a component name.

        Args:
            value: The kind or the name.

        Returns:
            The value, unchanged.

        Raises:
            ValueError: if it is not lowercase snake_case starting with a letter.
        """
        if not Registry.isValidName(value):
            raise ValueError(
                f"{value!r} is not a valid component name: a kind and a name are lowercase "
                "snake_case, starting with a letter, for example 'single_task_gp_v1'."
            )
        return value
