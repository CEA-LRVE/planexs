"""The distribution that provided a component, as far as it is known."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PluginOrigin(BaseModel):
    """Where a component of a plugin came from, as a manifest records it (specification 5.11,
    ADR-0014 decision 5).

    The manifest of a snapshot names the plugin that provided a component, so that a study
    that is loaded where the plugin is not installed can say which package to install. Both
    facts are what the plugin machinery could find out when the study was saved, and either
    can be unknown, so each is `None` when it is. The two keys are always written: a document
    that leaves one out is incomplete, not a document that knows nothing.

    This is only a record. It is never used to import a plugin: loading a document executes no
    code from it (specification 8).

    Attributes:
        distribution: The name of the installed distribution (package) that provided the
            component, or `None` when it is not known.
        version: The version of that distribution when the study was saved, or `None` when it
            is not known.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    distribution: str | None = Field(min_length=1)
    version: str | None = Field(min_length=1)
