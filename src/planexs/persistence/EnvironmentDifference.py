"""One package whose version differs from the one that a snapshot was created with."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from planexs.persistence.installedVersion import NOT_INSTALLED


class EnvironmentDifference(BaseModel):
    """A package that is not at the version a study was created with (ADR-0014 decision 4).

    Loading a snapshot compares the environment that created the study with the one it is
    loaded in, and returns each difference as one of these, so that a caller can show it, store
    it or decide what to do. A difference is information and never a failure: an environment
    change is often harmless, and the study can say nothing about it beyond the fact.

    Both versions are written as the snapshot writes them, so `"not installed"` stands for a
    package that was, or is, absent.

    Attributes:
        package: The name of the distribution (`torch`, `ax-platform`, or the distribution of a
            plugin that provided a component of the study).
        saved: The version when the study was created, or `"not installed"`.
        installed: The version in this environment, or `"not installed"`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    package: str
    saved: str
    installed: str

    def describe(self) -> str:
        """The difference as one sentence, for a log or a message.

        Returns:
            For example `torch was version 2.4.0 when the study was created and is version
            2.5.1 now`, or `botorch was not installed when the study was created and is
            version 0.12.0 now`.
        """
        return (
            f"{self.package} was {self._phrase(self.saved)} when the study was created and "
            f"is {self._phrase(self.installed)} now"
        )

    @staticmethod
    def _phrase(version: str) -> str:
        """A version as it reads in a sentence: `version 2.4.0`, or `not installed`."""
        return version if version == NOT_INSTALLED else f"version {version}"
