"""The study seed, library versions and creation time recorded with a study."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from planexs.persistence.installedVersion import installedVersion

#: Packages whose installed version is recorded in `library_versions` so a
#: reloaded study can flag a mismatch against the environment it was created
#: in (FR12). Kept as a module-level constant, not buried in a function body,
#: so it is easy to extend if a future phase adds a dependency worth pinning
#: for reproducibility (e.g. `botorch`/`gpytorch` become relevant once the
#: acquisition layer, Phase 2, is in the loop).
TRACKED_PACKAGES: tuple[str, ...] = (
    "planexs",
    "ax-platform",
    "botorch",
    "gpytorch",
    "torch",
    "pydantic",
)


class ReproducibilityMetadata(BaseModel):
    """Everything needed to judge whether a reloaded study is running in an environment
    consistent with the one that created it (FR12, specification 5.11, ADR-0014 decision 4):
    the seed, the library versions and the creation time.

    The record describes the environment that **created** the study. It is captured once,
    when the study is built, and is carried unchanged through every save and load, so that
    `created_at` means "when this study began" and `library_versions` means "what it began
    with", not "what the last save ran on".

    It is immutable and checked when it is built, so a record read back from a file is either
    valid or reported with the path of the bad field. An unknown field is an error, and the
    record is written as plain JSON: a number, a string, a mapping of strings, and a time
    stamp in ISO 8601.

    Two seeds are kept, because they answer two questions. `seed_entropy` is the entropy of
    the study's `RngTree`, the integer from which every random stream of the study can be
    rebuilt (specification 5.11). It is always there: it is the seed the caller gave or, when
    the caller gave none, the entropy that was drawn from the operating system, so a study
    that was never given a seed can still be replayed. `random_seed` is the seed the caller
    gave, or `None` when none was given. It is information, to tell a study that was seeded on
    purpose from one that was not, and it is never used to build anything. The key is always
    written, so that `null` says "no seed was given" and a missing key is a mistake. When it
    is given it is the entropy, so the two cannot disagree: a record in which they differ is
    refused.

    Both are non-negative integers of any size. A seed drawn from the operating system has
    128 bits, and a reader other than Python's `json` must read it as an arbitrary-size
    integer.

    Attributes:
        seed_entropy: The entropy of the study's `RngTree`.
        random_seed: The seed the caller gave, or `None` when none was given. Equal to
            `seed_entropy` when it is given.
        library_versions: Maps package name (see `TRACKED_PACKAGES`) to the installed version
            string at the time this study was created, or `"not installed"` when a package
            is absent.
        planexs_version: The installed `planexs` version, duplicated from `library_versions`
            as its own field since it is the single most important version to check at a
            glance.
        created_at: When this study was created, in UTC. A time with another offset is
            converted to UTC when the record is built, and a time with no time zone is
            refused, because it names no instant.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed_entropy: int = Field(strict=True, ge=0)
    random_seed: int | None = Field(strict=True, ge=0)
    library_versions: dict[str, str]
    planexs_version: str
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def _inUtc(cls, value: datetime) -> datetime:
        """Refuses a time with no time zone and converts any other to UTC.

        Args:
            value: The time as given or as read from a file.

        Returns:
            The same instant, in UTC.

        Raises:
            ValueError: if the time carries no time zone.
        """
        if value.utcoffset() is None:
            raise ValueError(
                f"{value.isoformat()!r} has no time zone, so it does not name an instant. "
                "Write the creation time in UTC, for example '2026-09-25T12:00:00Z'."
            )
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def _seedsAgree(self) -> ReproducibilityMetadata:
        """Checks that the seed the caller gave, when there is one, is the entropy.

        Returns:
            The record itself.

        Raises:
            ValueError: if `random_seed` is given and is not equal to `seed_entropy`.
        """
        if self.random_seed is not None and self.random_seed != self.seed_entropy:
            raise ValueError(
                f"random_seed is {self.random_seed} but seed_entropy is {self.seed_entropy}: "
                "a seed that the caller gave is the entropy of the study, so the two must "
                "be equal. Use random_seed=null when no seed was given."
            )
        return self

    @staticmethod
    def captureEnvironment(seed_entropy: int, *, seed_given: bool) -> ReproducibilityMetadata:
        """Builds the record for *right now*, for a study whose seed may have been drawn.

        It looks up the installed version of every package in `TRACKED_PACKAGES` (recording
        `"not installed"` for one that is absent), stamps the record with the current time in
        UTC, and pairs it with the entropy of the study's `RngTree`. A study that was given no
        seed still has entropy, drawn from the operating system, and that is what makes it
        replayable, so the entropy is recorded whether or not the caller chose it; whether the
        caller did is the information that `random_seed` keeps (ADR-0014 decision 4).

        Args:
            seed_entropy: The entropy of the study's `RngTree`: the seed the caller gave or the
                entropy that was drawn, a non-negative integer.
            seed_given: Whether the caller gave the seed. `True` records it as `random_seed`
                too, and `False` records `random_seed` as `None`.

        Returns:
            The record, stamped with the current time.
        """
        library_versions = {package: installedVersion(package) for package in TRACKED_PACKAGES}
        return ReproducibilityMetadata(
            seed_entropy=seed_entropy,
            random_seed=seed_entropy if seed_given else None,
            library_versions=library_versions,
            planexs_version=library_versions["planexs"],
            created_at=datetime.now(UTC),
        )

    @staticmethod
    def captureCurrentEnvironment(random_seed: int) -> ReproducibilityMetadata:
        """Builds a `ReproducibilityMetadata` for *right now*, for a seed that the caller
        gave: looks up the installed version of every package in `TRACKED_PACKAGES`
        (recording `"not installed"` for one that is absent), timestamps it in UTC, and pairs
        it with `random_seed`.

        The seed is recorded as both `random_seed` and `seed_entropy`: it is the only seed of
        the study that this method is for, so it is also the entropy. A study that may have
        drawn its seed uses `captureEnvironment`, which also says whether the caller gave it.

        Args:
            random_seed: The seed of the study, a non-negative integer.

        Returns:
            The record, stamped with the current time.
        """
        return ReproducibilityMetadata.captureEnvironment(random_seed, seed_given=True)
