"""Everything needed to fully reconstruct a `BayesianOptimizer`."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from planexs.domain.LegacyObjective import LegacyObjective
from planexs.domain.LegacyTrial import LegacyTrial
from planexs.domain.SearchSpace import SearchSpace
from planexs.persistence.ReproducibilityMetadata import ReproducibilityMetadata


class LegacyStudySnapshot(BaseModel):
    """Everything needed to fully reconstruct a `BayesianOptimizer`: its
    search space, objective, constraints, trial history, and reproducibility
    metadata. The unit that `persistence/` reads and writes. Wraps, rather
    than duplicates, whatever Ax's own `Client.save_to_json_file` already
    captures; see section 5.6.

    Legacy type of the 0.1.0 architecture: it lives in `persistence/`, the layer that owns
    the snapshot format and `ReproducibilityMetadata`, and is kept only until roadmap task
    P11-03 deletes it. New code must not use it.

    Attributes:
        name: The study's name (mirrors `BayesianOptimizer.__init__`'s own
            `name` argument).
        search_space: The full `SearchSpace`, including any `Constraint`s.
            Kept as planexs' own domain object (not re-derived from
            `backend_state`) so that `default`/`dependent_parameters`
            metadata that Ax's own snapshot does not carry a field for
            round-trips exactly (FR11, FR12).
        objective: The full `LegacyObjective`, including weights and
            `LegacyOutcomeConstraint`s.
        trials: The complete trial history, in the order they were told to
            the optimizer (FR12: "full trial history ... not just the final
            state").
        reproducibility: The random seed, library versions, and creation
            timestamp recorded alongside the study (FR12).
        backend_state: The backend's own serialized state, opaque to the
            domain layer. For `AxBackend`, this is the JSON object Ax's own
            `Client.save_to_json_file` produces (obtained by writing to a
            temporary file and reading it back, since `Client` only offers a
            file-based save/load API), so that `JsonStudyRepository` can
            round-trip a single planexs file while still delegating the
            Ax-backed portion of persistence to Ax itself (design
            philosophy #5).
        backend_kind: Identifies which backend `backend_state` belongs to
            (`"ax"` in Phase 1). Lets `JsonStudyRepository.load` pick the
            right backend class to restore into.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    search_space: SearchSpace
    objective: LegacyObjective
    trials: list[LegacyTrial]
    reproducibility: ReproducibilityMetadata
    backend_state: dict[str, Any]
    backend_kind: str = "ax"

    def __init__(
        self,
        name: str,
        search_space: SearchSpace,
        objective: LegacyObjective,
        trials: list[LegacyTrial],
        reproducibility: ReproducibilityMetadata,
        backend_state: dict[str, Any],
        backend_kind: str = "ax",
    ) -> None:
        """Creates a snapshot of a whole study.

        Args:
            name: The study's name.
            search_space: The full search space.
            objective: The full objective.
            trials: The complete trial history.
            reproducibility: Seed, library versions and creation time.
            backend_state: The backend's own serialized state.
            backend_kind: Which backend `backend_state` belongs to.
        """
        super().__init__(
            name=name,
            search_space=search_space,
            objective=objective,
            trials=trials,
            reproducibility=reproducibility,
            backend_state=backend_state,
            backend_kind=backend_kind,
        )

    @field_validator("reproducibility", mode="before")
    @classmethod
    def _readAVersion010Record(cls, value: Any) -> Any:
        """Reads the record of a 0.1.0 file, which has a `random_seed` and no `seed_entropy`.

        Such a study had one seed, so it is also its entropy. Only this legacy class reads
        the old form: `ReproducibilityMetadata` itself always requires the entropy, and this
        goes with the class when roadmap task P11-03 deletes it.

        Args:
            value: The record as given: a `ReproducibilityMetadata` or the parsed JSON object.

        Returns:
            The same record, with `seed_entropy` set from `random_seed` when it was missing.
        """
        if (
            isinstance(value, dict)
            and "seed_entropy" not in value
            and value.get("random_seed") is not None
        ):
            return {**value, "seed_entropy": value["random_seed"]}
        return value
