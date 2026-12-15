"""Fakes for the tests of saving and loading a study (roadmap task P8-07).

The repositories are the real ones. The study that is driven is either the default one (the
real composed policy, in its design phase, so that an ask is cheap and deterministic) or one
driven by a policy that keeps state of its own, so that what the snapshot stores for a
component is something the public operations of the study make.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, JsonValue, create_model
from study_fakes import maximize, problemOf

from planexs.core.ComponentConfig import ComponentConfig
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.JsonRepository import JsonRepository
from planexs.persistence.JsonRepositoryConfig import JsonRepositoryConfig
from planexs.persistence.MemoryRepository import MemoryRepository
from planexs.persistence.MemoryRepositoryConfig import MemoryRepositoryConfig
from planexs.policies.AbstractPolicy import AbstractPolicy
from planexs.policies.registerPolicy import registerPolicy
from planexs.policies.StudyStateView import StudyStateView
from planexs.policies.Suggestion import Suggestion
from planexs.study.Study import Study

#: The two repositories that exist, by the name of their registered kind.
REPOSITORIES = ["memory_v1", "json_v1"]


def repositoryOf(kind: str, directory: Path) -> AbstractRepository[Any]:
    """A new repository of the given registered kind: a file in `directory`, or memory."""
    if kind == "json_v1":
        return JsonRepository(JsonRepositoryConfig(path=str(directory / "study.json")))
    return MemoryRepository(MemoryRepositoryConfig())


def defineStatefulPolicy(name: str = "stateful_v1") -> type[AbstractPolicy[Any]]:
    """Registers a policy that suggests `x = 0.01, 0.02, ...` and keeps state of its own.

    Call it inside a test that uses `isolatedPolicyKind`: a registered name is permanent. Each
    instance, which the study builds and a test reaches as `study.policy`, has:

    - `issued`: how many points it has suggested, which is also what decides the next one, so
      a policy that did not get its state back would suggest the same point twice;
    - `changes`: how many changes of trials it has been told of;
    - `heard`: each `(trial, previous_state)` it was told of since it was built, so that a test
      can see that nothing was replayed;
    - `imports`: every state it was given.

    It exports `{"issued": n, "changes": m}`, which is never empty, and imports the same.

    Args:
        name: The registered name.

    Returns:
        The registered class.
    """
    schema: type[ComponentConfig] = create_model(
        "StatefulConfig",
        __base__=ComponentConfig,
        type=(Literal[name], Field(default=name, description="The registered name.")),  # type: ignore[valid-type]
    )

    @registerPolicy(
        name,
        config=schema,
        description="A policy that counts what it suggested and what it heard.",
        supports=frozenset({"outcome_kind:continuous"}),
    )
    class Stateful(AbstractPolicy[Any]):
        """Suggests new points on the real `x` and remembers how many."""

        def __init__(self, config: Any) -> None:
            super().__init__(config)
            self.issued = 0
            self.changes = 0
            self.heard: list[tuple[Trial, TrialState | None]] = []
            self.imports: list[Mapping[str, JsonValue]] = []

        def suggest(self, view: StudyStateView, n: int) -> list[Suggestion]:
            points = [
                Suggestion(parameters={"x": (self.issued + index + 1) / 100})
                for index in range(n)
            ]
            self.issued += n
            return points

        def trialChanged(self, trial: Trial, previous_state: TrialState | None) -> None:
            self.changes += 1
            self.heard.append((trial, previous_state))

        def exportState(self) -> dict[str, JsonValue]:
            return {"issued": self.issued, "changes": self.changes}

        def importState(self, state: Mapping[str, JsonValue]) -> None:
            self.imports.append(state)
            self.issued = int(state["issued"])  # type: ignore[call-overload]
            self.changes = int(state["changes"])  # type: ignore[call-overload]

    return Stateful


def statefulStudy(**kwargs: Any) -> Study:
    """A study driven by a stateful policy that was registered before."""
    return Study(problemOf(), maximize(), policy={"type": "stateful_v1"}, **kwargs)


def busyStudy(**kwargs: Any) -> Study:
    """A study with the default recipe in which every kind of thing has happened.

    Five trials: trial 0 told, trial 1 told with a noise standard deviation, trial 2 failed,
    trial 3 abandoned, trial 4 still pending; then a completed one and a failed one attached.
    The first five came from two asks, so the ask counter is 2.
    """
    study = Study(problemOf(), maximize(), seed=11, name="campaign", **kwargs)
    first = study.ask(3)
    second = study.ask(2)
    study.tell(first[0].id, {"y": 1.0})
    study.tell(first[1].id, {"y": 3.0}, noise_std={"y": 0.25})
    study.fail(first[2].id, "the instrument stopped")
    study.abandon(second[0].id)
    study.attach({"x": 0.9}, {"y": 2.0})
    study.attach({"x": 0.8}, reason="out of range")
    return study
