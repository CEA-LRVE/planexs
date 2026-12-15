"""Unit tests for the opaque state of the components of a study in its snapshot (roadmap task
P8-06, specification 5.9, 5.11; ADR-0014 decision 6).

What is tested: the study files the state that a component exports under the component's path;
the state of a toy counter survives a save and a load through both repositories; a component
without state stores nothing and is not called when the states are given back; what cannot be
stored is refused when it is exported; and a document that names a path the study does not have
is refused and changes nothing.

`Study.save` and `Study.load` came with task P8-07, and `test_study_save_load.py` runs the
same through them. Here `documentOf` writes the snapshot by hand, with the states that the
study gives, and `studyOf` builds a new study from the loaded document, so that these tests
stay about the states alone. The repositories are the real ones.

The counter counts the changes of trials that it is told of, so that its state is something the
public operations of the study make.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import pytest
from pydantic import Field, JsonValue, create_model
from study_fakes import composed, maximize, problemOf

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.resolveComponent import resolveComponent
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.goals.goalRegistry import goalRegistry
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.buildManifest import buildManifest
from planexs.persistence.formatVersion import CURRENT_FORMAT_VERSION
from planexs.persistence.JsonRepository import JsonRepository
from planexs.persistence.JsonRepositoryConfig import JsonRepositoryConfig
from planexs.persistence.MemoryRepository import MemoryRepository
from planexs.persistence.MemoryRepositoryConfig import MemoryRepositoryConfig
from planexs.persistence.ReproducibilityMetadata import ReproducibilityMetadata
from planexs.persistence.Snapshot import Snapshot
from planexs.policies.AbstractPolicy import AbstractPolicy
from planexs.policies.registerPolicy import registerPolicy
from planexs.study.exportComponentStates import exportComponentStates
from planexs.study.importComponentStates import importComponentStates
from planexs.study.Study import Study

RANDOM = {"type": "random_policy_v1", "design": {"type": "sobol_v1", "n_points": 4}}

#: The repositories that a study can be saved to.
REPOSITORIES = ["memory_v1", "json_v1"]


def defineToyPolicy(name: str) -> type[AbstractPolicy[Any]]:
    """Registers a toy policy that counts the changes of trials it is told of.

    Call it inside a test that uses `isolatedPolicyKind`: a registered name is permanent.

    The state it exports is `{"count": n}`, from the first moment (a counter that has counted
    nothing has the state "zero"). A test can make it export something else by setting
    `exported` on the object, and `imports` records every state it is given.

    Args:
        name: The registered name.

    Returns:
        The registered class.
    """
    schema: type[ComponentConfig] = create_model(
        "ToyConfig",
        __base__=ComponentConfig,
        type=(Literal[name], Field(default=name, description="The registered name.")),  # type: ignore[valid-type]
    )

    @registerPolicy(
        name,
        config=schema,
        description="A policy that counts the changes of trials.",
        supports=frozenset({"outcome_kind:continuous"}),
    )
    class Toy(AbstractPolicy[Any]):
        """Counts. It is never asked for suggestions."""

        def __init__(self, config: Any) -> None:
            super().__init__(config)
            self.count = 0
            self.imports: list[Any] = []
            self.exported: Any = None
            self.kept: Any = None

        def suggest(self, view: Any, n: int) -> list[Any]:
            raise AssertionError("the state tests never ask")

        def trialChanged(self, trial: Trial, previous_state: TrialState | None) -> None:
            self.count += 1

        def exportState(self) -> dict[str, JsonValue]:
            if self.exported is not None:
                return self.exported  # type: ignore[no-any-return]
            return {"count": self.count}

        def importState(self, state: Mapping[str, JsonValue]) -> None:
            self.imports.append(state)
            if set(state) != {"count"}:
                raise ConfigError(
                    "not a state of a counter", component=self.label, field_path="state"
                )
            self.count = state["count"]  # type: ignore[assignment]
            self.kept = state

    return Toy


def counterStudy(name: str = "counter_v1", *, attached: int = 0) -> Study:
    """A study driven by a toy counter that was registered before, with `attached` trials."""
    study = Study(problemOf(), maximize(), policy={"type": name}, seed=7)
    for position in range(attached):
        study.attach({"x": position / 10}, {"y": 1.0})
    return study


def toy(name: str = "toy_v1") -> Any:
    """A built toy policy, for the tests of the two functions on their own."""
    defineToyPolicy(name)
    return counterStudy(name).policy


def documentOf(study: Study) -> Snapshot:
    """The snapshot of a study of this stage, with the component states that the study gives.

    No ask has been made, because the study cannot ask yet (task P6-10).
    """
    return Snapshot(
        format_version=CURRENT_FORMAT_VERSION,
        name=None,
        problem=study.problem,
        goal=toResolvedConfig(study.goal.config),
        policy=study.resolvedPolicyConfig(),
        analyses=(),
        stopping=(),
        runtime=study.runtime,
        parameterization_check=study.parameterization_check,
        recipe_position=study.recipe_position,
        trials=study.trials(),
        history_version=study.history_version,
        ask_count=0,
        component_states=study.componentStates(),
        reproducibility=ReproducibilityMetadata.captureCurrentEnvironment(study.seed),
        manifest=buildManifest(
            study.problem, [("goal", study.goal.config), ("policy", study.policy.config)]
        ),
    )


def studyOf(snapshot: Snapshot) -> Study:
    """A new study built from the configuration of a document, with no state given back."""
    goal = resolveComponent(goalRegistry(), snapshot.goal)
    return Study(
        snapshot.problem,
        goal.entry.builder(goal.config),
        policy=snapshot.policy,
        seed=snapshot.reproducibility.seed_entropy,
        runtime=snapshot.runtime,
        parameterization_check=snapshot.parameterization_check,
    )


def repositoryOf(name: str, directory: Path) -> AbstractRepository[Any]:
    """A repository of the registered name, empty, writing under `directory` if at all."""
    if name == "memory_v1":
        return MemoryRepository(MemoryRepositoryConfig())
    return JsonRepository(JsonRepositoryConfig(path=str(directory / "study.json")))


@pytest.mark.parametrize("medium", REPOSITORIES)
class TestSaveAndLoad:
    """The state of a stateful policy survives, and a stateless one stores nothing."""

    def test_the_state_of_a_counter_survives_a_save_and_a_load(
        self, isolatedPolicyKind: KindTable, tmp_path: Path, medium: str
    ) -> None:
        defineToyPolicy("counter_v1")
        original = counterStudy(attached=3)
        repository = repositoryOf(medium, tmp_path)

        repository.save(documentOf(original))
        loaded = repository.load()
        restored = studyOf(loaded)
        assert restored.policy.count == 0  # type: ignore[attr-defined]
        restored.restoreComponentStates(loaded.component_states)

        assert loaded.component_states == {"policy": {"count": 3}}
        assert restored.policy.count == 3  # type: ignore[attr-defined]
        assert restored.componentStates() == original.componentStates()

    def test_a_restored_counter_goes_on_from_where_it_was(
        self, isolatedPolicyKind: KindTable, tmp_path: Path, medium: str
    ) -> None:
        defineToyPolicy("counter_v1")
        original = counterStudy(attached=2)
        repository = repositoryOf(medium, tmp_path)
        repository.save(documentOf(original))
        restored = studyOf(repository.load())
        restored.restoreComponentStates(repository.load().component_states)

        original.attach({"x": 0.9}, {"y": 2.0})
        restored.attach({"x": 0.9}, {"y": 2.0})

        assert restored.componentStates() == original.componentStates()
        assert restored.componentStates() == {"policy": {"count": 3}}

    @pytest.mark.parametrize(
        "policy", [RANDOM, composed()], ids=["random_policy_v1", "composed_v1"]
    )
    def test_a_policy_without_state_stores_nothing(
        self, tmp_path: Path, medium: str, policy: dict[str, Any]
    ) -> None:
        study = Study(problemOf(), maximize(), policy=policy, seed=7)
        study.attach({"x": 0.5}, {"y": 1.0})
        repository = repositoryOf(medium, tmp_path)

        repository.save(documentOf(study))
        loaded = repository.load()
        restored = studyOf(loaded)
        restored.restoreComponentStates(loaded.component_states)

        assert study.componentStates() == {}
        assert loaded.component_states == {}
        assert restored.componentStates() == {}


class TestTheFile:
    def test_the_state_is_written_under_the_path_of_the_policy(
        self, isolatedPolicyKind: KindTable, tmp_path: Path
    ) -> None:
        defineToyPolicy("counter_v1")

        repositoryOf("json_v1", tmp_path).save(documentOf(counterStudy(attached=1)))

        written = json.loads((tmp_path / "study.json").read_text(encoding="utf-8"))
        assert written["component_states"] == {"policy": {"count": 1}}

    def test_a_policy_without_state_has_no_entry_in_the_file(self, tmp_path: Path) -> None:
        study = Study(problemOf(), maximize(), policy=RANDOM, seed=7)

        repositoryOf("json_v1", tmp_path).save(documentOf(study))

        written = json.loads((tmp_path / "study.json").read_text(encoding="utf-8"))
        assert written["component_states"] == {}


class TestExport:
    def test_an_empty_export_files_nothing(self, isolatedPolicyKind: KindTable) -> None:
        policy = toy()
        policy.exported = {}

        assert exportComponentStates({"policy": policy}) == {}

    @pytest.mark.parametrize(
        "state",
        [{"count": 0}, {"queue": []}, {"flag": False}, {"nothing": None}, {"inner": {}}],
        ids=["zero", "empty-list", "false", "null", "empty-inner"],
    )
    def test_a_state_that_only_looks_empty_is_kept(
        self, isolatedPolicyKind: KindTable, state: dict[str, JsonValue]
    ) -> None:
        policy = toy()
        policy.exported = state

        assert exportComponentStates({"policy": policy}) == {"policy": state}

    def test_each_component_with_a_state_is_filed_under_its_own_path(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        first, second, third = toy("first_v1"), toy("second_v1"), toy("third_v1")
        first.count, third.count = 1, 3
        second.exported = {}

        states = exportComponentStates(
            {"policy": first, "policy.design": second, "policy.surrogate": third}
        )

        assert list(states.items()) == [
            ("policy", {"count": 1}),
            ("policy.surrogate", {"count": 3}),
        ]

    def test_what_is_returned_is_what_a_repository_gives_back(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        policy = toy()
        policy.exported = {
            "point": (0.1, 2),
            "entropy": 2**127 + 1,
            "name": "Étude",
            "nested": [{"ok": True, "none": None}],
        }

        states = exportComponentStates({"policy": policy})

        assert states == {
            "policy": {
                "point": [0.1, 2],
                "entropy": 2**127 + 1,
                "name": "Étude",
                "nested": [{"ok": True, "none": None}],
            }
        }

    def test_changing_what_is_returned_changes_nothing_in_the_component(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        policy = toy()
        policy.exported = {"queue": [[1, 2]]}

        states = exportComponentStates({"policy": policy})
        states["policy"]["queue"][0].append(3)  # type: ignore[call-overload,index,union-attr]

        assert policy.exported == {"queue": [[1, 2]]}

    def test_exporting_changes_neither_the_history_nor_the_state(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        defineToyPolicy("counter_v1")
        study = counterStudy(attached=2)

        first, second = study.componentStates(), study.componentStates()

        assert first == second == {"policy": {"count": 2}}
        assert first is not second
        assert study.history_version == 2

    @pytest.mark.parametrize(
        "returned",
        [[("count", 1)], "count", 3, MappingProxyType({"count": 1})],
        ids=["list", "text", "number", "read-only-mapping"],
    )
    def test_a_state_that_is_not_a_dictionary_is_refused(
        self, isolatedPolicyKind: KindTable, returned: object
    ) -> None:
        policy = toy()
        policy.exported = returned

        with pytest.raises(ConfigError, match="a state is a dictionary") as caught:
            exportComponentStates({"policy": policy})

        assert caught.value.component == "policy 'toy_v1'"
        assert caught.value.field_path == "component_states.policy"

    @pytest.mark.parametrize("number", [math.nan, math.inf, -math.inf])
    def test_a_number_that_json_cannot_hold_is_refused_with_its_path(
        self, isolatedPolicyKind: KindTable, number: float
    ) -> None:
        policy = toy()
        policy.exported = {"points": [0.0, number]}

        with pytest.raises(ConfigError, match="not a finite number") as caught:
            exportComponentStates({"policy": policy})

        assert caught.value.component == "policy 'toy_v1'"
        assert caught.value.field_path == "component_states.policy.points[1]"

    @pytest.mark.parametrize(
        "value", [{1, 2}, object(), b"bytes"], ids=["set", "object", "bytes"]
    )
    def test_a_value_that_is_not_plain_data_is_refused(
        self, isolatedPolicyKind: KindTable, value: object
    ) -> None:
        policy = toy()
        policy.exported = {"value": value}

        with pytest.raises(ConfigError, match="not plain data") as caught:
            exportComponentStates({"policy": policy})

        assert caught.value.component == "policy 'toy_v1'"
        assert "the state of the policy 'toy_v1'" in caught.value.message

    def test_a_state_that_holds_itself_is_refused(self, isolatedPolicyKind: KindTable) -> None:
        policy = toy()
        loop: dict[str, Any] = {}
        loop["again"] = loop
        policy.exported = loop

        with pytest.raises(ConfigError, match="Circular reference") as caught:
            exportComponentStates({"policy": policy})

        assert caught.value.component == "policy 'toy_v1'"

    @pytest.mark.parametrize(
        ("state", "field_path"),
        [
            ({1: "a"}, "component_states.policy"),
            ({"seen": {2: "a"}}, "component_states.policy.seen"),
            ({"seen": [{}, {True: "a"}]}, "component_states.policy.seen[1]"),
            ({"seen": ({None: "a"},)}, "component_states.policy.seen[0]"),
            ({1: "a", "1": "b"}, "component_states.policy"),
        ],
        ids=["top", "nested", "in-a-list", "in-a-tuple", "collides-with-a-text-key"],
    )
    def test_a_key_that_is_not_text_is_refused_and_not_turned_into_text(
        self, isolatedPolicyKind: KindTable, state: dict[Any, Any], field_path: str
    ) -> None:
        policy = toy()
        policy.exported = state

        with pytest.raises(ConfigError, match="keys of a JSON object are text") as caught:
            exportComponentStates({"policy": policy})

        assert caught.value.component == "policy 'toy_v1'"
        assert caught.value.field_path == field_path


class TestRestore:
    def test_a_component_with_no_entry_is_not_called(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        defineToyPolicy("counter_v1")
        study = counterStudy(attached=1)

        study.restoreComponentStates({})

        assert study.policy.imports == []  # type: ignore[attr-defined]
        assert study.policy.count == 1  # type: ignore[attr-defined]

    def test_only_the_components_with_an_entry_are_given_one(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        first, second = toy("first_v1"), toy("second_v1")

        importComponentStates(
            {"policy": first, "policy.design": second}, {"policy.design": {"count": 5}}
        )

        assert first.imports == []
        assert second.imports == [{"count": 5}]

    def test_restoring_replaces_the_state_and_tells_the_policy_of_no_trial(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        defineToyPolicy("counter_v1")
        study = counterStudy(attached=2)

        study.restoreComponentStates({"policy": {"count": 40}})
        study.restoreComponentStates({"policy": {"count": 40}})

        assert study.componentStates() == {"policy": {"count": 40}}
        assert study.history_version == 2
        assert len(study.trials()) == 2

    def test_a_read_only_mapping_can_be_restored(self, isolatedPolicyKind: KindTable) -> None:
        defineToyPolicy("counter_v1")
        study = counterStudy()

        study.restoreComponentStates(
            MappingProxyType({"policy": MappingProxyType({"count": 4})})  # type: ignore[dict-item]
        )

        assert study.componentStates() == {"policy": {"count": 4}}

    def test_the_component_is_given_a_copy_of_the_state(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        defineToyPolicy("counter_v1")
        study = counterStudy()
        states: dict[str, JsonValue] = {"policy": {"count": [1, 2]}}

        study.restoreComponentStates(states)
        study.policy.kept["count"].append(3)  # type: ignore[attr-defined]

        assert states == {"policy": {"count": [1, 2]}}

    @pytest.mark.parametrize("path", ["policy.surrogate", "analysis", "Policy", ""], ids=repr)
    def test_a_path_that_names_no_component_is_refused_and_nothing_is_restored(
        self, isolatedPolicyKind: KindTable, path: str
    ) -> None:
        defineToyPolicy("counter_v1")
        study = counterStudy()

        with pytest.raises(ConfigError) as caught:
            study.restoreComponentStates({"policy": {"count": 9}, path: {"count": 1}})

        assert repr(path) in caught.value.message
        assert "'policy'" in caught.value.message
        assert caught.value.field_path == f"component_states.{path}"
        assert study.policy.imports == []  # type: ignore[attr-defined]

    def test_every_unknown_path_is_named(self, isolatedPolicyKind: KindTable) -> None:
        with pytest.raises(ConfigError) as caught:
            importComponentStates({"policy": toy()}, {"a": {}, "b": {}})

        assert "'a', 'b'" in caught.value.message

    @pytest.mark.parametrize(
        "state", ["exhausted", None, [1], 3], ids=["text", "null", "list", "number"]
    )
    def test_a_state_that_is_not_a_mapping_is_refused_before_anything_is_restored(
        self, isolatedPolicyKind: KindTable, state: JsonValue
    ) -> None:
        first, second = toy("first_v1"), toy("second_v1")

        with pytest.raises(ConfigError) as caught:
            importComponentStates(
                {"policy": first, "policy.design": second},
                {"policy": {"count": 1}, "policy.design": state},
            )

        assert caught.value.component == "policy 'second_v1'"
        assert caught.value.field_path == "component_states.policy.design"
        assert first.imports == []
        assert second.imports == []

    @pytest.mark.parametrize("states", [None, [("policy", {})]], ids=["none", "pairs"])
    def test_states_that_are_not_a_mapping_are_refused(
        self, isolatedPolicyKind: KindTable, states: Any
    ) -> None:
        with pytest.raises(ConfigError, match="mapping from path to state") as caught:
            importComponentStates({"policy": toy()}, states)

        assert caught.value.field_path == "component_states"

    def test_the_refusal_of_a_component_reaches_the_caller(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        defineToyPolicy("counter_v1")
        study = counterStudy()

        with pytest.raises(ConfigError, match="not a state of a counter"):
            study.restoreComponentStates({"policy": {"cursor": 1}})

    def test_a_stateless_policy_refuses_a_state_it_did_not_make(self) -> None:
        study = Study(problemOf(), maximize(), policy=RANDOM, seed=7)

        with pytest.raises(ConfigError, match="keeps no state") as caught:
            study.restoreComponentStates({"policy": {"count": 1}})

        assert caught.value.component == "policy 'random_policy_v1'"
