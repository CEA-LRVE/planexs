"""Unit tests for `Study.save` and `Study.load` (roadmap task P8-07, specification 5.11, FR11,
FR12; ADR-0014).

What is tested, in the order of the card: that a study saved and loaded again has an equal
resolved configuration, an equal history and an equal ask counter, through both repositories;
that a loaded study still accepts `tell` (and `fail` and `abandon`) for the trials that were
pending when it was saved; and that a document that names a component that is not registered
here is refused, naming the component and its plugin, before anything is built. Then what the
snapshot holds and what is restored without being replayed (the state of the policy, the
recipe position, the reproducibility record, the stored analyses), that a loaded study goes on
as the saved one would have, and every way a document can be refused.

The repositories are the real ones. The study is the default one (the real composed policy, in
its design phase) or one driven by a stateful policy of the tests.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from study_fakes import maximize, problemOf
from study_persistence_fakes import (
    REPOSITORIES,
    busyStudy,
    defineStatefulPolicy,
    repositoryOf,
    statefulStudy,
)

from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.core.TrialStateError import TrialStateError
from planexs.domain.TrialState import TrialState
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.formatVersion import CURRENT_FORMAT_VERSION
from planexs.study.Study import Study


@pytest.fixture(params=REPOSITORIES)
def repository(request: pytest.FixtureRequest, tmp_path: Path) -> AbstractRepository[Any]:
    """A new repository of each registered kind in turn."""
    return repositoryOf(request.param, tmp_path)


def roundTrip(study: Study, repository: AbstractRepository[Any]) -> Study:
    """Saves the study and loads it again from the same repository."""
    study.save(repository)
    return Study.load(repository)


class TestTheDoneWhenBoxes:
    """The two boxes of the card, on a study in which every kind of thing has happened."""

    def test_the_resolved_configuration_is_equal(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = busyStudy()
        assert roundTrip(study, repository).toConfig() == study.toConfig()

    def test_the_history_is_equal(self, repository: AbstractRepository[Any]) -> None:
        study = busyStudy()
        loaded = roundTrip(study, repository)
        assert loaded.trials() == study.trials()
        assert len(loaded.trials()) == 7

    def test_the_ask_counter_is_equal(self, repository: AbstractRepository[Any]) -> None:
        study = busyStudy()
        assert study.ask_count == 2
        assert roundTrip(study, repository).ask_count == 2

    def test_the_version_of_the_history_is_equal(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = busyStudy()
        assert roundTrip(study, repository).history_version == study.history_version

    def test_a_pending_trial_is_still_pending_and_can_be_told(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = busyStudy()
        (pending,) = [t for t in study.trials() if t.state is TrialState.pending]
        loaded = roundTrip(study, repository)

        told = loaded.tell(pending.id, {"y": 5.0})

        assert told.state is TrialState.completed
        assert dict(told.observation.values) == {"y": 5.0}  # type: ignore[union-attr]
        assert loaded.trials()[pending.id] == told
        assert study.trials()[pending.id].state is TrialState.pending  # the saved one is alone

    def test_a_pending_trial_can_also_be_failed_or_abandoned(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = Study(problemOf(), maximize(), seed=3)
        a, b = study.ask(2)
        loaded = roundTrip(study, repository)

        assert loaded.fail(a.id, "broke").state is TrialState.failed
        assert loaded.abandon(b.id).state is TrialState.abandoned

    def test_a_trial_that_was_settled_stays_settled(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = busyStudy()
        loaded = roundTrip(study, repository)
        with pytest.raises(TrialStateError):
            loaded.tell(0, {"y": 9.0})  # trial 0 was told before the study was saved

    def test_a_document_that_names_a_missing_plugin_component_is_refused(self) -> None:
        # The study was saved where a plugin provided a policy; it is loaded where it does not.
        repository = repositoryOf("memory_v1", Path("."))
        busyStudy().save(repository)
        document = repository.readDocument()
        document["policy"]["type"] = "ghost_v1"
        document["manifest"] = [
            entry for entry in document["manifest"] if entry["kind"] != "policy"
        ] + [
            {
                "kind": "policy",
                "name": "ghost_v1",
                "plugin": {"distribution": "planexs-extras", "version": "1.4.0"},
            }
        ]
        repository.writeDocument(document)

        with pytest.raises(RegistryError) as caught:
            Study.load(repository)

        text = str(caught.value)
        assert "policy 'ghost_v1': provided by the plugin planexs-extras 1.4.0" in text
        assert "which is not installed here" in text
        assert "loadPlugins()" in text
        assert caught.value.component == "policy 'ghost_v1'"


class TestWhatIsStored:
    """What the snapshot holds of the study."""

    def test_the_name_is_stored(self, repository: AbstractRepository[Any]) -> None:
        assert roundTrip(busyStudy(), repository).name == "campaign"

    def test_a_study_with_no_name_has_none_after_a_load(
        self, repository: AbstractRepository[Any]
    ) -> None:
        loaded = roundTrip(Study(problemOf(), maximize(), seed=1), repository)
        assert loaded.name is None

    def test_the_seed_is_stored(self, repository: AbstractRepository[Any]) -> None:
        loaded = roundTrip(busyStudy(), repository)
        assert loaded.seed == 11
        assert loaded.toConfig()["seed"] == 11

    def test_a_seed_that_was_drawn_is_stored_and_kept(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = Study(problemOf(), maximize())  # no seed: the entropy is drawn
        loaded = roundTrip(study, repository)
        assert loaded.seed == study.seed
        assert loaded.reproducibility.seed_entropy == study.seed
        assert loaded.reproducibility.random_seed is None

    def test_a_seed_that_was_given_is_recorded_as_given(
        self, repository: AbstractRepository[Any]
    ) -> None:
        loaded = roundTrip(busyStudy(), repository)
        assert loaded.reproducibility.random_seed == 11
        assert loaded.reproducibility.seed_entropy == 11

    def test_the_policy_chosen_by_a_recipe_is_stored_with_its_position(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = Study(problemOf(), maximize(), seed=1)
        assert study.recipe_position == 0
        loaded = roundTrip(study, repository)
        assert loaded.recipe_position == 0
        assert loaded.describe()["policy"]["origin"] == "recipe"
        assert loaded.describe() == study.describe()

    def test_a_policy_that_was_given_is_stored_as_given(
        self, repository: AbstractRepository[Any]
    ) -> None:
        random = {"type": "random_policy_v1", "design": {"type": "sobol_v1", "n_points": 4}}
        loaded = roundTrip(Study(problemOf(), maximize(), policy=random, seed=1), repository)
        assert loaded.recipe_position is None
        assert loaded.describe()["policy"]["origin"] == "given"

    def test_a_policy_that_has_no_state_is_not_given_one(
        self, repository: AbstractRepository[Any]
    ) -> None:
        loaded = roundTrip(
            Study(problemOf(), maximize(), seed=1, policy=_random()), repository
        )
        assert repository.readDocument()["component_states"] == {}
        assert loaded.componentStates() == {}

    def test_the_runtime_settings_and_the_parameterization_check_are_stored(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = Study(
            problemOf(),
            maximize(),
            seed=1,
            runtime={"dtype": "float32"},
            parameterization_check={"grid_tolerance": 1e-3},
        )
        loaded = roundTrip(study, repository)
        assert loaded.runtime.dtype == "float32"
        assert loaded.parameterization_check.grid_tolerance == 1e-3
        assert loaded.toConfig() == study.toConfig()

    def test_the_reproducibility_record_is_the_one_of_the_study(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = busyStudy()
        loaded = roundTrip(study, repository)
        assert loaded.reproducibility == study.reproducibility

    def test_the_metadata_of_a_suggestion_is_stored_with_its_trial(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = Study(problemOf(), maximize(), seed=2)
        study.ask(2)
        loaded = roundTrip(study, repository)
        assert dict(loaded.trials()[0].metadata) == dict(study.trials()[0].metadata)
        assert "phase" in loaded.trials()[0].metadata

    def test_every_state_of_a_trial_is_stored(
        self, repository: AbstractRepository[Any]
    ) -> None:
        loaded = roundTrip(busyStudy(), repository)
        assert [t.state for t in loaded.trials()] == [
            TrialState.completed,
            TrialState.completed,
            TrialState.failed,
            TrialState.abandoned,
            TrialState.pending,
            TrialState.completed,
            TrialState.failed,
        ]
        assert loaded.trials()[2].reason == "the instrument stopped"
        assert dict(loaded.trials()[1].observation.noise_std) == {"y": 0.25}  # type: ignore[union-attr]

    def test_an_empty_study_is_stored(self, repository: AbstractRepository[Any]) -> None:
        study = Study(problemOf(), maximize(), seed=1)
        loaded = roundTrip(study, repository)
        assert loaded.trials() == ()
        assert loaded.ask_count == 0
        assert loaded.toConfig() == study.toConfig()


class TestTheFileIsInspectable:
    """The json file is one document, in the order of the specification."""

    def test_the_document_has_the_fields_of_the_format_in_order(self, tmp_path: Path) -> None:
        path = tmp_path / "study.json"
        busyStudy().save({"type": "json_v1", "path": str(path)})
        document = json.loads(path.read_text(encoding="utf-8"))
        assert list(document) == [
            "format_version",
            "name",
            "problem",
            "goal",
            "policy",
            "analyses",
            "stopping",
            "runtime",
            "parameterization_check",
            "recipe_position",
            "trials",
            "history_version",
            "ask_count",
            "component_states",
            "reproducibility",
            "manifest",
        ]
        assert document["format_version"] == CURRENT_FORMAT_VERSION
        assert document["name"] == "campaign"
        assert document["ask_count"] == 2
        assert len(document["trials"]) == 7

    def test_the_configuration_is_written_resolved(self, tmp_path: Path) -> None:
        path = tmp_path / "study.json"
        busyStudy().save({"type": "json_v1", "path": str(path)})
        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["policy"]["type"] == "composed_v1"
        assert document["policy"]["design"]["type"] == "sobol_v1"
        assert "n_points" in document["policy"]["design"]
        assert document["goal"]["type"] == "optimize_v1"

    def test_the_manifest_lists_the_components_in_use(self, tmp_path: Path) -> None:
        path = tmp_path / "study.json"
        busyStudy().save({"type": "json_v1", "path": str(path)})
        document = json.loads(path.read_text(encoding="utf-8"))
        names = {(entry["kind"], entry["name"]) for entry in document["manifest"]}
        assert {
            ("goal", "optimize_v1"),
            ("policy", "composed_v1"),
            ("analysis", "best_observed_v1"),
            ("parameter", "range"),
            ("outcome_kind", "continuous"),
        } <= names
        assert all(entry["plugin"] is None for entry in document["manifest"])


class TestSavingChangesNothing:
    """Saving only reads the study."""

    def test_the_study_is_the_same_after_it_is_saved(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = busyStudy()
        before = (study.toConfig(), study.trials(), study.history_version, study.ask_count)
        study.save(repository)
        assert (
            study.toConfig(),
            study.trials(),
            study.history_version,
            study.ask_count,
        ) == before

    def test_the_study_goes_on_after_it_was_saved(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = busyStudy()
        study.save(repository)
        assert study.ask(1)[0].id == 7

    def test_saving_twice_writes_the_same_document(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = busyStudy()
        study.save(repository)
        first = repository.readDocument()
        study.save(repository)
        assert repository.readDocument() == first

    def test_a_study_that_was_loaded_and_saved_again_writes_the_same_document(
        self, repository: AbstractRepository[Any]
    ) -> None:
        busyStudy().save(repository)
        first = repository.readDocument()
        Study.load(repository).save(repository)
        assert repository.readDocument() == first


class TestAStudyThatGoesOn:
    """A loaded study is the saved one, continued."""

    def test_the_next_ask_is_what_the_saved_study_would_have_asked(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = Study(problemOf(), maximize(), seed=5)
        study.ask(2)
        loaded = roundTrip(study, repository)

        original_next = study.ask(2)
        loaded_next = loaded.ask(2)

        assert [dict(t.parameters) for t in loaded_next] == [
            dict(t.parameters) for t in original_next
        ]
        assert [t.id for t in loaded_next] == [2, 3]

    def test_the_ask_counter_decides_the_next_points(
        self, repository: AbstractRepository[Any]
    ) -> None:
        # A control: a study that had not asked yet draws from the first ask index, and gets
        # other points than a study that had asked once. If the counter were not restored the
        # test above would not tell it from this one.
        study = Study(problemOf(), maximize(), seed=5)
        study.ask(2)
        loaded = roundTrip(study, repository)
        fresh = Study(problemOf(), maximize(), seed=5)

        assert [dict(t.parameters) for t in loaded.ask(2)] != [
            dict(t.parameters) for t in fresh.ask(2)
        ]
        assert loaded.ask_count == 2

    def test_a_loaded_study_keeps_counting_the_asks(
        self, repository: AbstractRepository[Any]
    ) -> None:
        loaded = roundTrip(busyStudy(), repository)
        loaded.ask(1)
        assert loaded.ask_count == 3

    def test_the_version_goes_on_from_where_it_was(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = busyStudy()
        loaded = roundTrip(study, repository)
        before = loaded.history_version
        loaded.ask(1)
        assert loaded.history_version == before + 1

    def test_the_two_studies_are_independent(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = busyStudy()
        loaded = roundTrip(study, repository)
        loaded.ask(2)
        assert len(study.trials()) == 7
        assert len(loaded.trials()) == 9

    def test_two_loads_are_two_studies(self, repository: AbstractRepository[Any]) -> None:
        busyStudy().save(repository)
        a, b = Study.load(repository), Study.load(repository)
        a.ask(1)
        assert len(b.trials()) == 7

    def test_the_default_analyses_that_were_stored_are_run_after_a_load(
        self, repository: AbstractRepository[Any]
    ) -> None:
        loaded = roundTrip(busyStudy(), repository)
        (best,) = loaded.analyze()
        assert best.analysis == "best_observed_v1"
        assert best.trial_id == 1  # the told trial with the highest yield, 3.0

    def test_a_surrogate_can_be_fitted_from_the_restored_history(
        self, repository: AbstractRepository[Any]
    ) -> None:
        # The history is what the surrogate is derived from: it is not stored (ADR-0014).
        study = Study(problemOf(), maximize(), seed=4)
        for index, trial in enumerate(study.ask(5)):
            study.tell(trial.id, {"y": float(index)})
        loaded = roundTrip(study, repository)
        prediction = loaded.surrogate().predict([{"x": 0.5}])
        assert prediction.outcomes == ("y",)


class TestTheStateOfThePolicy:
    """What a component keeps of its own is stored and given back, and nothing is replayed."""

    @pytest.fixture(autouse=True)
    def registered(self, isolatedPolicyKind: KindTable) -> None:
        defineStatefulPolicy()

    def drivenStudy(self) -> Study:
        study = statefulStudy(seed=3)
        trials = study.ask(3)
        study.tell(trials[0].id, {"y": 1.0})
        study.fail(trials[1].id, "broke")
        study.attach({"x": 0.5}, {"y": 2.0})
        return study

    def test_the_state_is_stored_under_the_path_of_the_policy(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = self.drivenStudy()
        study.save(repository)
        assert repository.readDocument()["component_states"] == {
            "policy": {"issued": 3, "changes": 6}
        }

    def test_the_state_comes_back(self, repository: AbstractRepository[Any]) -> None:
        study = self.drivenStudy()
        loaded = roundTrip(study, repository)
        assert loaded.policy.issued == 3  # type: ignore[attr-defined]
        assert loaded.policy.changes == 6  # type: ignore[attr-defined]
        assert loaded.policy.imports == [{"issued": 3, "changes": 6}]  # type: ignore[attr-defined]

    def test_the_history_is_not_replayed_to_the_policy(
        self, repository: AbstractRepository[Any]
    ) -> None:
        # Told again, the policy would count its six changes twice.
        loaded = roundTrip(self.drivenStudy(), repository)
        assert loaded.policy.heard == []  # type: ignore[attr-defined]
        assert loaded.policy.changes == 6  # type: ignore[attr-defined]

    def test_the_policy_goes_on_from_its_state(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = self.drivenStudy()
        loaded = roundTrip(study, repository)
        # The point the saved study would suggest next, and not the first one again.
        assert dict(loaded.ask(1)[0].parameters) == {"x": 0.04}
        assert dict(study.ask(1)[0].parameters) == {"x": 0.04}

    def test_the_policy_is_told_of_what_happens_after_a_load(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = statefulStudy(seed=3)
        (trial,) = study.ask(1)
        loaded = roundTrip(study, repository)

        told = loaded.tell(trial.id, {"y": 4.0})

        (heard,) = loaded.policy.heard  # type: ignore[attr-defined]
        assert heard == (told, TrialState.pending)
        assert loaded.policy.changes == 2  # type: ignore[attr-defined]  # one before, one after

    def test_a_state_filed_under_a_component_that_does_not_exist_is_refused(
        self, repository: AbstractRepository[Any]
    ) -> None:
        self.drivenStudy().save(repository)
        document = repository.readDocument()
        document["component_states"]["policy.kernel"] = {"x": 1}
        repository.writeDocument(document)
        with pytest.raises(ConfigError, match=r"policy\.kernel"):
            Study.load(repository)


def _random() -> dict[str, Any]:
    return {"type": "random_policy_v1", "design": {"type": "sobol_v1", "n_points": 4}}


class TestStoredAnalysesAndStopping:
    """What the study runs is what was stored, and is not asked of the goal again."""

    def test_analyses_that_were_given_are_stored_and_restored(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = Study(
            problemOf(),
            maximize(),
            seed=1,
            analyses=[{"type": "best_observed_v1"}, {"type": "best_posterior_mean_v1"}],
        )
        loaded = roundTrip(study, repository)
        assert [a["type"] for a in loaded.toConfig()["analyses"]] == [
            "best_observed_v1",
            "best_posterior_mean_v1",
        ]
        assert loaded.toConfig() == study.toConfig()

    def test_a_study_with_no_analysis_has_none_after_a_load(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = Study(problemOf(), maximize(), seed=1, analyses=[])
        loaded = roundTrip(study, repository)
        assert loaded.toConfig()["analyses"] == []
        assert loaded.analyze() == ()

    def test_the_default_analyses_of_the_goal_are_not_asked_again(
        self, repository: AbstractRepository[Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The goal of a later release may propose other analyses: what a goal proposes is not
        # part of what a stored study means.
        study = Study(problemOf(), maximize(), seed=1)
        study.save(repository)
        monkeypatch.setattr(type(study.goal), "defaultAnalyses", lambda self: [])
        loaded = Study.load(repository)
        assert [a["type"] for a in loaded.toConfig()["analyses"]] == ["best_observed_v1"]

    def test_the_stopping_criteria_are_stored_and_restored(
        self, repository: AbstractRepository[Any]
    ) -> None:
        study = Study(
            problemOf(),
            maximize(),
            seed=1,
            stopping=[{"type": "max_trials_v1", "n_trials": 2}],
        )
        loaded = roundTrip(study, repository)
        assert [s["type"] for s in loaded.toConfig()["stopping"]] == ["max_trials_v1"]
        assert not loaded.shouldStop().stop
        loaded.attach({"x": 0.1}, {"y": 1.0})
        loaded.attach({"x": 0.2}, {"y": 2.0})
        assert loaded.shouldStop().stop


class TestWhatTheLoadReports:
    """A difference of environment is information, never a failure."""

    def test_a_study_that_was_built_has_no_differences(self) -> None:
        assert busyStudy().environment_differences == ()

    def test_a_study_loaded_into_the_environment_that_made_it_has_none(
        self, repository: AbstractRepository[Any]
    ) -> None:
        assert roundTrip(busyStudy(), repository).environment_differences == ()

    def test_a_different_version_is_logged_and_kept(
        self, repository: AbstractRepository[Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        busyStudy().save(repository)
        document = repository.readDocument()
        document["reproducibility"]["library_versions"]["torch"] = "0.0.1"
        repository.writeDocument(document)

        with caplog.at_level(logging.WARNING):
            loaded = Study.load(repository)

        (difference,) = loaded.environment_differences
        assert difference.package == "torch"
        assert difference.saved == "0.0.1"
        assert "torch" in caplog.text
        assert len(loaded.trials()) == 7  # the load went through
        assert loaded.toConfig() == busyStudy().toConfig()

    def test_the_record_of_the_study_is_not_replaced_by_the_environment_that_loaded_it(
        self, repository: AbstractRepository[Any]
    ) -> None:
        busyStudy().save(repository)
        document = repository.readDocument()
        document["reproducibility"]["library_versions"]["torch"] = "0.0.1"
        repository.writeDocument(document)
        loaded = Study.load(repository)
        assert loaded.reproducibility.library_versions["torch"] == "0.0.1"


class TestARepositoryIsNamed:
    """A study is saved to a component, and the study picks no medium on its own."""

    def test_a_mapping_with_the_type_of_a_repository_is_enough(self, tmp_path: Path) -> None:
        target = {"type": "json_v1", "path": str(tmp_path / "s.json")}
        study = busyStudy()
        study.save(target)
        assert Study.load(target).toConfig() == study.toConfig()

    def test_a_validated_configuration_is_enough(self, tmp_path: Path) -> None:
        from planexs.persistence.JsonRepositoryConfig import JsonRepositoryConfig

        target = JsonRepositoryConfig(path=str(tmp_path / "s.json"))
        study = busyStudy()
        study.save(target)
        assert Study.load(target).toConfig() == study.toConfig()

    @pytest.mark.parametrize("bad", ["study.json", Path("study.json")])
    def test_a_path_is_not_a_repository_and_the_error_says_what_to_give(
        self, bad: object
    ) -> None:
        with pytest.raises(ConfigError, match="json_v1") as caught:
            busyStudy().save(bad)  # type: ignore[arg-type]
        assert caught.value.field_path == "repository"
        with pytest.raises(ConfigError, match="json_v1"):
            Study.load(bad)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad", [None, 3, ["json_v1"]])
    def test_what_is_neither_a_repository_nor_its_configuration_is_refused(
        self, bad: object
    ) -> None:
        with pytest.raises(ConfigError, match="repository"):
            busyStudy().save(bad)  # type: ignore[arg-type]

    def test_an_unknown_repository_type_lists_the_registered_ones(self) -> None:
        with pytest.raises(ConfigError, match="json_v1") as caught:
            busyStudy().save({"type": "sql_v1"})
        assert "memory_v1" in str(caught.value)

    def test_a_mistake_in_the_settings_is_reported_with_its_path(self) -> None:
        with pytest.raises(ConfigError, match=r"repository\.path"):
            busyStudy().save({"type": "json_v1"})


class TestADocumentThatIsRefused:
    """Every way a document can be wrong is a named error, and nothing is built."""

    def saved(self, repository: AbstractRepository[Any]) -> dict[str, Any]:
        busyStudy().save(repository)
        document: dict[str, Any] = repository.readDocument()
        return copy.deepcopy(document)

    def test_nothing_stored_is_refused_with_the_medium_named(self) -> None:
        repository = repositoryOf("memory_v1", Path("."))
        with pytest.raises(ConfigError, match="memory"):
            Study.load(repository)

    def test_a_missing_file_is_refused_with_its_path(self, tmp_path: Path) -> None:
        path = tmp_path / "absent.json"
        with pytest.raises(ConfigError, match=r"absent\.json"):
            Study.load({"type": "json_v1", "path": str(path)})

    def test_a_newer_format_is_refused_naming_both_versions(
        self, repository: AbstractRepository[Any]
    ) -> None:
        document = self.saved(repository)
        document["format_version"] = CURRENT_FORMAT_VERSION + 1
        repository.writeDocument(document)
        with pytest.raises(ConfigError) as caught:
            Study.load(repository)
        assert str(CURRENT_FORMAT_VERSION + 1) in str(caught.value)
        assert str(CURRENT_FORMAT_VERSION) in str(caught.value)

    def test_a_snapshot_of_0_1_0_is_refused_as_such(
        self, repository: AbstractRepository[Any]
    ) -> None:
        repository.writeDocument({"search_space": {}, "backend_state": {}})
        with pytest.raises(ConfigError, match=r"0\.1\.0"):
            Study.load(repository)

    def test_a_missing_field_is_refused_with_its_name(
        self, repository: AbstractRepository[Any]
    ) -> None:
        document = self.saved(repository)
        del document["ask_count"]
        repository.writeDocument(document)
        with pytest.raises(ConfigError, match="ask_count"):
            Study.load(repository)

    def test_a_goal_that_does_not_fit_the_problem_is_refused(
        self, repository: AbstractRepository[Any]
    ) -> None:
        document = self.saved(repository)
        document["goal"]["outcomes"] = {"gone": "maximize"}
        repository.writeDocument(document)
        with pytest.raises(ConfigError, match="gone"):
            Study.load(repository)

    def test_a_configuration_field_that_does_not_validate_is_reported_with_its_path(
        self, repository: AbstractRepository[Any]
    ) -> None:
        document = self.saved(repository)
        document["policy"]["design"]["n_points"] = 0
        repository.writeDocument(document)
        with pytest.raises(ConfigError, match=r"policy\.design\.n_points"):
            Study.load(repository)

    def test_a_policy_that_this_environment_cannot_run_is_refused_by_the_check(
        self, repository: AbstractRepository[Any]
    ) -> None:
        document = self.saved(repository)
        document["problem"]["outcomes"].append({"name": "label", "type": "binary"})
        for trial in document["trials"]:
            if trial["observation"] is not None:
                trial["observation"]["values"]["label"] = 1.0
        repository.writeDocument(document)
        with pytest.raises((CompatibilityError, ConfigError)):
            Study.load(repository)

    def test_a_trial_that_the_problem_refuses_is_named(
        self, repository: AbstractRepository[Any]
    ) -> None:
        document = self.saved(repository)
        document["trials"][3]["parameters"]["x"] = 7.5
        repository.writeDocument(document)
        with pytest.raises(ConfigError) as caught:
            Study.load(repository)
        assert caught.value.field_path == "trials[3].parameters"
        assert "trial 3" in str(caught.value)

    def test_an_observation_that_misses_an_outcome_is_named(
        self, repository: AbstractRepository[Any]
    ) -> None:
        document = self.saved(repository)
        document["trials"][0]["observation"]["values"] = {"z": 1.0}
        repository.writeDocument(document)
        with pytest.raises(ConfigError) as caught:
            Study.load(repository)
        assert caught.value.field_path == "trials[0].observation"
        assert "'y'" in str(caught.value)

    def test_a_history_version_that_the_trials_cannot_have_is_refused(
        self, repository: AbstractRepository[Any]
    ) -> None:
        document = self.saved(repository)
        document["history_version"] = 1
        repository.writeDocument(document)
        with pytest.raises(ConfigError, match="history_version"):
            Study.load(repository)

    def test_a_manifest_entry_for_a_missing_component_is_found_before_anything_else(
        self, repository: AbstractRepository[Any]
    ) -> None:
        # Also wrong: the goal. The missing component is reported first, as ADR-0014 says.
        document = self.saved(repository)
        document["goal"]["outcomes"] = {"gone": "maximize"}
        document["manifest"].append({"kind": "analysis", "name": "ghost_v1", "plugin": None})
        repository.writeDocument(document)
        with pytest.raises(RegistryError, match="ghost_v1"):
            Study.load(repository)
