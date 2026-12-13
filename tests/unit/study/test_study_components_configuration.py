"""Unit tests for how a study holds its analyses and stopping criteria in its configuration
(roadmap task P7-11, specification 3.4, 5.11, 5.12, FR12, FR18, FR26).

What is tested: that a study stores the analyses it runs resolved, with every default written
out, also when the goal's defaults produced them; that `toConfig` and `fromConfig` are a fixed
point for each goal, with criteria and with analyses; that a change of what a goal proposes
does not change a study that was built before it; that the configuration survives JSON and
YAML files; and that a configured analysis or criterion that is wrong is refused with its
path.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from study_fakes import continuous, explore, levelSet, maximize, problemOf

from planexs.analyses.BestObservedConfig import BestObservedConfig
from planexs.analyses.BestPointResult import BestPointResult
from planexs.analyses.LevelSetEstimateConfig import LevelSetEstimateConfig
from planexs.analyses.LooCrossValidationConfig import LooCrossValidationConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.configFiles import dumpConfig, parseConfig
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.stopping.MaxTrialsConfig import MaxTrialsConfig
from planexs.study.Study import Study

RANDOM = {"type": "random_policy_v1"}


def best(**fields: Any) -> dict[str, Any]:
    """The resolved form of a `best_observed_v1` configuration, with the fields changed."""
    return {"type": "best_observed_v1", "respect_outcome_constraints": True, **fields}


def withData(study: Study, n: int = 5) -> Study:
    """Attaches `n` completed trials to the study and gives it back."""
    for i in range(1, n + 1):
        study.attach({"x": i / 10}, {"y": -((i / 10 - 0.5) ** 2)})
    return study


def studies() -> dict[str, Study]:
    """One study for each goal type, with an analysis and a criterion configured or not."""
    return {
        "optimize, defaults": Study(problemOf(), maximize("y"), policy=RANDOM, seed=1),
        "optimize, configured": Study(
            problemOf(),
            maximize("y"),
            policy=RANDOM,
            seed=1,
            analyses=[{"type": "best_observed_v1", "respect_outcome_constraints": False}],
            stopping=[{"type": "max_trials_v1", "n_trials": 20}],
        ),
        "pareto": Study(problemOf(*continuous("y", "z")), maximize("y", "z"), seed=1),
        "level set": Study(problemOf(), levelSet("y", 0.5), seed=1),
        "explore": Study(problemOf(), explore("y"), seed=1),
        "no analyses": Study(problemOf(), maximize("y"), policy=RANDOM, seed=1, analyses=[]),
    }


class TestWhatTheStudyStores:
    def test_the_goals_defaults_are_written_out_in_full(self) -> None:
        config = Study(problemOf(), maximize("y"), policy=RANDOM, seed=1).toConfig()

        assert config["analyses"] == [best()]

    def test_a_level_set_study_stores_the_level_set_estimate_with_every_default(self) -> None:
        config = Study(problemOf(), levelSet("y", 0.5), seed=1).toConfig()

        assert config["analyses"] == [toResolvedConfig(LevelSetEstimateConfig())]
        assert (
            len(config["analyses"][0]) > 1
        )  # more than a type: the defaults are materialized

    def test_an_explore_study_stores_the_leave_one_out_diagnostics_with_every_default(
        self,
    ) -> None:
        config = Study(problemOf(), explore("y"), seed=1).toConfig()

        assert config["analyses"] == [toResolvedConfig(LooCrossValidationConfig())]

    def test_a_pareto_study_stores_an_empty_list_because_its_goal_proposes_none_yet(
        self,
    ) -> None:
        study = Study(problemOf(*continuous("y", "z")), maximize("y", "z"), seed=1)

        assert study.toConfig()["analyses"] == []

    def test_an_empty_list_that_was_given_is_stored_as_given(self) -> None:
        study = Study(problemOf(), maximize("y"), policy=RANDOM, seed=1, analyses=[])

        assert study.toConfig()["analyses"] == []

    def test_the_analyses_that_were_given_replace_the_goals_and_get_their_defaults(
        self,
    ) -> None:
        study = Study(
            problemOf(),
            maximize("y"),
            policy=RANDOM,
            seed=1,
            analyses=[{"type": "best_posterior_mean_v1"}],
        )

        (stored,) = study.toConfig()["analyses"]

        assert stored["type"] == "best_posterior_mean_v1"
        assert stored["candidates"] == "observed" and stored["n_candidates"] == 1024

    def test_validated_configuration_objects_are_stored_as_they_would_be_from_a_mapping(
        self,
    ) -> None:
        by_object = Study(
            problemOf(),
            maximize("y"),
            policy=RANDOM,
            seed=1,
            analyses=[BestObservedConfig(respect_outcome_constraints=False)],
            stopping=[MaxTrialsConfig(n_trials=9)],
        )
        by_mapping = Study(
            problemOf(),
            maximize("y"),
            policy=RANDOM,
            seed=1,
            analyses=[best(respect_outcome_constraints=False)],
            stopping=[{"type": "max_trials_v1", "n_trials": 9}],
        )

        assert by_object.toConfig() == by_mapping.toConfig()

    def test_the_stopping_criteria_are_stored_in_order_with_their_settings(self) -> None:
        study = Study(
            problemOf(),
            maximize("y"),
            policy=RANDOM,
            seed=1,
            stopping=[
                {"type": "max_trials_v1", "n_trials": 40},
                {"type": "max_trials_v1", "n_trials": 10},
            ],
        )

        assert study.toConfig()["stopping"] == [
            {"type": "max_trials_v1", "n_trials": 40},
            {"type": "max_trials_v1", "n_trials": 10},
        ]

    def test_a_study_with_no_criterion_stores_an_empty_list(self) -> None:
        assert (
            Study(problemOf(), maximize("y"), policy=RANDOM, seed=1).toConfig()["stopping"]
            == []
        )

    def test_the_arguments_that_were_given_are_not_modified(self) -> None:
        analyses = [{"type": "best_observed_v1"}]
        stopping = [{"type": "max_trials_v1", "n_trials": 5}]

        Study(
            problemOf(),
            maximize("y"),
            policy=RANDOM,
            seed=1,
            analyses=analyses,
            stopping=stopping,
        )

        assert analyses == [{"type": "best_observed_v1"}]
        assert stopping == [{"type": "max_trials_v1", "n_trials": 5}]

    def test_nothing_the_caller_holds_can_change_what_the_study_stores(self) -> None:
        study = Study(problemOf(), maximize("y"), policy=RANDOM, seed=1)

        first = study.toConfig()
        first["analyses"].append({"type": "edited"})
        first["stopping"].append({"type": "edited"})

        assert study.toConfig()["analyses"] == [best()]
        assert study.toConfig()["stopping"] == []


class TestAFixedPoint:
    @pytest.mark.parametrize("name", sorted(studies()))
    def test_to_config_from_config_to_config_is_the_same_dictionary(self, name: str) -> None:
        config = studies()[name].toConfig()

        assert Study.fromConfig(config).toConfig() == config

    @pytest.mark.parametrize("name", sorted(studies()))
    def test_the_configuration_is_json_compatible(self, name: str) -> None:
        config = studies()[name].toConfig()

        assert json.loads(json.dumps(config)) == config

    @pytest.mark.parametrize("form", ["json", "yaml"])
    def test_a_file_a_study_wrote_builds_a_study_with_the_same_configuration(
        self, form: str, tmp_path: Path
    ) -> None:
        study = studies()["optimize, configured"]
        path = tmp_path / f"study.{form}"
        path.write_text(dumpConfig(study.toConfig(), form), encoding="utf-8")  # type: ignore[arg-type]

        rebuilt = Study.fromConfig(parseConfig(path.read_text(encoding="utf-8"), form))  # type: ignore[arg-type]

        assert rebuilt.toConfig() == study.toConfig()

    def test_the_rebuilt_study_runs_the_same_analyses_and_criteria(self) -> None:
        study = withData(studies()["optimize, configured"])
        rebuilt = withData(Study.fromConfig(study.toConfig()))

        assert rebuilt.analyze() == study.analyze()
        assert rebuilt.shouldStop() == study.shouldStop()

    def test_a_study_built_from_a_configuration_that_lists_none_runs_none(self) -> None:
        config = studies()["no analyses"].toConfig()

        assert Study.fromConfig(config).analyze() == ()


class TestWhatAGoalProposesIsNotWhatAStoredStudyMeans:
    def test_a_later_change_of_the_defaults_does_not_alter_a_study_built_from_its_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The study is stored while the goal proposes `best_observed_v1`. A later release
        # makes the goal propose nothing. The stored study still runs what it stored; a new
        # one gets the new defaults.
        stored = withData(Study(problemOf(), maximize("y"), policy=RANDOM, seed=1)).toConfig()
        monkeypatch.setattr(OptimizeGoal, "defaultAnalyses", lambda self: [])

        rebuilt = withData(Study.fromConfig(stored))
        fresh = withData(Study(problemOf(), maximize("y"), policy=RANDOM, seed=1))

        (result,) = rebuilt.analyze()
        assert isinstance(result, BestPointResult)
        assert fresh.analyze() == ()

    def test_the_stored_list_is_taken_at_construction_not_when_the_analysis_runs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = withData(Study(problemOf(), maximize("y"), policy=RANDOM, seed=1))
        monkeypatch.setattr(OptimizeGoal, "defaultAnalyses", lambda self: [])

        assert len(study.analyze()) == 1


class TestAWrongConfiguration:
    def test_an_unknown_analysis_carries_the_position_and_lists_the_names(self) -> None:
        with pytest.raises(ConfigError) as raised:
            Study(
                problemOf(),
                maximize("y"),
                policy=RANDOM,
                seed=1,
                analyses=[{"type": "best_observed_v1"}, {"type": "best_obseved_v1"}],
            )

        assert raised.value.field_path == "analyses[1].type"
        assert "best_observed_v1" in str(raised.value)

    def test_a_wrong_setting_of_an_analysis_is_named(self) -> None:
        with pytest.raises(ConfigError) as raised:
            Study(
                problemOf(),
                maximize("y"),
                policy=RANDOM,
                seed=1,
                analyses=[{"type": "best_posterior_mean_v1", "n_candidates": 0}],
            )

        assert raised.value.field_path == "analyses[0].n_candidates"

    @pytest.mark.parametrize("given", ["best_observed_v1", {"type": "best_observed_v1"}, 3])
    def test_analyses_that_are_not_a_list_are_refused(self, given: Any) -> None:
        with pytest.raises(ConfigError) as raised:
            Study(problemOf(), maximize("y"), policy=RANDOM, seed=1, analyses=given)

        assert raised.value.field_path == "analyses"

    def test_a_wrong_configuration_file_is_refused_with_the_path_through_from_config(
        self,
    ) -> None:
        config = studies()["optimize, defaults"].toConfig()
        config["stopping"] = [{"type": "max_trials_v1", "n_trials": 0}]

        with pytest.raises(ConfigError) as raised:
            Study.fromConfig(config)

        assert raised.value.field_path == "stopping[0].n_trials"

    def test_a_configuration_that_leaves_the_analyses_out_takes_the_defaults_of_its_goal(
        self,
    ) -> None:
        config = studies()["explore"].toConfig()
        del config["analyses"]

        rebuilt = Study.fromConfig(config)

        assert rebuilt.toConfig()["analyses"] == [toResolvedConfig(LooCrossValidationConfig())]

    def test_a_configuration_that_says_null_takes_them_too(self) -> None:
        config = studies()["optimize, defaults"].toConfig()
        config["analyses"] = None

        assert Study.fromConfig(config).toConfig()["analyses"] == [best()]
