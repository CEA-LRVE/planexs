"""Unit tests for `buildSnapshot` (roadmap task P8-07, specification 5.11; ADR-0014).

What is tested: the document holds the parts it was given, as the study holds them; the
configuration is written resolved, with every default; the manifest lists the registered
components in use; the order of the analyses and the criteria is kept; the document is plain
JSON data; a part that JSON cannot hold is refused when the document is built; and building
changes nothing.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from pydantic import ValidationError
from study_persistence_fakes import busyStudy

from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.persistence.formatVersion import CURRENT_FORMAT_VERSION
from planexs.persistence.Snapshot import Snapshot
from planexs.study.buildSnapshot import buildSnapshot
from planexs.study.Study import Study


def partsOf(study: Study) -> dict[str, Any]:
    """The arguments of `buildSnapshot`, as the study holds them."""
    return {
        "name": study.name,
        "problem": study.problem,
        "goal": study.goal,
        "policy": study._resolved_policy,
        "analyses": study._analyses,
        "stopping": study._stopping,
        "runtime": study.runtime,
        "parameterization_check": study.parameterization_check,
        "recipe_position": study.recipe_position,
        "trials": study.trials(),
        "history_version": study.history_version,
        "ask_count": study.ask_count,
        "component_states": study.componentStates(),
        "reproducibility": study.reproducibility,
    }


class TestTheDocument:
    """What it holds."""

    def test_it_is_a_snapshot_in_the_current_format(self) -> None:
        snapshot = buildSnapshot(**partsOf(busyStudy()))
        assert isinstance(snapshot, Snapshot)
        assert snapshot.format_version == CURRENT_FORMAT_VERSION

    def test_it_holds_the_parts_it_was_given(self) -> None:
        study = busyStudy()
        snapshot = buildSnapshot(**partsOf(study))
        assert snapshot.name == "campaign"
        assert snapshot.problem == study.problem
        assert snapshot.runtime == study.runtime
        assert snapshot.parameterization_check == study.parameterization_check
        assert snapshot.recipe_position == study.recipe_position == 0
        assert snapshot.trials == study.trials()
        assert snapshot.history_version == study.history_version
        assert snapshot.ask_count == 2
        assert snapshot.reproducibility == study.reproducibility

    def test_the_configuration_is_written_resolved(self) -> None:
        study = busyStudy()
        snapshot = buildSnapshot(**partsOf(study))
        config = study.toConfig()
        assert snapshot.goal == config["goal"]
        assert snapshot.policy == config["policy"]
        assert list(snapshot.analyses) == config["analyses"]
        assert list(snapshot.stopping) == config["stopping"]
        assert snapshot.policy["design"]["n_points"] >= 1

    def test_the_goal_and_the_policy_are_what_toresolvedconfig_writes(self) -> None:
        study = busyStudy()
        snapshot = buildSnapshot(**partsOf(study))
        assert snapshot.goal == toResolvedConfig(study.goal.config)
        assert snapshot.policy == toResolvedConfig(study._resolved_policy.config)

    def test_the_order_of_the_analyses_and_the_criteria_is_kept(self) -> None:
        study = Study(
            busyStudy().problem,
            busyStudy().goal,
            seed=1,
            analyses=[{"type": "best_posterior_mean_v1"}, {"type": "best_observed_v1"}],
            stopping=[
                {"type": "no_improvement_v1", "window": 3},
                {"type": "max_trials_v1", "n_trials": 9},
            ],
        )
        snapshot = buildSnapshot(**partsOf(study))
        assert [a["type"] for a in snapshot.analyses] == [
            "best_posterior_mean_v1",
            "best_observed_v1",
        ]
        assert [s["type"] for s in snapshot.stopping] == ["no_improvement_v1", "max_trials_v1"]


class TestTheManifest:
    """The registered components in use, each once."""

    def names(self, study: Study) -> set[tuple[str, str]]:
        snapshot = buildSnapshot(**partsOf(study))
        return {(entry.kind, entry.name) for entry in snapshot.manifest}

    def test_it_lists_the_goal_the_policy_and_their_parts(self) -> None:
        names = self.names(busyStudy())
        assert {
            ("goal", "optimize_v1"),
            ("policy", "composed_v1"),
            ("design", "sobol_v1"),
            ("surrogate", "single_task_gp_v1"),
            ("acquisition", "qlog_nei_v1"),
        } <= names

    def test_it_lists_the_analyses_and_the_criteria(self) -> None:
        study = Study(
            busyStudy().problem,
            busyStudy().goal,
            seed=1,
            stopping=[{"type": "max_trials_v1", "n_trials": 9}],
        )
        names = self.names(study)
        assert ("analysis", "best_observed_v1") in names
        assert ("stopping", "max_trials_v1") in names

    def test_it_lists_the_parameter_types_and_the_outcome_kinds_of_the_problem(self) -> None:
        names = self.names(busyStudy())
        assert ("parameter", "range") in names
        assert ("outcome_kind", "continuous") in names

    def test_a_component_is_listed_once(self) -> None:
        snapshot = buildSnapshot(**partsOf(busyStudy()))
        pairs = [(entry.kind, entry.name) for entry in snapshot.manifest]
        assert len(pairs) == len(set(pairs))

    def test_a_component_of_planexs_has_no_plugin(self) -> None:
        snapshot = buildSnapshot(**partsOf(busyStudy()))
        assert all(entry.plugin is None for entry in snapshot.manifest)


class TestPlainData:
    """The document is JSON, and what JSON cannot hold is refused when it is built."""

    def test_it_dumps_to_json_and_reads_back_equal(self) -> None:
        snapshot = buildSnapshot(**partsOf(busyStudy()))
        data = json.loads(json.dumps(snapshot.model_dump(mode="json")))
        # Compared as documents: a problem built with the `Real` sugar constructor holds a
        # subclass of `Range` that the registry does not build back (ADR-0014).
        assert Snapshot.model_validate(data).model_dump(mode="json") == data

    @pytest.mark.parametrize("bad", [math.nan, math.inf])
    def test_a_state_that_json_cannot_write_is_refused(self, bad: float) -> None:
        parts = partsOf(busyStudy())
        parts["component_states"] = {"policy": {"issued": bad}}
        with pytest.raises(ValidationError):
            buildSnapshot(**parts)

    def test_counters_that_do_not_fit_the_trials_are_refused(self) -> None:
        parts = partsOf(busyStudy())
        parts["history_version"] = 0
        with pytest.raises(ValidationError, match="history_version"):
            buildSnapshot(**parts)


class TestBuildingChangesNothing:
    """The parts are only read."""

    def test_the_study_is_the_same_after(self) -> None:
        study = busyStudy()
        before = (study.toConfig(), study.trials(), study.history_version)
        buildSnapshot(**partsOf(study))
        assert (study.toConfig(), study.trials(), study.history_version) == before

    def test_two_builds_of_the_same_study_are_equal(self) -> None:
        study = busyStudy()
        assert buildSnapshot(**partsOf(study)) == buildSnapshot(**partsOf(study))
