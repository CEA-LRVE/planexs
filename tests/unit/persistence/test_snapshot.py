"""Unit tests for `Snapshot`, the document that stores a study (roadmap task P8-02,
specification 5.11, ADR-0014).

The snapshots here are built by hand, field by field, as the study will build them: this
module tests the document and nothing that makes one.
"""

from __future__ import annotations

import copy
import json
import re
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from planexs import Categorical, Integer, LinearConstraint, Real, SearchSpace
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Observation import Observation
from planexs.domain.Outcome import Outcome
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.persistence.ManifestEntry import ManifestEntry
from planexs.persistence.PluginOrigin import PluginOrigin
from planexs.persistence.ReproducibilityMetadata import ReproducibilityMetadata
from planexs.persistence.Snapshot import Snapshot

#: The fields of the document, in the order of the table of ADR-0014. Written out here,
#: independently of the code, so that a change to the model has to change this too.
FIELDS = [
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

#: 128 bits, what the operating system gives when the caller gives no seed.
ENTROPY = 2**127 + 987654321


def problem() -> Problem:
    """A problem with a conditional parameter, a constraint and two kinds of outcome."""
    return Problem(
        search_space=SearchSpace(
            [
                Real("temperature", 20.0, 80.0),
                Real("rate", 1e-3, 1.0, scaling="log"),
                Integer("cycles", 1, 10),
                Categorical(
                    "model", ["linear", "tree"], dependent_parameters={"tree": ["cycles"]}
                ),
            ],
            [
                LinearConstraint(
                    {"temperature": 1.0, "cycles": 5.0}, bound=100.0, comparator="<="
                )
            ],
        ),
        outcomes=[
            Outcome(name="yield", type="continuous", description="Mass fraction."),
            Outcome(name="phase", type="binary"),
        ],
    )


def trials() -> tuple[Trial, ...]:
    """Five trials, one in each state and two completed: the shape of a study in progress."""
    parameters = {"temperature": 50.0, "rate": 0.1, "cycles": 5, "model": "linear"}
    observation = Observation(values={"yield": 0.75, "phase": 1.0}, noise_std={"yield": 0.05})
    return (
        Trial(
            id=0,
            parameters=parameters,
            state=TrialState.completed,
            observation=observation,
            metadata={"operator": "ada", "tags": ["a", {"b": [1, 2]}]},
        ),
        Trial(
            id=1,
            parameters={**parameters, "temperature": 60.0},
            state=TrialState.completed,
            observation=Observation(values={"yield": 0.8, "phase": 0.0}),
        ),
        Trial(
            id=2,
            parameters={**parameters, "temperature": 70.0},
            state=TrialState.failed,
            reason="the furnace tripped",
        ),
        Trial(
            id=3, parameters={**parameters, "temperature": 40.0}, state=TrialState.abandoned
        ),
        Trial(id=4, parameters={**parameters, "temperature": 30.0}),
    )


def fullSnapshot(**changes: Any) -> Snapshot:
    """A snapshot with every field written, built by hand, with `changes` applied."""
    fields: dict[str, Any] = {
        "format_version": 1,
        "name": "reactor study",
        "problem": problem(),
        "goal": {
            "type": "optimize",
            "objectives": [{"outcome": "yield", "direction": "maximize", "weight": 1.0}],
        },
        "policy": {
            "type": "composed",
            "design": {"type": "sobol", "size": 8, "scramble": True},
            "surrogate": {"type": "single_task_gp_v1", "noise": {"floor": 1e-6}},
            "acquisition": {"type": "log_expected_improvement", "mc_samples": None},
        },
        "analyses": [
            {"type": "loo_cross_validation", "folds": 5},
            {"type": "feature_importance", "method": "length_scale"},
        ],
        "stopping": [{"type": "max_trials", "limit": 30}],
        "runtime": RuntimeConfig(
            dtype="float32", device="cuda:0", deterministic_algorithms=True
        ),
        "parameterization_check": ParameterizationCheckConfig(
            grid_tolerance=1e-8, constraint_tolerance=1e-5
        ),
        "recipe_position": 2,
        "trials": trials(),
        "history_version": 8,
        "ask_count": 6,
        "component_states": {
            "policy": {"cursor": 3, "points": [[0.1, 0.2], [0.3, 0.4]]},
            "policy.surrogate": None,
            "policy.design": "exhausted",
        },
        "reproducibility": ReproducibilityMetadata(
            seed_entropy=ENTROPY,
            random_seed=None,
            library_versions={
                "planexs": "0.2.0",
                "torch": "2.6.0",
                "botorch": "not installed",
            },
            planexs_version="0.2.0",
            created_at=datetime(2026, 12, 6, 17, 47, 3, 500000, tzinfo=UTC),
        ),
        "manifest": [
            ManifestEntry(kind="parameter", name="range", plugin=None),
            ManifestEntry(kind="surrogate", name="single_task_gp_v1", plugin=None),
            ManifestEntry(
                kind="acquisition",
                name="thompson_batch",
                plugin=PluginOrigin(distribution="planexs-extras", version="1.4.0"),
            ),
            ManifestEntry(
                kind="outcome_kind",
                name="count_v2",
                plugin=PluginOrigin(distribution=None, version=None),
            ),
        ],
    }
    fields.update(changes)
    return Snapshot(**fields)


def document(**changes: Any) -> dict[str, Any]:
    """The JSON document of the full snapshot as plain data, with `changes` applied: what a
    file that is read back, or that a person edited, looks like before it is validated.
    """
    plain = json.loads(fullSnapshot().model_dump_json())
    plain.update(copy.deepcopy(changes))
    return plain  # type: ignore[no-any-return]


def without(field: str) -> dict[str, Any]:
    """The document with one field left out."""
    plain = document()
    del plain[field]
    return plain


class TestARoundTrip:
    def test_a_full_snapshot_is_written_and_read_back_to_the_same_document(self) -> None:
        snapshot = fullSnapshot()
        text = snapshot.model_dump_json(indent=2)

        reloaded = Snapshot.model_validate_json(text)

        # The text is the same, and so is everything that can be asked of the model.
        assert reloaded.model_dump_json(indent=2) == text
        assert reloaded.model_dump(mode="json") == snapshot.model_dump(mode="json")
        assert Snapshot.model_validate_json(reloaded.model_dump_json()) == reloaded

    def test_every_field_comes_back_as_it_was_written(self) -> None:
        snapshot = fullSnapshot()

        reloaded = Snapshot.model_validate_json(snapshot.model_dump_json())

        assert reloaded.format_version == 1
        assert reloaded.name == "reactor study"
        assert reloaded.goal == snapshot.goal
        assert reloaded.policy == snapshot.policy
        assert reloaded.analyses == snapshot.analyses
        assert reloaded.stopping == snapshot.stopping
        assert reloaded.runtime == RuntimeConfig(
            dtype="float32", device="cuda:0", deterministic_algorithms=True
        )
        assert reloaded.parameterization_check == snapshot.parameterization_check
        assert reloaded.recipe_position == 2
        assert reloaded.trials == snapshot.trials
        assert reloaded.history_version == 8
        assert reloaded.ask_count == 6
        assert reloaded.component_states == snapshot.component_states
        assert reloaded.reproducibility == snapshot.reproducibility
        assert reloaded.manifest == snapshot.manifest

    def test_the_problem_comes_back_with_its_parameters_constraints_and_outcomes(self) -> None:
        reloaded = Snapshot.model_validate_json(fullSnapshot().model_dump_json())

        assert reloaded.problem.search_space.parameter_names == [
            "temperature",
            "rate",
            "cycles",
            "model",
        ]
        assert len(reloaded.problem.search_space.constraints) == 1
        assert [o.name for o in reloaded.problem.outcomes] == ["yield", "phase"]
        assert reloaded.problem.model_dump(mode="json") == problem().model_dump(mode="json")

    def test_the_trials_come_back_in_every_state_with_their_reasons_and_observations(
        self,
    ) -> None:
        reloaded = Snapshot.model_validate_json(fullSnapshot().model_dump_json())

        assert [t.state for t in reloaded.trials] == [
            TrialState.completed,
            TrialState.completed,
            TrialState.failed,
            TrialState.abandoned,
            TrialState.pending,
        ]
        assert reloaded.trials[0].observation == Observation(
            values={"yield": 0.75, "phase": 1.0}, noise_std={"yield": 0.05}
        )
        assert reloaded.trials[0].metadata == {"operator": "ada", "tags": ("a", {"b": (1, 2)})}
        assert reloaded.trials[2].reason == "the furnace tripped"

    def test_a_128_bit_entropy_and_an_absent_seed_survive_as_they_are(self) -> None:
        text = fullSnapshot().model_dump_json()

        reloaded = Snapshot.model_validate_json(text)

        assert json.loads(text)["reproducibility"]["seed_entropy"] == ENTROPY
        assert reloaded.reproducibility.seed_entropy == ENTROPY
        assert reloaded.reproducibility.random_seed is None

    def test_an_opaque_state_is_any_json_value_and_is_not_changed(self) -> None:
        states = {
            "a": None,
            "b": True,
            "c": 7,
            "d": 0.25,
            "e": "text",
            "f": [1, [2, {"g": None}]],
            "h": {"i": {"j": [1.5, "k"]}},
        }

        reloaded = Snapshot.model_validate_json(
            fullSnapshot(component_states=states).model_dump_json()
        )

        assert reloaded.component_states == states

    def test_the_document_is_valid_json_with_the_fields_in_the_order_of_adr_0014(self) -> None:
        assert list(json.loads(fullSnapshot().model_dump_json())) == FIELDS

    def test_a_python_value_round_trip_through_plain_data_gives_the_same_document(
        self,
    ) -> None:
        snapshot = fullSnapshot()

        reloaded = Snapshot.model_validate(snapshot.model_dump(mode="json"))

        assert reloaded.model_dump(mode="json") == snapshot.model_dump(mode="json")

    def test_a_snapshot_with_nothing_to_list_round_trips_too(self) -> None:
        # A study that has not been asked anything: no analyses, no criteria, no trials, no
        # states, no manifest, no name and no recipe.
        snapshot = fullSnapshot(
            name=None,
            analyses=[],
            stopping=[],
            recipe_position=None,
            trials=[],
            history_version=0,
            ask_count=0,
            component_states={},
            manifest=[],
        )

        reloaded = Snapshot.model_validate_json(snapshot.model_dump_json())

        assert reloaded.model_dump(mode="json") == snapshot.model_dump(mode="json")
        assert reloaded.name is None and reloaded.recipe_position is None
        assert reloaded.trials == () and reloaded.manifest == ()


class TestTheFormatVersion:
    def test_it_is_mandatory(self) -> None:
        with pytest.raises(ValidationError) as caught:
            Snapshot.model_validate(without("format_version"))

        (error,) = caught.value.errors()
        assert error["type"] == "missing" and error["loc"] == ("format_version",)

    def test_it_is_mandatory_when_the_document_is_read_from_text(self) -> None:
        text = json.dumps(without("format_version"))

        with pytest.raises(ValidationError, match="format_version"):
            Snapshot.model_validate_json(text)

    def test_it_is_not_defaulted_when_the_model_is_built_in_python(self) -> None:
        snapshot = fullSnapshot()
        built = {key: getattr(snapshot, key) for key in FIELDS if key != "format_version"}

        with pytest.raises(ValidationError, match="format_version"):
            Snapshot(**built)

    @pytest.mark.parametrize("version", [1, 2, 17])
    def test_a_positive_integer_is_accepted(self, version: int) -> None:
        assert fullSnapshot(format_version=version).format_version == version

    @pytest.mark.parametrize("bad", [0, -1, None, "1", 1.0, 1.5, True, [1]])
    def test_anything_else_is_refused(self, bad: object) -> None:
        with pytest.raises(ValidationError, match="format_version"):
            Snapshot.model_validate(document(format_version=bad))

    def test_a_version_written_as_a_json_string_is_refused(self) -> None:
        text = json.dumps(document(format_version="1"))

        with pytest.raises(ValidationError, match="format_version"):
            Snapshot.model_validate_json(text)


class TestUnknownFields:
    def test_an_unknown_field_of_the_document_is_an_error_that_names_it(self) -> None:
        with pytest.raises(ValidationError) as caught:
            Snapshot.model_validate(document(surprise=1))

        (error,) = caught.value.errors()
        assert error["type"] == "extra_forbidden" and error["loc"] == ("surprise",)

    def test_an_unknown_field_is_an_error_when_the_document_is_read_from_text(self) -> None:
        text = json.dumps(document(backend_state={"fake": "ax"}))

        with pytest.raises(ValidationError, match="backend_state"):
            Snapshot.model_validate_json(text)

    @pytest.mark.parametrize(
        "path",
        [
            ("reproducibility",),
            ("runtime",),
            ("parameterization_check",),
            ("problem",),
            ("trials", 0),
            ("trials", 0, "observation"),
            ("manifest", 0),
            ("manifest", 2, "plugin"),
        ],
        ids=lambda path: ".".join(str(part) for part in path),
    )
    def test_an_unknown_field_inside_a_part_of_the_document_is_an_error(
        self, path: tuple[str | int, ...]
    ) -> None:
        plain = document()
        target: Any = plain
        for part in path:
            target = target[part]
        target["surprise"] = 1

        with pytest.raises(ValidationError) as caught:
            Snapshot.model_validate(plain)

        (error,) = caught.value.errors()
        assert error["type"] == "extra_forbidden"
        assert error["loc"] == (*path, "surprise")

    def test_an_unknown_field_is_an_error_when_the_model_is_built_in_python(self) -> None:
        built = {key: getattr(fullSnapshot(), key) for key in FIELDS}

        with pytest.raises(ValidationError, match="surprise"):
            Snapshot(**built, surprise=1)

    @pytest.mark.parametrize("field", FIELDS)
    def test_every_field_is_required(self, field: str) -> None:
        # Including the ones that may be null or empty: a document spells everything out, so
        # a missing field is a mistake and never a default of a later release.
        with pytest.raises(ValidationError) as caught:
            Snapshot.model_validate(without(field))

        (error,) = caught.value.errors()
        assert error["type"] == "missing" and error["loc"] == (field,)


class TestTheName:
    @pytest.mark.parametrize("name", [None, "reactor study", "x"])
    def test_a_name_or_none_is_accepted(self, name: str | None) -> None:
        assert fullSnapshot(name=name).name == name

    @pytest.mark.parametrize("blank", ["", " ", "\t\n"])
    def test_a_blank_name_is_refused(self, blank: str) -> None:
        with pytest.raises(ValidationError, match="use null"):
            fullSnapshot(name=blank)


class TestTheResolvedConfiguration:
    @pytest.mark.parametrize("field", ["goal", "policy"])
    def test_a_component_must_say_which_one_it_is(self, field: str) -> None:
        with pytest.raises(ValidationError, match=f"{field} needs a 'type'"):
            Snapshot.model_validate(document(**{field: {"size": 8}}))

    @pytest.mark.parametrize("bad", [None, 7, ["optimize"], "Optimize", "opti mize", "", "_x"])
    @pytest.mark.parametrize("field", ["goal", "policy"])
    def test_a_type_that_is_not_a_name_is_refused(self, field: str, bad: object) -> None:
        with pytest.raises(ValidationError, match=f"{field} needs a 'type'"):
            Snapshot.model_validate(document(**{field: {"type": bad}}))

    @pytest.mark.parametrize("field", ["analyses", "stopping"])
    def test_every_component_of_a_list_must_say_which_one_it_is(self, field: str) -> None:
        plain = document()
        plain[field] = [{"type": "ok_one"}, {"limit": 3}]

        with pytest.raises(ValidationError, match=rf"{field}\[1\] needs a 'type'"):
            Snapshot.model_validate(plain)

    def test_a_goal_and_a_policy_may_be_deeply_nested_and_are_not_interpreted(self) -> None:
        nested = {"type": "composed", "a": {"b": {"c": [{"d": [1, 2, {"e": None}]}]}}}

        assert fullSnapshot(policy=nested).policy == nested

    def test_a_list_of_components_keeps_its_order(self) -> None:
        listed = [{"type": "c_one"}, {"type": "a_two"}, {"type": "b_three"}]

        reloaded = Snapshot.model_validate_json(
            fullSnapshot(stopping=listed).model_dump_json()
        )

        assert [s["type"] for s in reloaded.stopping] == ["c_one", "a_two", "b_three"]

    def test_the_runtime_settings_are_checked_by_their_own_rules(self) -> None:
        plain = document()
        plain["runtime"]["dtype"] = "float16"

        with pytest.raises(ValidationError) as caught:
            Snapshot.model_validate(plain)

        assert caught.value.errors()[0]["loc"] == ("runtime", "dtype")

    def test_the_tolerances_are_checked_by_their_own_rules(self) -> None:
        plain = document()
        plain["parameterization_check"]["grid_tolerance"] = -1.0

        with pytest.raises(ValidationError) as caught:
            Snapshot.model_validate(plain)

        assert caught.value.errors()[0]["loc"] == ("parameterization_check", "grid_tolerance")

    def test_a_recipe_position_is_none_or_a_non_negative_integer(self) -> None:
        assert fullSnapshot(recipe_position=None).recipe_position is None
        assert fullSnapshot(recipe_position=0).recipe_position == 0
        for bad in (-1, 1.5, "1", True):
            with pytest.raises(ValidationError, match="recipe_position"):
                Snapshot.model_validate(document(recipe_position=bad))


class TestNumbersThatJsonCannotHold:
    """They would be written as `null` and change the study on save, so they are refused
    wherever the document holds free-form JSON.
    """

    @pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
    @pytest.mark.parametrize(
        ("field", "build", "where"),
        [
            ("goal", lambda bad: {"type": "g", "weight": bad}, r"goal\.weight"),
            ("policy", lambda bad: {"type": "p", "a": [1, {"b": bad}]}, r"policy\.a\[1\]\.b"),
            (
                "analyses",
                lambda bad: [{"type": "a_one"}, {"type": "a_two", "x": bad}],
                r"analyses\[1\]\.x",
            ),
            ("stopping", lambda bad: [{"type": "s", "limit": bad}], r"stopping\[0\]\.limit"),
            (
                "component_states",
                lambda bad: {"policy": {"posterior": [0.5, bad]}},
                r"component_states\.policy\.posterior\[1\]",
            ),
        ],
        ids=["goal", "policy", "analyses", "stopping", "component_states"],
    )
    def test_a_non_finite_number_is_refused_with_its_path(
        self, field: str, build: Any, where: str, bad: float
    ) -> None:
        with pytest.raises(ValidationError, match=where):
            Snapshot.model_validate(document() | {field: build(bad)})

    def test_a_non_finite_number_in_a_python_built_snapshot_is_refused(self) -> None:
        with pytest.raises(ValidationError, match=r"policy\.noise"):
            fullSnapshot(policy={"type": "p", "noise": float("nan")})

    def test_a_nan_written_by_hand_in_a_file_is_refused(self) -> None:
        # `json.dumps` writes the non-standard literal `NaN`, as a hand edit could.
        text = json.dumps(document(policy={"type": "p", "noise": float("nan")}))
        assert "NaN" in text

        with pytest.raises(ValidationError):
            Snapshot.model_validate_json(text)

    @pytest.mark.parametrize("fine", [0.0, -0.0, 1e-300, 1.7976931348623157e308, -2.5, 2**70])
    def test_every_finite_number_is_accepted_and_unchanged(self, fine: float) -> None:
        snapshot = fullSnapshot(policy={"type": "p", "x": fine})

        reloaded = Snapshot.model_validate_json(snapshot.model_dump_json())

        assert reloaded.policy["x"] == fine


class TestTheHistory:
    def test_the_trials_are_checked_by_the_domain(self) -> None:
        plain = document()
        del plain["trials"][0]["observation"]  # completed, and no longer has one

        with pytest.raises(ValidationError, match="needs an observation") as caught:
            Snapshot.model_validate(plain)

        assert caught.value.errors()[0]["loc"][:2] == ("trials", 0)

    def test_a_failed_trial_without_a_reason_is_refused(self) -> None:
        plain = document()
        plain["trials"][2]["reason"] = None

        with pytest.raises(ValidationError, match="needs a non-blank reason"):
            Snapshot.model_validate(plain)

    @pytest.mark.parametrize(
        "ids",
        [[1, 2, 3, 4, 5], [0, 2, 3, 4, 5], [4, 3, 2, 1, 0], [0, 1, 2, 3, 3], [0, 0, 0, 0, 0]],
        ids=["starts at 1", "a gap", "reversed", "a repeat", "all the same"],
    )
    def test_the_ids_must_be_zero_one_two_in_order(self, ids: list[int]) -> None:
        plain = document()
        for trial, trial_id in zip(plain["trials"], ids, strict=True):
            trial["id"] = trial_id

        with pytest.raises(ValidationError, match=re.escape("ids 0, 1, 2, ... in order")):
            Snapshot.model_validate(plain)

    def test_the_message_names_the_first_trial_that_is_out_of_place(self) -> None:
        plain = document()
        plain["trials"][3]["id"] = 9

        with pytest.raises(ValidationError, match="position 3 has the id 9"):
            Snapshot.model_validate(plain)

    def test_the_trials_are_in_order_when_the_snapshot_is_built_in_python_too(self) -> None:
        shuffled = tuple(reversed(trials()))

        with pytest.raises(ValidationError, match="in order"):
            fullSnapshot(trials=shuffled)

    # Five trials, of which four have left the pending state: the version is 5 to 9.
    @pytest.mark.parametrize("version", [5, 6, 7, 8, 9])
    def test_a_version_the_trials_allow_is_accepted(self, version: int) -> None:
        assert fullSnapshot(history_version=version).history_version == version

    @pytest.mark.parametrize("version", [0, 4, 10, 100])
    def test_a_version_the_trials_do_not_allow_is_refused(self, version: int) -> None:
        with pytest.raises(ValidationError, match="allow only 5 to 9"):
            fullSnapshot(history_version=version)

    def test_a_study_with_no_trial_has_version_zero_and_nothing_else(self) -> None:
        assert fullSnapshot(trials=(), history_version=0).history_version == 0
        with pytest.raises(ValidationError, match="allow only 0 to 0"):
            fullSnapshot(trials=(), history_version=1)

    def test_trials_that_are_all_pending_allow_only_their_number(self) -> None:
        pending = tuple(Trial(id=i, parameters={"x": float(i)}) for i in range(3))

        assert fullSnapshot(trials=pending, history_version=3).history_version == 3
        for bad in (2, 4):
            with pytest.raises(ValidationError, match="allow only 3 to 3"):
                fullSnapshot(trials=pending, history_version=bad)

    def test_trials_that_were_all_asked_and_told_double_the_count(self) -> None:
        told = tuple(
            Trial(
                id=i,
                parameters={"x": float(i)},
                state=TrialState.completed,
                observation=Observation(values={"y": 1.0}),
            )
            for i in range(3)
        )

        assert fullSnapshot(trials=told, history_version=6).history_version == 6
        with pytest.raises(ValidationError, match="allow only 3 to 6"):
            fullSnapshot(trials=told, history_version=7)

    @pytest.mark.parametrize("bad", [-1, 1.5, "8", True, None])
    def test_the_version_is_a_non_negative_integer(self, bad: object) -> None:
        with pytest.raises(ValidationError, match="history_version"):
            Snapshot.model_validate(document(history_version=bad))

    @pytest.mark.parametrize("count", [0, 1, 6, 10**6])
    def test_the_ask_count_is_any_non_negative_integer(self, count: int) -> None:
        # It cannot be derived from the trials (an attached trial was never asked, an asked
        # one may be abandoned), so nothing ties it to them.
        assert fullSnapshot(ask_count=count).ask_count == count

    @pytest.mark.parametrize("bad", [-1, 1.5, "6", True, None])
    def test_the_ask_count_is_a_non_negative_integer(self, bad: object) -> None:
        with pytest.raises(ValidationError, match="ask_count"):
            Snapshot.model_validate(document(ask_count=bad))


class TestTheComponentStates:
    def test_a_state_filed_under_an_empty_path_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="empty path"):
            fullSnapshot(component_states={"": {"cursor": 1}})

    def test_a_state_must_be_json(self) -> None:
        with pytest.raises(ValidationError, match="component_states"):
            Snapshot.model_validate(document(component_states={"policy": {1, 2}}))

    def test_the_states_must_be_a_mapping_from_path_to_state(self) -> None:
        with pytest.raises(ValidationError, match="component_states"):
            Snapshot.model_validate(document(component_states=[["policy", 1]]))


class TestTheReproducibilityRecord:
    def test_the_record_is_checked_inside_the_snapshot(self) -> None:
        plain = document()
        plain["reproducibility"]["random_seed"] = 5  # but the entropy is 128 bits

        with pytest.raises(ValidationError, match="random_seed is 5 but seed_entropy is"):
            Snapshot.model_validate(plain)

    def test_a_record_with_no_time_zone_is_refused_inside_the_snapshot(self) -> None:
        plain = document()
        plain["reproducibility"]["created_at"] = "2026-12-06T17:47:03"

        with pytest.raises(ValidationError, match="no time zone"):
            Snapshot.model_validate(plain)


class TestTheManifest:
    def test_a_component_is_listed_once(self) -> None:
        entry = ManifestEntry(kind="surrogate", name="single_task_gp_v1", plugin=None)

        with pytest.raises(ValidationError, match="more than once"):
            fullSnapshot(manifest=[entry, entry])

    def test_a_repeat_is_refused_even_if_the_plugin_differs(self) -> None:
        with pytest.raises(ValidationError, match="more than once"):
            fullSnapshot(
                manifest=[
                    ManifestEntry(kind="surrogate", name="gp", plugin=None),
                    ManifestEntry(
                        kind="surrogate",
                        name="gp",
                        plugin=PluginOrigin(distribution="p", version="1"),
                    ),
                ]
            )

    def test_the_same_name_may_be_used_by_two_kinds(self) -> None:
        # Registries are separate: `linear` is a constraint and could be a kernel too.
        manifest = [
            ManifestEntry(kind="constraint", name="linear", plugin=None),
            ManifestEntry(kind="kernel", name="linear", plugin=None),
        ]

        assert len(fullSnapshot(manifest=manifest).manifest) == 2

    def test_the_manifest_keeps_the_order_it_was_given(self) -> None:
        names = ["zeta", "alpha", "mid"]
        manifest = [ManifestEntry(kind="surrogate", name=n, plugin=None) for n in names]

        reloaded = Snapshot.model_validate_json(
            fullSnapshot(manifest=manifest).model_dump_json()
        )

        assert [e.name for e in reloaded.manifest] == names

    def test_an_entry_that_is_not_valid_is_refused_with_its_path(self) -> None:
        plain = document()
        plain["manifest"][1]["name"] = "Not A Name"

        with pytest.raises(ValidationError) as caught:
            Snapshot.model_validate(plain)

        assert caught.value.errors()[0]["loc"] == ("manifest", 1, "name")


class TestTheSnapshotIsImmutable:
    def test_no_field_can_be_assigned(self) -> None:
        snapshot = fullSnapshot()

        with pytest.raises(ValidationError, match="frozen"):
            snapshot.ask_count = 7  # type: ignore[misc]

    def test_the_caller_cannot_change_a_snapshot_through_the_dictionary_it_passed(
        self,
    ) -> None:
        policy: dict[str, Any] = {"type": "p", "nested": {"size": 1}}
        snapshot = fullSnapshot(policy=policy)

        policy["nested"]["size"] = 99
        policy["added"] = True

        assert snapshot.policy == {"type": "p", "nested": {"size": 1}}

    def test_the_trials_are_a_tuple_and_cannot_grow(self) -> None:
        snapshot = fullSnapshot()

        assert isinstance(snapshot.trials, tuple)
        assert not hasattr(snapshot.trials, "append")
