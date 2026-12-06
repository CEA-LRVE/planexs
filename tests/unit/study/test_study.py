"""Unit tests for the construction of `Study` (roadmap task P6-09, specification 5.2, 5.9, FR4,
FR25; ADR-0013).

What is tested: that the default recipe of each goal and outcome kind is the one taken and is
recorded; that a policy the caller gives is resolved, checked and kept, and is never replaced
by a recipe; that an incompatible policy, and a goal with no compatible recipe, fail with a
`CompatibilityError`; that a goal that does not fit the problem fails before any policy is
resolved; that the resolved configuration is complete and JSON-compatible; how the policy is
built; the runtime settings, the seed and the arguments; and that a new study has an empty
history that nothing here changes. The history itself is tested in `test_history.py`.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from typing import Any

import pytest
from pydantic import BaseModel
from study_fakes import (
    composed,
    continuous,
    defineRecordingPolicy,
    explore,
    levelSet,
    maximize,
    problemOf,
)

from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.domain.Outcome import Outcome
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.Problem import Problem
from planexs.domain.TrialState import TrialState
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.policies.chooseRecipe import chooseRecipe
from planexs.policies.ComposedPolicy import ComposedPolicy
from planexs.policies.ComposedPolicyConfig import ComposedPolicyConfig
from planexs.policies.policyRegistry import policyRegistry
from planexs.policies.RandomPolicy import RandomPolicy
from planexs.study.Study import Study

BINARY = Outcome(name="phase", type="binary")

RANDOM = {"type": "random_policy_v1", "design": {"type": "sobol_v1", "n_points": 4}}


class ProposingGoal(OptimizeGoal):
    """An optimize goal that proposes the recipes it was given and remembers being asked."""

    def __init__(self, recipes: list[dict[str, Any]], outcome: str = "y") -> None:
        super().__init__(OptimizeGoalConfig(outcomes={outcome: "maximize"}))
        self._proposed = recipes
        self.asked = 0

    def recipes(self, problem: Problem) -> list[dict[str, Any]]:
        """The recipes given to the constructor, as new dictionaries."""
        self.asked += 1
        return copy.deepcopy(self._proposed)


def policyType(study: Study) -> str:
    """The registered type of the policy of a study, as its resolved configuration says."""
    return str(study.resolvedPolicyConfig()["type"])


class TestTheDefaultRecipe:
    @pytest.mark.parametrize(
        ("problem", "goal", "position", "surrogate", "acquisition"),
        [
            pytest.param(
                problemOf(), maximize(), 0, "single_task_gp_v1", "qlog_nei_v1", id="optimize"
            ),
            pytest.param(
                problemOf(*continuous("y", "z")),
                maximize("y", "z"),
                1,
                "single_task_gp_v1",
                "qlog_nehvi_v1",
                id="optimize two objectives",
            ),
            pytest.param(
                problemOf(), levelSet(), 0, "single_task_gp_v1", "straddle_v1", id="level set"
            ),
            pytest.param(
                problemOf(BINARY),
                levelSet("phase"),
                1,
                "variational_gp_classifier_v1",
                "straddle_v1",
                id="level set of a binary outcome",
            ),
            pytest.param(
                problemOf(),
                explore(),
                0,
                "single_task_gp_v1",
                "neg_integrated_variance_v1",
                id="explore",
            ),
        ],
    )
    def test_each_goal_and_kind_of_outcome_gets_the_recipe_its_goal_proposes(
        self,
        problem: Problem,
        goal: AbstractGoal[Any],
        position: int,
        surrogate: str,
        acquisition: str,
    ) -> None:
        study = Study(problem, goal)
        resolved = study.resolvedPolicyConfig()

        assert study.recipe_position == position
        assert resolved["type"] == "composed_v1"
        assert resolved["surrogate"]["type"] == surrogate
        assert resolved["acquisition"]["type"] == acquisition

    def test_the_policy_is_built_from_the_recipe_that_was_chosen(self) -> None:
        study = Study(problemOf(), maximize())

        assert isinstance(study.policy, ComposedPolicy)
        assert isinstance(study.policy.config, ComposedPolicyConfig)

    def test_it_is_the_recipe_that_chooseRecipe_gives_for_the_same_goal_and_problem(
        self,
    ) -> None:
        problem, goal = problemOf(), levelSet()

        study = Study(problem, goal)

        chosen = chooseRecipe(goal, problem)
        assert study.resolvedPolicyConfig() == toResolvedConfig(chosen.policy.config)
        assert study.recipe_position == chosen.position

    def test_the_goal_is_asked_for_its_recipes_with_the_problem_of_the_study(self) -> None:
        goal = ProposingGoal([composed()])

        Study(problemOf(), goal)

        assert goal.asked == 1

    def test_a_recipe_that_is_not_compatible_is_skipped_and_the_next_one_taken(self) -> None:
        skipped = composed(acquisition_optimizer={"type": "botorch_relaxed_v1"})
        goal = ProposingGoal([skipped, composed()])

        study = Study(problemOf(categorical=True), goal)

        assert study.recipe_position == 1
        assert (
            study.resolvedPolicyConfig()["acquisition_optimizer"]["type"] == "botorch_mixed_v1"
        )

    def test_a_goal_with_no_recipe_gives_a_configuration_error(self) -> None:
        with pytest.raises(ConfigError, match="proposes no recipe"):
            Study(problemOf(), ProposingGoal([]))

    def test_no_recipe_that_fits_gives_a_compatibility_error_that_names_every_recipe(
        self,
    ) -> None:
        # A continuous level set next to a binary label: one surrogate has to model both
        # outcomes, and neither recipe's surrogate supports both kinds.
        problem = problemOf(*continuous("y"), BINARY)

        with pytest.raises(CompatibilityError) as raised:
            Study(problem, levelSet("y"))

        assert "Recipe 0" in raised.value.message
        assert "Recipe 1" in raised.value.message


class TestAGivenPolicy:
    def test_it_is_resolved_and_kept_and_no_recipe_is_involved(self) -> None:
        goal = ProposingGoal([composed(acquisition={"type": "qlog_nehvi_v1"})])

        study = Study(
            problemOf(), goal, policy=composed(design={"type": "sobol_v1", "n_points": 9})
        )

        assert study.recipe_position is None
        assert study.resolvedPolicyConfig()["design"]["n_points"] == 9
        assert study.resolvedPolicyConfig()["acquisition"]["type"] == "qlog_nei_v1"
        assert goal.asked == 0

    def test_an_opaque_policy_is_built_like_a_composed_one(self) -> None:
        study = Study(problemOf(), maximize(), policy=RANDOM)

        assert isinstance(study.policy, RandomPolicy)
        assert study.recipe_position is None
        assert policyType(study) == "random_policy_v1"

    def test_a_validated_configuration_object_is_accepted_as_well_as_a_mapping(self) -> None:
        entry = resolveComponent(policyRegistry(), composed())

        by_object = Study(problemOf(), maximize(), policy=entry.config)
        by_mapping = Study(problemOf(), maximize(), policy=composed())

        assert by_object.resolvedPolicyConfig() == by_mapping.resolvedPolicyConfig()

    def test_the_mapping_the_caller_gave_is_not_changed(self) -> None:
        given = composed()
        before = copy.deepcopy(given)

        Study(problemOf(), maximize(), policy=given)

        assert given == before

    def test_an_incompatible_policy_is_refused_and_no_recipe_takes_over(self) -> None:
        problem = problemOf(categorical=True)
        incompatible = composed(acquisition_optimizer={"type": "botorch_relaxed_v1"})
        assert Study(problem, maximize()).recipe_position == 0  # the recipe would have worked

        with pytest.raises(CompatibilityError, match="space:categorical"):
            Study(problem, maximize(), policy=incompatible)

    def test_the_refusal_names_who_needs_what_and_what_would_meet_it(self) -> None:
        incompatible = composed(acquisition_optimizer={"type": "botorch_relaxed_v1"})

        with pytest.raises(CompatibilityError) as raised:
            Study(problemOf(categorical=True), maximize(), policy=incompatible)

        message = raised.value.message
        assert "Need 'space:categorical'" in message
        assert "needed by: problem" in message
        assert "acquisition_optimizer 'botorch_mixed_v1'" in message

    def test_a_policy_that_is_not_registered_is_a_configuration_error(self) -> None:
        with pytest.raises(ConfigError, match="no_such_policy_v1"):
            Study(problemOf(), maximize(), policy={"type": "no_such_policy_v1"})

    def test_a_setting_of_the_policy_that_does_not_exist_is_a_configuration_error(
        self,
    ) -> None:
        with pytest.raises(ConfigError, match="nonsense"):
            Study(
                problemOf(),
                maximize(),
                policy=composed(design={"type": "sobol_v1", "nonsense": 1}),
            )

    @pytest.mark.parametrize("bad", ["composed_v1", 3, ["type"], object()])
    def test_a_policy_that_is_not_a_mapping_or_a_configuration_is_refused(
        self, bad: object
    ) -> None:
        with pytest.raises(ConfigError, match="policy") as raised:
            Study(problemOf(), maximize(), policy=bad)  # type: ignore[arg-type]

        assert raised.value.field_path == "policy"


class TestTheGoalMustFitTheProblem:
    def test_a_goal_that_names_a_missing_outcome_is_refused(self) -> None:
        with pytest.raises(ConfigError, match="missing"):
            Study(problemOf(), maximize("missing"))

    def test_it_is_refused_before_the_recipes_are_asked_for(self) -> None:
        goal = ProposingGoal([composed()], outcome="missing")

        with pytest.raises(ConfigError, match="missing"):
            Study(problemOf(), goal)

        assert goal.asked == 0

    def test_it_is_refused_before_a_given_policy_is_resolved(self) -> None:
        # The policy is unknown too, and the error is still the goal's: the goal comes first.
        with pytest.raises(ConfigError, match="missing"):
            Study(problemOf(), maximize("missing"), policy={"type": "no_such_policy_v1"})

    def test_a_level_set_of_an_outcome_the_problem_does_not_have_is_refused(self) -> None:
        with pytest.raises(ConfigError):
            Study(problemOf(), levelSet("absent"))


class TestTheResolvedConfiguration:
    @pytest.mark.parametrize(
        "make",
        [
            pytest.param(lambda: Study(problemOf(), maximize()), id="a recipe"),
            pytest.param(
                lambda: Study(problemOf(), maximize(), policy=composed()), id="a given"
            ),
            pytest.param(
                lambda: Study(problemOf(), maximize(), policy=RANDOM), id="an opaque"
            ),
        ],
    )
    def test_it_is_json_compatible_and_survives_a_round_trip_through_text(
        self, make: Any
    ) -> None:
        resolved = make().resolvedPolicyConfig()

        assert json.loads(json.dumps(resolved)) == resolved

    @pytest.mark.parametrize(
        "policy", [None, composed(), RANDOM], ids=["recipe", "given", "opaque"]
    )
    def test_resolving_it_again_gives_the_same_configuration(
        self, policy: dict[str, Any] | None
    ) -> None:
        study = Study(problemOf(), maximize(), policy=policy)
        resolved = study.resolvedPolicyConfig()

        again = resolveComponent(policyRegistry(), resolved)

        assert toResolvedConfig(again.config) == resolved

    def test_a_policy_built_from_it_is_the_same_as_the_policy_of_the_study(self) -> None:
        study = Study(problemOf(), maximize())

        rebuilt = Study(problemOf(), maximize(), policy=study.resolvedPolicyConfig())

        assert rebuilt.resolvedPolicyConfig() == study.resolvedPolicyConfig()
        assert rebuilt.recipe_position is None
        assert type(rebuilt.policy) is type(study.policy)

    def test_every_default_is_written_out_in_the_policy_and_in_every_component_it_holds(
        self,
    ) -> None:
        # The caller gives the least that a composed policy needs: four components that name
        # only their `type` (and the size of the design). Everything else must be filled in.
        minimal = {
            "type": "composed_v1",
            "design": {"type": "sobol_v1", "n_points": 6},
            "surrogate": {"type": "single_task_gp_v1"},
            "acquisition": {"type": "qlog_nei_v1"},
            "acquisition_optimizer": {"type": "botorch_mixed_v1"},
        }
        study = Study(problemOf(), maximize(), policy=minimal)
        resolved = study.resolvedPolicyConfig()

        missing = unwritten(resolved, study.policy.config)

        assert missing == []
        assert resolved["model_phase_start"] == 6
        assert set(resolved["duplicates"]) == {"avoid_states", "max_redraws"}
        assert "grid_tolerance" in resolved["encoder"]
        assert "max_rounds" in resolved["sampling"]

    def test_a_recipe_is_stored_as_the_policy_it_configures_and_not_as_a_reference(
        self,
    ) -> None:
        resolved = Study(problemOf(), maximize()).resolvedPolicyConfig()

        assert resolved["type"] == "composed_v1"
        assert "recipe" not in resolved
        for component in ("design", "surrogate", "acquisition", "acquisition_optimizer"):
            assert "type" in resolved[component], component

    def test_a_caller_who_changes_the_dictionary_does_not_change_the_study(self) -> None:
        study = Study(problemOf(), maximize())
        first = study.resolvedPolicyConfig()
        first["design"]["n_points"] = 999
        first["surrogate"]["type"] = "changed"
        del first["acquisition"]

        assert (
            study.resolvedPolicyConfig()
            == Study(problemOf(), maximize()).resolvedPolicyConfig()
        )


class TestHowThePolicyIsBuilt:
    def test_the_builder_gets_the_configuration_the_problem_the_goal_and_the_runtime_once(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        recording = defineRecordingPolicy()
        problem, goal = problemOf(), maximize()
        runtime = RuntimeConfig(dtype="float32")

        study = Study(problem, goal, policy={"type": "recording_v1"}, runtime=runtime)

        (call,) = recording.calls  # type: ignore[attr-defined]
        assert call["problem"] is problem
        assert call["goal"] is goal
        assert call["runtime"] is runtime
        assert call["config"].note == "n"
        assert isinstance(study.policy, recording)

    def test_the_policy_is_built_after_the_checks_and_not_when_they_fail(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        recording = defineRecordingPolicy()

        with pytest.raises(ConfigError):
            Study(problemOf(), maximize("missing"), policy={"type": "recording_v1"})

        assert recording.calls == []  # type: ignore[attr-defined]

    def test_a_policy_that_is_not_compatible_is_never_built(
        self, isolatedPolicyKind: KindTable
    ) -> None:
        # Compatibility is checked on the resolved configuration, before the policy exists.
        recording = defineRecordingPolicy()

        with pytest.raises(CompatibilityError, match="space:categorical"):
            Study(problemOf(categorical=True), maximize(), policy={"type": "recording_v1"})

        assert recording.calls == []  # type: ignore[attr-defined]

    def test_the_policy_keeps_the_resolved_configuration(self) -> None:
        study = Study(problemOf(), maximize(), policy=composed())

        assert toResolvedConfig(study.policy.config) == study.resolvedPolicyConfig()

    def test_a_study_never_replaces_its_policy(self) -> None:
        study = Study(problemOf(), maximize())
        policy = study.policy

        study.resolvedPolicyConfig()
        study.trials()

        assert study.policy is policy


class TestTheRuntimeSettings:
    def test_they_default_to_the_settings_of_the_schema(self) -> None:
        assert Study(problemOf(), maximize()).runtime == RuntimeConfig()

    def test_a_mapping_is_validated_and_every_default_filled_in(self) -> None:
        study = Study(problemOf(), maximize(), runtime={"dtype": "float32"})

        assert study.runtime == RuntimeConfig(dtype="float32", device="cpu")

    def test_a_configuration_object_is_kept_as_it_is(self) -> None:
        runtime = RuntimeConfig(deterministic_algorithms=True)

        assert Study(problemOf(), maximize(), runtime=runtime).runtime is runtime

    @pytest.mark.parametrize(
        ("bad", "field"),
        [
            ({"dtype": "float16"}, "dtype"),
            ({"device": "Not A Device"}, "device"),
            ({"x": 1}, "x"),
        ],
    )
    def test_a_setting_that_is_not_valid_names_its_field(
        self, bad: dict[str, object], field: str
    ) -> None:
        with pytest.raises(ConfigError, match=field):
            Study(problemOf(), maximize(), runtime=bad)

    @pytest.mark.parametrize("bad", ["float64", 64, ["dtype"]])
    def test_settings_that_are_not_a_mapping_or_a_configuration_are_refused(
        self, bad: object
    ) -> None:
        with pytest.raises(ConfigError, match="runtime") as raised:
            Study(problemOf(), maximize(), runtime=bad)  # type: ignore[arg-type]

        assert raised.value.field_path == "runtime"


class TestTheParameterizationCheckSettings:
    def test_they_default_to_the_settings_of_the_schema(self) -> None:
        study = Study(problemOf(), maximize())

        assert study.parameterization_check == ParameterizationCheckConfig()

    def test_a_mapping_is_validated_and_every_default_filled_in(self) -> None:
        study = Study(
            problemOf(), maximize(), parameterization_check={"constraint_tolerance": 0.5}
        )

        assert study.parameterization_check == ParameterizationCheckConfig(
            constraint_tolerance=0.5
        )

    def test_a_configuration_object_is_kept_as_it_is(self) -> None:
        check = ParameterizationCheckConfig(grid_tolerance=0.25)

        study = Study(problemOf(), maximize(), parameterization_check=check)

        assert study.parameterization_check is check

    @pytest.mark.parametrize(
        ("bad", "field"),
        [
            ({"grid_tolerance": -1.0}, "grid_tolerance"),
            ({"constraint_tolerance": float("nan")}, "constraint_tolerance"),
            ({"x": 1}, "x"),
        ],
    )
    def test_a_setting_that_is_not_valid_names_its_field(
        self, bad: dict[str, object], field: str
    ) -> None:
        with pytest.raises(ConfigError, match=field):
            Study(problemOf(), maximize(), parameterization_check=bad)

    @pytest.mark.parametrize("bad", [1e-6, "exact", ["grid_tolerance"], RuntimeConfig()])
    def test_what_is_not_a_mapping_or_the_configuration_is_refused(self, bad: object) -> None:
        with pytest.raises(ConfigError, match="parameterization check") as raised:
            Study(problemOf(), maximize(), parameterization_check=bad)  # type: ignore[arg-type]

        assert raised.value.field_path == "parameterization_check"


class TestTheSeed:
    def test_a_seed_that_was_given_is_the_seed_of_the_study(self) -> None:
        assert Study(problemOf(), maximize(), seed=7).seed == 7

    def test_a_seed_of_any_size_is_kept(self) -> None:
        big = 2**100 + 5

        assert Study(problemOf(), maximize(), seed=big).seed == big

    def test_without_a_seed_one_is_drawn_and_it_rebuilds_the_same_seed(self) -> None:
        study = Study(problemOf(), maximize())

        assert isinstance(study.seed, int)
        assert study.seed >= 0
        assert Study(problemOf(), maximize(), seed=study.seed).seed == study.seed

    def test_two_studies_without_a_seed_draw_different_ones(self) -> None:
        assert Study(problemOf(), maximize()).seed != Study(problemOf(), maximize()).seed

    @pytest.mark.parametrize("bad", [-1, True, 1.5, "7"])
    def test_a_seed_that_is_not_a_non_negative_integer_is_refused(self, bad: object) -> None:
        with pytest.raises(ConfigError, match="seed"):
            Study(problemOf(), maximize(), seed=bad)  # type: ignore[arg-type]


class TestTheArguments:
    @pytest.mark.parametrize("bad", [None, "problem", {"outcomes": []}, 3])
    def test_a_problem_that_is_not_a_problem_is_refused(self, bad: object) -> None:
        with pytest.raises(ConfigError, match="problem") as raised:
            Study(bad, maximize())  # type: ignore[arg-type]

        assert raised.value.field_path == "problem"

    @pytest.mark.parametrize("bad", [None, "optimize_v1", {"type": "optimize_v1"}, 3])
    def test_a_goal_that_is_not_a_goal_is_refused(self, bad: object) -> None:
        with pytest.raises(ConfigError, match="goal") as raised:
            Study(problemOf(), bad)  # type: ignore[arg-type]

        assert raised.value.field_path == "goal"

    def test_the_problem_and_the_goal_are_the_ones_that_were_given(self) -> None:
        problem, goal = problemOf(), maximize()

        study = Study(problem, goal)

        assert study.problem is problem
        assert study.goal is goal

    def test_everything_after_the_goal_is_given_by_keyword(self) -> None:
        with pytest.raises(TypeError):
            Study(problemOf(), maximize(), composed())  # type: ignore[misc]


class TestANewStudyHasNoHistory:
    def test_it_has_no_trial_and_the_version_zero(self) -> None:
        study = Study(problemOf(), maximize())

        assert study.trials() == ()
        assert study.history_version == 0

    @pytest.mark.parametrize(
        "policy", [None, composed(), RANDOM], ids=["recipe", "given", "opaque"]
    )
    def test_whatever_the_policy(self, policy: dict[str, Any] | None) -> None:
        study = Study(problemOf(), maximize(), policy=policy)

        assert (study.trials(), study.history_version) == ((), 0)

    def test_reading_the_study_does_not_change_the_version(self) -> None:
        study = Study(problemOf(), maximize(), seed=3)

        study.trials()
        study.resolvedPolicyConfig()
        _ = (study.problem, study.goal, study.policy, study.runtime, study.seed)
        _ = study.recipe_position

        assert study.history_version == 0


class TestTheStudyReportsTheHistoryItOwns:
    """What the study shows is the history it holds: its trials and its version.

    Nothing outside the study changes the history. A trial is moved here with the study's own
    operation (tested in `test_study_tell_fail_abandon.py`). Making a pending one is the task
    of ask (P6-10): until then the history is reached through its private attribute, since
    this is the only way to put a pending trial in it.
    """

    def test_the_trials_and_the_version_are_those_of_the_history(self) -> None:
        study = Study(problemOf(), maximize())
        history = study._history

        first = history.add({"x": 0.25})
        history.add({"x": 0.75})
        study.abandon(first.id)

        assert study.history_version == history.version == 3
        assert study.trials() == history.trials()
        assert [trial.id for trial in study.trials()] == [0, 1]
        assert study.trials()[0].state is TrialState.abandoned

    def test_the_tuple_that_was_given_out_does_not_follow_the_study(self) -> None:
        study = Study(problemOf(), maximize())
        before = study.trials()

        study._history.add({"x": 0.5})

        assert before == ()
        assert len(study.trials()) == 1


class TestImportingTheStudyLoadsNoAx:
    def test_a_default_study_is_built_in_a_process_that_never_imports_ax(self) -> None:
        # Specification 10.11: the package imports and builds a default study without Ax.
        script = (
            "import sys\n"
            "import planexs.study\n"
            "from planexs.study.Study import Study\n"
            "from planexs import Real, SearchSpace\n"
            "from planexs.domain.Outcome import Outcome\n"
            "from planexs.domain.Problem import Problem\n"
            "from planexs.goals.OptimizeGoal import OptimizeGoal\n"
            "from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig\n"
            "problem = Problem(search_space=SearchSpace([Real('x', 0.0, 1.0)]),"
            " outcomes=[Outcome(name='y', type='continuous')])\n"
            "Study(problem, OptimizeGoal(OptimizeGoalConfig(outcomes={'y': 'maximize'})))\n"
            "print('ax' in {name.split('.')[0] for name in sys.modules})\n"
        )

        run = subprocess.run(
            [sys.executable, "-I", "-c", script], capture_output=True, text=True, check=True
        )

        assert run.stdout.strip().splitlines()[-1] == "False"


def unwritten(data: Any, model: BaseModel, path: str = "policy") -> list[str]:
    """The fields of a configuration model, at any depth, that a resolved dictionary does not
    hold: empty when every field is written out.

    Args:
        data: The resolved dictionary, or the part of it that belongs to `model`.
        model: The validated configuration that `data` was written from.
        path: Where `data` is, for the report.
    """
    found: list[str] = []
    for name, value in model:
        if name not in data:
            found.append(f"{path}.{name}")
        elif isinstance(value, BaseModel):
            found += unwritten(data[name], value, f"{path}.{name}")
    return found
