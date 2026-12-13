"""Unit tests for `Study.analyze` (roadmap task P7-11, specification 5.10, FR6, FR22; ADR-0013,
decision 6).

What is tested: an analysis given by name, by mapping and by configuration object, and the
study's own analyses when none is given (the ones configured, or else the goal's defaults);
that an analysis whose needs the study's components do not meet raises a `CompatibilityError`
before it runs, before a model is fitted and before any other analysis of the call runs;
what an analysis is handed (a snapshot of the state, never the study) and that running
one changes nothing; the surrogate it reads (the policy's own, or the one named for the
call) and that analyses of one call share one fit; and the errors of a wrong request, with
their paths.

The real analyses are used wherever the question is what they compute. A *probe* (see
`study_component_fakes.py`) is used wherever the question is what the study did around them.
"""

from __future__ import annotations

from typing import Any

import pytest
from study_component_fakes import ProbeResult, defineProbeAnalysis
from study_fakes import composed, continuous, explore, levelSet, maximize, problemOf

import planexs.analyses  # noqa: F401
from planexs.analyses.BestObservedConfig import BestObservedConfig
from planexs.analyses.BestPointResult import BestPointResult
from planexs.analyses.LevelSetEstimateResult import LevelSetEstimateResult
from planexs.analyses.LooCrossValidationResult import LooCrossValidationResult
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.goals.OutcomeConstraint import OutcomeConstraint
from planexs.study.Study import Study
from planexs.study.StudySurrogateProvider import StudySurrogateProvider

RANDOM = {"type": "random_policy_v1"}
GP = {"type": "single_task_gp_v1"}
MATERN = {"type": "single_task_gp_v1", "kernel": {"type": "matern_v1", "nu": 1.5}}
CLASSIFIER = {"type": "variational_gp_classifier_v1"}

#: Pass as `policy` to let the study choose the recipe of its goal, as `policy=None` does.
RECIPE = "recipe"


def hill(x: float) -> float:
    """The function that the histories are observed from: a hill with its top at 0.5."""
    return -((x - 0.5) ** 2)


def newStudy(
    n_completed: int = 8,
    *,
    policy: Any = None,
    goal: Any = None,
    problem: Any = None,
    seed: int = 3,
    **settings: Any,
) -> Study:
    """A study over one real `x` with `n_completed` trials attached at `x = 0.1, 0.2, ...`.

    The policy is the composed one unless another is given (`RECIPE` leaves it to the goal),
    the goal maximizes `y`, and the trial at `x` has `y = hill(x)`.
    """
    study = Study(
        problem or problemOf(),
        goal or maximize("y"),
        policy=None if policy == RECIPE else (composed() if policy is None else policy),
        seed=seed,
        **settings,
    )
    for i in range(1, n_completed + 1):
        study.attach({"x": i / 10}, {"y": hill(i / 10)})
    return study


class TestByNameMappingAndConfiguration:
    def test_a_string_is_the_name_of_an_analysis_run_with_its_defaults(self) -> None:
        study = newStudy(policy=RANDOM)

        result = study.analyze("best_observed_v1")

        assert isinstance(result, BestPointResult)
        assert result.analysis == "best_observed_v1"
        assert result.parameters == {"x": 0.5}
        assert result.history_version == study.history_version

    def test_a_mapping_runs_the_analysis_with_the_settings_in_it(self) -> None:
        # A limit on `z` that the best point of `y` breaks: with the limit respected (the
        # default) the answer is the best point that meets it, and without it the best of all.
        problem = problemOf(*continuous("y", "z"))
        goal = OptimizeGoal(
            OptimizeGoalConfig(
                outcomes={"y": "maximize"},
                outcome_constraints=[
                    OutcomeConstraint(outcome="z", comparator="<=", bound=0.0)
                ],
            )
        )
        study = Study(problem, goal, policy=composed(), seed=1)
        study.attach({"x": 0.2}, {"y": 1.0, "z": -1.0})
        study.attach({"x": 0.8}, {"y": 5.0, "z": 3.0})

        respected = study.analyze({"type": "best_observed_v1"})
        ignored = study.analyze(
            {"type": "best_observed_v1", "respect_outcome_constraints": False}
        )

        assert isinstance(respected, BestPointResult) and isinstance(ignored, BestPointResult)
        assert respected.parameters == {"x": 0.2}
        assert ignored.parameters == {"x": 0.8}

    def test_a_validated_configuration_runs_like_the_mapping_that_says_the_same(self) -> None:
        study = newStudy(policy=RANDOM)

        by_object = study.analyze(BestObservedConfig(respect_outcome_constraints=False))
        by_mapping = study.analyze(
            {"type": "best_observed_v1", "respect_outcome_constraints": False}
        )

        assert by_object == by_mapping

    def test_the_configuration_object_that_was_given_is_not_modified(self) -> None:
        config = BestObservedConfig()
        before = config.model_dump()

        newStudy(policy=RANDOM).analyze(config)

        assert config.model_dump() == before

    def test_one_analysis_gives_one_result_and_not_a_tuple(self) -> None:
        result = newStudy(policy=RANDOM).analyze("best_observed_v1")

        assert not isinstance(result, tuple)


class TestTheStudysOwnAnalyses:
    def test_with_no_argument_a_scalar_optimize_study_runs_the_best_observed_point(
        self,
    ) -> None:
        study = newStudy(policy=RANDOM)

        results = study.analyze()

        assert isinstance(results, tuple) and len(results) == 1
        assert results[0] == study.analyze("best_observed_v1")

    def test_what_a_study_was_configured_with_replaces_the_goals_defaults(self) -> None:
        study = newStudy(
            policy=RANDOM,
            analyses=[{"type": "best_observed_v1", "respect_outcome_constraints": False}],
        )

        (result,) = study.analyze()

        assert result == study.analyze(
            {"type": "best_observed_v1", "respect_outcome_constraints": False}
        )

    def test_an_empty_list_is_a_study_that_runs_none(self) -> None:
        assert newStudy(policy=RANDOM, analyses=[]).analyze() == ()

    def test_several_unweighted_objectives_have_no_default_analysis_yet(self) -> None:
        study = Study(
            problemOf(*continuous("y", "z")), maximize("y", "z"), policy=RANDOM, seed=1
        )
        study.attach({"x": 0.3}, {"y": 1.0, "z": 2.0})

        assert study.analyze() == ()

    def test_the_analyses_run_in_the_order_configured(self, componentKinds: KindTable) -> None:
        defineProbeAnalysis()
        study = newStudy(
            policy=RANDOM,
            analyses=[
                {"type": "probe_analysis_v1", "label": "first"},
                {"type": "probe_analysis_v1", "label": "second"},
                {"type": "probe_analysis_v1", "label": "third"},
            ],
        )

        results = study.analyze()

        assert [r.label for r in results] == ["first", "second", "third"]  # type: ignore[attr-defined]

    def test_the_same_type_twice_is_two_analyses(self, componentKinds: KindTable) -> None:
        defineProbeAnalysis()
        study = newStudy(
            policy=RANDOM,
            analyses=[{"type": "probe_analysis_v1"}, {"type": "probe_analysis_v1"}],
        )

        assert len(study.analyze()) == 2

    def test_a_level_set_study_runs_the_level_set_estimate(self) -> None:
        study = newStudy(goal=levelSet("y", -0.04), policy=RECIPE)

        (result,) = study.analyze()

        assert isinstance(result, LevelSetEstimateResult)
        assert result.history_version == study.history_version

    def test_an_explore_study_runs_the_leave_one_out_diagnostics(self) -> None:
        study = newStudy(goal=explore("y"), policy=RECIPE)

        (result,) = study.analyze()

        assert isinstance(result, LooCrossValidationResult)
        assert result.history_version == study.history_version


class TestTheNeedsAreCheckedBeforeAnythingRuns:
    def test_an_unmet_need_raises_a_compatibility_error_and_the_analysis_does_not_run(
        self, componentKinds: KindTable
    ) -> None:
        probe = defineProbeAnalysis(needs=frozenset({"goal:level_set"}))
        study = newStudy(policy=RANDOM)

        with pytest.raises(CompatibilityError) as raised:
            study.analyze("probe_analysis_v1")

        assert probe.ran == []
        assert "goal:level_set" in str(raised.value)
        assert "probe_analysis_v1" in str(raised.value)

    def test_a_real_analysis_that_answers_another_goal_is_refused_by_name(self) -> None:
        study = newStudy(policy=RANDOM)

        with pytest.raises(CompatibilityError) as raised:
            study.analyze("level_set_estimate_v1")

        assert "goal:level_set" in str(raised.value)

    def test_a_need_that_the_goal_does_not_meet_is_refused_also_for_a_pareto_problem(
        self,
    ) -> None:
        study = Study(
            problemOf(*continuous("y", "z")), maximize("y", "z"), policy=RANDOM, seed=1
        )

        with pytest.raises(CompatibilityError) as raised:
            study.analyze("best_observed_v1")

        assert "objectives:single" in str(raised.value)

    def test_it_is_refused_before_a_model_is_fitted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        study = newStudy()  # the composed policy: it has a surrogate, and 8 trials to fit
        fitted: list[object] = []

        def spy(*args: object, **kwargs: object) -> None:
            fitted.append(args)
            raise AssertionError("a model was fitted before the check")

        monkeypatch.setattr(Study, "surrogate", spy)

        with pytest.raises(CompatibilityError):
            study.analyze(
                "level_set_estimate_v1"
            )  # needs `goal:level_set`; the goal is optimize

        assert fitted == []

    def test_a_met_need_lets_it_run(self, componentKinds: KindTable) -> None:
        probe = defineProbeAnalysis(needs=frozenset({"goal:optimize", "objectives:single"}))

        newStudy(policy=RANDOM).analyze("probe_analysis_v1")

        assert len(probe.ran) == 1

    def test_the_policys_surrogate_meets_a_need_about_the_posterior(
        self, componentKinds: KindTable
    ) -> None:
        probe = defineProbeAnalysis(needs=frozenset({"posterior:gaussian"}))

        newStudy().analyze("probe_analysis_v1")

        assert len(probe.ran) == 1

    def test_a_policy_with_no_surrogate_does_not_meet_it_and_the_message_names_what_would(
        self, componentKinds: KindTable
    ) -> None:
        probe = defineProbeAnalysis(needs=frozenset({"posterior:gaussian"}))

        with pytest.raises(CompatibilityError) as raised:
            newStudy(policy=RANDOM).analyze("probe_analysis_v1")

        assert probe.ran == []
        assert "single_task_gp_v1" in str(raised.value)

    def test_the_analyses_of_one_call_are_all_checked_before_the_first_runs(
        self, componentKinds: KindTable
    ) -> None:
        fine = defineProbeAnalysis("fine_probe_v1")
        broken = defineProbeAnalysis("broken_probe_v1", needs=frozenset({"goal:level_set"}))
        study = newStudy(
            policy=RANDOM,
            analyses=[{"type": "fine_probe_v1"}, {"type": "broken_probe_v1"}],
        )

        with pytest.raises(CompatibilityError):
            study.analyze()

        assert fine.ran == [] and broken.ran == []

    def test_every_unmet_need_of_the_call_is_reported_together(
        self, componentKinds: KindTable
    ) -> None:
        defineProbeAnalysis("needs_level_set_v1", needs=frozenset({"goal:level_set"}))
        defineProbeAnalysis("needs_explore_v1", needs=frozenset({"goal:explore"}))
        study = newStudy(
            policy=RANDOM,
            analyses=[{"type": "needs_level_set_v1"}, {"type": "needs_explore_v1"}],
        )

        with pytest.raises(CompatibilityError) as raised:
            study.analyze()

        message = str(raised.value)
        assert "goal:level_set" in message and "goal:explore" in message

    def test_a_study_that_can_run_the_analysis_is_not_refused_at_construction_for_it(
        self, componentKinds: KindTable
    ) -> None:
        # The check is made when the analysis runs, because the model it reads can be named
        # at the call: a study with a policy that has no surrogate is built with an analysis
        # that needs one, and can still run it with `surrogate=`.
        probe = defineProbeAnalysis(needs=frozenset({"posterior:gaussian"}))

        study = newStudy(policy=RANDOM, analyses=[{"type": "probe_analysis_v1"}])
        study.analyze(surrogate=GP)

        assert len(probe.ran) == 1


class TestASurrogateNamedForTheCall:
    def test_it_meets_the_needs_that_the_policy_does_not(
        self, componentKinds: KindTable
    ) -> None:
        probe = defineProbeAnalysis(needs=frozenset({"posterior:gaussian"}))

        newStudy(policy=RANDOM).analyze("probe_analysis_v1", surrogate=GP)

        assert len(probe.ran) == 1

    def test_the_policys_own_surrogate_does_not_vouch_for_it(
        self, componentKinds: KindTable
    ) -> None:
        # The policy's GP has a Gaussian posterior and the classifier has not. An analysis of
        # a Gaussian posterior that is run on the classifier must be refused, whatever the
        # policy has.
        probe = defineProbeAnalysis(needs=frozenset({"posterior:gaussian"}))
        study = newStudy()
        study.analyze("probe_analysis_v1")  # the policy's own: fine
        probe.ran.clear()

        with pytest.raises(CompatibilityError):
            study.analyze("probe_analysis_v1", surrogate=CLASSIFIER)

        assert probe.ran == []

    def test_what_the_analysis_reads_is_the_surrogate_fitted_on_that_configuration(
        self, componentKinds: KindTable
    ) -> None:
        defineProbeAnalysis()
        study = newStudy(policy=RANDOM)

        result = study.analyze(
            {"type": "probe_analysis_v1", "use_model": True}, surrogate=MATERN
        )

        assert isinstance(result, ProbeResult)
        assert result.surrogate_id == id(study.surrogate(MATERN))
        assert result.observations == 8

    def test_it_is_not_kept_the_policy_and_the_configuration_are_as_they_were(
        self, componentKinds: KindTable
    ) -> None:
        defineProbeAnalysis()
        study = newStudy()
        before = study.toConfig()
        policy_surrogate = study.surrogate()

        study.analyze({"type": "probe_analysis_v1", "use_model": True}, surrogate=MATERN)

        assert study.toConfig() == before
        assert study.surrogate() is policy_surrogate

    def test_a_validated_configuration_names_it_as_well_as_a_mapping(
        self, componentKinds: KindTable
    ) -> None:
        from planexs.surrogates.SingleTaskGPConfig import SingleTaskGPConfig

        probe = defineProbeAnalysis(needs=frozenset({"posterior:gaussian"}))

        newStudy(policy=RANDOM).analyze("probe_analysis_v1", surrogate=SingleTaskGPConfig())

        assert len(probe.ran) == 1

    def test_it_applies_to_every_analysis_of_a_call_with_no_argument(
        self, componentKinds: KindTable
    ) -> None:
        defineProbeAnalysis()
        study = newStudy(
            policy=RANDOM,
            analyses=[
                {"type": "probe_analysis_v1", "use_model": True, "label": "a"},
                {"type": "probe_analysis_v1", "use_model": True, "label": "b"},
            ],
        )

        first, second = study.analyze(surrogate=GP)

        assert first.surrogate_id == second.surrogate_id  # type: ignore[attr-defined]


class TestTheModelAnAnalysisReads:
    def test_it_is_the_policys_own_surrogate_from_the_cache(
        self, componentKinds: KindTable
    ) -> None:
        defineProbeAnalysis()
        study = newStudy()

        result = study.analyze({"type": "probe_analysis_v1", "use_model": True})

        assert isinstance(result, ProbeResult)
        assert result.surrogate_id == id(study.surrogate())
        assert result.observations == 8

    def test_the_analyses_of_one_call_share_one_fit(self, componentKinds: KindTable) -> None:
        defineProbeAnalysis()
        study = newStudy(
            analyses=[
                {"type": "probe_analysis_v1", "use_model": True, "label": "a"},
                {"type": "probe_analysis_v1", "use_model": True, "label": "b"},
            ]
        )

        first, second = study.analyze()

        assert first.surrogate_id is not None  # type: ignore[attr-defined]
        assert first.surrogate_id == second.surrogate_id  # type: ignore[attr-defined]

    def test_an_analysis_that_does_not_ask_never_pays_for_a_fit(
        self, componentKinds: KindTable, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        defineProbeAnalysis()
        study = newStudy()

        def refuse(*args: object, **kwargs: object) -> None:
            raise AssertionError("the surrogate was asked for")

        monkeypatch.setattr(Study, "surrogate", refuse)

        study.analyze("probe_analysis_v1")  # `use_model` is false

    def test_a_policy_with_no_surrogate_and_none_named_says_so_when_it_is_asked(
        self, componentKinds: KindTable
    ) -> None:
        defineProbeAnalysis()  # it declares no need, so the check passes; the ask fails

        with pytest.raises(ConfigError, match="surrogate"):
            newStudy(policy=RANDOM).analyze({"type": "probe_analysis_v1", "use_model": True})

    def test_too_few_trials_is_not_an_invalid_request_and_is_passed_on_unchanged(
        self, componentKinds: KindTable
    ) -> None:
        defineProbeAnalysis()
        study = newStudy(1)

        with pytest.raises(ModelNotReadyError):
            study.analyze({"type": "probe_analysis_v1", "use_model": True})


class TestWhatAnAnalysisIsGiven:
    def test_the_state_says_what_the_study_holds_now(self, componentKinds: KindTable) -> None:
        probe = defineProbeAnalysis()
        study = newStudy(5, policy=RANDOM)
        study.ask(1)  # a pending trial: the point was suggested and not yet reported

        result = study.analyze("probe_analysis_v1")
        (state, _) = probe.ran[0]

        assert isinstance(result, ProbeResult)
        assert (result.n_completed, result.n_pending, result.n_trials) == (5, 1, 6)
        assert result.history_version == study.history_version == state.history_version
        assert state.problem is study.problem
        assert state.goal is study.goal
        assert [t.id for t in state.trials] == [t.id for t in study.trials()]

    def test_the_ask_index_is_the_number_of_asks_made_and_keys_the_random_stream(
        self, componentKinds: KindTable
    ) -> None:
        defineProbeAnalysis()
        study = newStudy(2, policy=RANDOM)
        before = study.analyze("probe_analysis_v1")

        study.ask(1)
        study.ask(2)
        after = study.analyze("probe_analysis_v1")

        assert isinstance(before, ProbeResult) and isinstance(after, ProbeResult)
        assert (before.ask_index, after.ask_index) == (0, 2)
        assert after.ask_index == study.ask_count
        # The stream is derived for the ask index, so it moves with it and with nothing else.
        assert before.draw != after.draw

    def test_it_is_a_snapshot_a_trial_that_arrives_later_is_not_in_it(
        self, componentKinds: KindTable
    ) -> None:
        probe = defineProbeAnalysis()
        study = newStudy(3, policy=RANDOM)

        study.analyze("probe_analysis_v1")
        study.attach({"x": 0.99}, {"y": 0.0})

        (state, _) = probe.ran[0]
        assert len(state.trials) == 3 and len(study.trials()) == 4

    def test_it_is_handed_the_state_and_a_provider_and_never_the_study(
        self, componentKinds: KindTable
    ) -> None:
        probe = defineProbeAnalysis()

        newStudy(policy=RANDOM).analyze("probe_analysis_v1")

        (state, provider) = probe.ran[0]
        assert not isinstance(state, Study) and not isinstance(provider, Study)
        assert isinstance(provider, StudySurrogateProvider)
        assert not hasattr(provider, "attach") and not hasattr(provider, "tell")

    def test_the_random_numbers_come_from_the_study_seed_and_are_the_same_each_time(
        self, componentKinds: KindTable
    ) -> None:
        defineProbeAnalysis()
        study = newStudy(policy=RANDOM, seed=11)

        first = study.analyze("probe_analysis_v1")
        second = study.analyze("probe_analysis_v1")
        other = newStudy(policy=RANDOM, seed=12).analyze("probe_analysis_v1")

        assert isinstance(first, ProbeResult) and isinstance(second, ProbeResult)
        assert isinstance(other, ProbeResult)
        assert first.draw == second.draw
        assert first.draw != other.draw

    def test_the_same_seed_gives_the_same_numbers_in_another_study(
        self, componentKinds: KindTable
    ) -> None:
        defineProbeAnalysis()

        a = newStudy(policy=RANDOM, seed=5).analyze("probe_analysis_v1")
        b = newStudy(policy=RANDOM, seed=5).analyze("probe_analysis_v1")

        assert a == b


class TestItChangesNothing:
    def test_the_history_the_configuration_and_the_policy_state_are_as_they_were(self) -> None:
        study = newStudy(policy=RANDOM)
        study.ask(1)
        before = (
            study.history_version,
            study.trials(),
            study.toConfig(),
            study.componentStates(),
        )

        study.analyze()
        study.analyze("best_observed_v1")

        assert before == (
            study.history_version,
            study.trials(),
            study.toConfig(),
            study.componentStates(),
        )

    def test_it_can_be_run_on_an_empty_study(self) -> None:
        study = Study(problemOf(), maximize("y"), policy=RANDOM, seed=1)

        (result,) = study.analyze()

        assert isinstance(result, BestPointResult)
        assert result.parameters is None


class TestAWrongRequest:
    def test_an_unknown_name_carries_the_path_and_lists_the_analyses_that_exist(self) -> None:
        with pytest.raises(ConfigError) as raised:
            newStudy(policy=RANDOM).analyze("best_obseved_v1")

        assert raised.value.field_path == "analysis.type"
        assert "best_observed_v1" in str(raised.value)

    def test_a_wrong_setting_carries_the_path_of_the_field(self) -> None:
        with pytest.raises(ConfigError) as raised:
            newStudy(policy=RANDOM).analyze(
                {"type": "best_observed_v1", "respect_outcome_constraints": "yes"}
            )

        assert raised.value.field_path == "analysis.respect_outcome_constraints"

    @pytest.mark.parametrize("given", [3, 2.5, ["best_observed_v1"], object()])
    def test_something_that_is_not_an_analysis_is_refused(self, given: Any) -> None:
        with pytest.raises(ConfigError) as raised:
            newStudy(policy=RANDOM).analyze(given)

        assert raised.value.field_path == "analysis"

    def test_an_unknown_surrogate_carries_its_own_path(self) -> None:
        with pytest.raises(ConfigError) as raised:
            newStudy(policy=RANDOM).analyze("best_observed_v1", surrogate={"type": "nope_v1"})

        assert raised.value.field_path == "surrogate.type"

    def test_a_surrogate_that_is_not_a_configuration_is_refused(self) -> None:
        with pytest.raises(ConfigError) as raised:
            newStudy(policy=RANDOM).analyze("best_observed_v1", surrogate="single_task_gp_v1")  # type: ignore[arg-type]

        assert raised.value.field_path == "surrogate"

    def test_a_refused_request_changes_nothing(self, componentKinds: KindTable) -> None:
        defineProbeAnalysis(needs=frozenset({"goal:level_set"}))
        study = newStudy(policy=RANDOM)
        before = (study.history_version, study.toConfig())

        with pytest.raises(CompatibilityError):
            study.analyze("probe_analysis_v1")
        with pytest.raises(ConfigError):
            study.analyze("nope_v1")

        assert before == (study.history_version, study.toConfig())
