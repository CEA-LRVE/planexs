"""`Study.surrogate()` (roadmap task P6-14, specification 5.6, 5.13, FR16, FR22).

Nothing here is a fake: the policy is the real composed policy with the exact GP, `qlog_nei_v1`
and `botorch_mixed_v1`, and the surrogate is a real fitted GP. "The policy's last ask" is made
by giving the policy the view that the study builds, at a history that nothing changes, and the
acquisition builder that it calls is watched, so that the surrogate it was given is known and
not inferred. It is not made with `Study.ask`, which records the suggestions as pending trials
and so raises the history version, and the cache is keyed by it: the surrogate of the study
after a real ask is a new fit of the same completed trials (see `TestTheSurrogateAfterAnAsk` in
`test_study_ask.py`, and the note of roadmap task P6-10).

The numbers that are asserted were measured. The exact GP fitted to `-(x - 0.5) ** 2` at the
eight points 0.1 to 0.8 is off by 0.0019 at worst at 0.25, 0.35, 0.55 and 0.75, and 0.01 is
about five times that.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from botorch.models.model import Model
from study_fakes import composed, continuous, explore, levelSet, maximize, problemOf

import planexs.surrogates  # noqa: F401
from planexs import Real, SearchSpace
from planexs.acquisition.QLogNEIBuilder import QLogNEIBuilder
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.domain.Outcome import Outcome
from planexs.domain.ParameterizationError import ParameterizationError
from planexs.domain.Problem import Problem
from planexs.policies.ComposedPolicy import ComposedPolicy
from planexs.study.Study import Study
from planexs.surrogates.buildSurrogate import buildSurrogate
from planexs.surrogates.BuildSurrogateConfig import BuildSurrogateConfig
from planexs.surrogates.PredictionConfig import PredictionConfig
from planexs.surrogates.resolveSurrogateConfig import resolveSurrogateConfig
from planexs.surrogates.SingleTaskGPConfig import SingleTaskGPConfig
from planexs.surrogates.Surrogate import Surrogate

#: How far the fitted GP may be from `-(x - 0.5) ** 2` at the probe points. Measured: 0.0019 at
#: worst; 0.01 is about five times that.
GP_ERROR = 0.01

PROBES = [0.25, 0.35, 0.55, 0.75]
MATERN = {"type": "single_task_gp_v1", "kernel": {"type": "matern_v1", "nu": 1.5}}
RANDOM_POLICY = {"type": "random_policy_v1"}
LOOSE_GRID = {"grid_tolerance": 1e-3}
OFF_GRID = 0.3 + 3e-5  # 3e-4 steps off the grid 0, 0.1, ..., 1: the default tolerance is 1e-9


def hill(x: float) -> float:
    """The function the history is observed from: a hill with its top at 0.5."""
    return -((x - 0.5) ** 2)


def newStudy(
    n_completed: int = 8,
    *,
    policy: Any = None,
    seed: int = 3,
    **settings: Any,
) -> Study:
    """A study over one real `x` with the composed policy and `n_completed` completed trials.

    The trials are attached at `x = 0.1, 0.2, ...` with the value `hill(x)`.
    """
    study = Study(
        problemOf(),
        maximize("y"),
        policy=composed() if policy is None else policy,
        seed=seed,
        **settings,
    )
    for i in range(1, n_completed + 1):
        study.attach({"x": i / 10}, {"y": hill(i / 10)})
    return study


def composedPolicyOf(study: Study) -> ComposedPolicy:
    """The study's policy, as the composed policy that it is."""
    assert isinstance(study.policy, ComposedPolicy)
    return study.policy


def askLikeTheStudy(study: Study, n: int = 1) -> list[dict[str, Any]]:
    """Asks the policy for `n` points with the view that the study builds, as `ask` will.

    The view is built here from what the study exposes: the problem, the goal, its trials, the
    history version, the index of the first ask and the random sources of its seed. Nothing is
    recorded, so the history stays at the version that the policy saw.
    """
    from planexs.core.RngTree import RngTree
    from planexs.policies.StudyStateView import StudyStateView

    view = StudyStateView(
        problem=study.problem,
        goal=study.goal,
        trials=study.trials(),
        history_version=study.history_version,
        ask_index=0,
        random_sources=RngTree(study.seed),
    )
    return [dict(s.parameters) for s in study.policy.suggest(view, n)]


@pytest.fixture
def surrogatesGivenToTheAcquisition(monkeypatch: pytest.MonkeyPatch) -> list[Surrogate]:
    """The surrogate that `qlog_nei_v1` is built on, each time the policy builds it.

    The builder class is the real one, and its `build` is wrapped, so that it does what it
    did and the surrogate it was handed is noted.
    """
    seen: list[Surrogate] = []
    builder = QLogNEIBuilder
    original: Callable[..., Any] = builder.build

    def watching(self: Any, context: Any) -> Any:
        seen.append(context.surrogate)
        return original(self, context)

    monkeypatch.setattr(builder, "build", watching)
    return seen


class TestThePoliciesSurrogate:
    def test_it_is_the_very_object_the_policy_used_for_its_last_ask(
        self, surrogatesGivenToTheAcquisition: list[Surrogate]
    ) -> None:
        study = newStudy()
        cache = composedPolicyOf(study).surrogate_cache

        points = askLikeTheStudy(study)

        assert len(points) == 1
        assert len(surrogatesGivenToTheAcquisition) == 1
        used = surrogatesGivenToTheAcquisition[0]
        assert study.surrogate() is used
        # The same entry of the same cache: the ask fitted once, the study's read did not.
        assert (cache.misses, cache.hits) == (1, 1)

    def test_it_is_the_native_model_that_the_policy_used(
        self, surrogatesGivenToTheAcquisition: list[Surrogate]
    ) -> None:
        study = newStudy()

        askLikeTheStudy(study)

        model = study.surrogate().model
        assert isinstance(model, Model)
        assert model is surrogatesGivenToTheAcquisition[0].model

    def test_reading_it_first_means_the_next_ask_reuses_the_fit(
        self, surrogatesGivenToTheAcquisition: list[Surrogate]
    ) -> None:
        study = newStudy()
        cache = composedPolicyOf(study).surrogate_cache

        surrogate = study.surrogate()
        askLikeTheStudy(study)

        assert surrogatesGivenToTheAcquisition == [surrogate]
        assert surrogatesGivenToTheAcquisition[0] is surrogate
        assert (cache.misses, cache.hits) == (1, 1)

    def test_reading_it_twice_with_no_trial_in_between_does_not_refit(self) -> None:
        study = newStudy()
        cache = composedPolicyOf(study).surrogate_cache

        first = study.surrogate()
        second = study.surrogate()

        assert second is first
        assert (cache.misses, cache.hits) == (1, 1)

    def test_a_new_trial_gives_a_new_surrogate_and_leaves_the_old_one_as_it_was(self) -> None:
        study = newStudy()
        old = study.surrogate()

        study.attach({"x": 0.85}, {"y": hill(0.85)})
        new = study.surrogate()

        assert new is not old
        assert (old.status.n_observations, new.status.n_observations) == (8, 9)

    def test_it_is_a_fit_of_the_completed_trials(self) -> None:
        surrogate = newStudy().surrogate()

        means = surrogate.predict([{"x": x} for x in PROBES]).mean["y"]

        for x, mean in zip(PROBES, means, strict=True):
            assert mean == pytest.approx(hill(x), abs=GP_ERROR)

    def test_only_completed_trials_are_fitted(self) -> None:
        study = newStudy()
        study.attach({"x": 0.9}, reason="the furnace tripped")

        assert study.surrogate().status.n_observations == 8

    def test_it_is_a_surrogate_that_describes_the_latent_function(self) -> None:
        prediction = newStudy().surrogate().predict([{"x": 0.3}], PredictionConfig())

        assert prediction.space == "latent"
        assert prediction.includes_observation_noise is False


class TestWhenThereIsTooLittleData:
    @pytest.mark.parametrize("n_completed", [0, 1])
    def test_it_is_a_model_not_ready_error(self, n_completed: int) -> None:
        study = newStudy(n_completed)

        with pytest.raises(ModelNotReadyError, match="at least 2"):
            study.surrogate()

    def test_failed_trials_do_not_count_towards_the_data(self) -> None:
        study = newStudy(1)
        study.attach({"x": 0.6}, reason="it broke")
        study.attach({"x": 0.7}, reason="it broke again")

        with pytest.raises(ModelNotReadyError):
            study.surrogate()

    def test_the_failure_is_not_stored_so_the_next_trial_makes_it_work(self) -> None:
        study = newStudy(1)
        with pytest.raises(ModelNotReadyError):
            study.surrogate()

        study.attach({"x": 0.6}, {"y": hill(0.6)})

        assert study.surrogate().status.n_observations == 2

    def test_an_explicit_configuration_reports_it_the_same_way(self) -> None:
        study = newStudy(1)

        with pytest.raises(ModelNotReadyError):
            study.surrogate(MATERN)


class TestReadingTheModelNeverChangesTheNextAsk:
    def test_reading_the_policys_surrogate_first_gives_the_same_suggestion(self) -> None:
        plain = newStudy()
        reader = newStudy()

        reader.surrogate()

        assert askLikeTheStudy(reader, 3) == askLikeTheStudy(plain, 3)

    def test_fitting_an_explicit_configuration_first_gives_the_same_suggestion(self) -> None:
        plain = newStudy()
        reader = newStudy()

        reader.surrogate(MATERN)

        assert askLikeTheStudy(reader, 3) == askLikeTheStudy(plain, 3)

    def test_neither_touches_the_global_random_state(self) -> None:
        study = newStudy()
        before = torch.get_rng_state()

        study.surrogate()
        study.surrogate(MATERN)

        assert torch.equal(torch.get_rng_state(), before)


class TestAnExplicitConfiguration:
    def test_it_is_a_surrogate_of_the_configured_kind(self) -> None:
        study = newStudy()

        explicit = study.surrogate(MATERN)
        policys = study.surrogate()

        assert type(explicit.model.covar_module).__name__ == "MaternKernel"
        assert type(policys.model.covar_module).__name__ != "MaternKernel"
        assert explicit is not policys

    def test_it_fits_the_completed_trials(self) -> None:
        explicit = newStudy().surrogate(MATERN)

        means = explicit.predict([{"x": x} for x in PROBES]).mean["y"]

        assert explicit.status.n_observations == 8
        for x, mean in zip(PROBES, means, strict=True):
            assert mean == pytest.approx(hill(x), abs=GP_ERROR)

    def test_the_policy_its_surrogate_and_its_cache_are_left_alone(self) -> None:
        study = newStudy()
        cache = composedPolicyOf(study).surrogate_cache
        policys = study.surrogate()
        before = (cache.misses, cache.hits)

        study.surrogate(MATERN)

        assert (cache.misses, cache.hits) == before
        assert study.surrogate() is policys

    def test_the_same_configuration_again_is_the_same_object(self) -> None:
        study = newStudy()

        first = study.surrogate(MATERN)

        assert study.surrogate(MATERN) is first

    def test_a_mapping_and_an_equal_configuration_object_are_one_entry(self) -> None:
        study = newStudy()
        as_object = resolveSurrogateConfig(MATERN)

        first = study.surrogate(MATERN)

        assert isinstance(as_object, ComponentConfig)
        assert study.surrogate(as_object) is first

    def test_a_different_configuration_is_another_surrogate(self) -> None:
        study = newStudy()

        first = study.surrogate(MATERN)
        other = study.surrogate({**MATERN, "kernel": {"type": "matern_v1", "nu": 2.5}})

        assert other is not first

    def test_a_new_trial_invalidates_it(self) -> None:
        study = newStudy()
        first = study.surrogate(MATERN)

        study.attach({"x": 0.85}, {"y": hill(0.85)})

        second = study.surrogate(MATERN)
        assert second is not first
        assert second.status.n_observations == 9

    def test_it_is_the_surrogate_that_buildSurrogate_gives_on_the_trials_of_the_study(
        self,
    ) -> None:
        study = newStudy(seed=17)

        from_study = study.surrogate(MATERN)
        alone = buildSurrogate(
            study.problem,
            MATERN,
            study.trials(),
            BuildSurrogateConfig(
                runtime=study.runtime,
                parameterization_check=study.parameterization_check,
                seed=study.seed,
            ),
        )

        assert list(from_study.predict([{"x": x} for x in PROBES]).mean["y"]) == list(
            alone.predict([{"x": x} for x in PROBES]).mean["y"]
        )

    @pytest.mark.filterwarnings("ignore:The model inputs are of type torch.float32")
    @pytest.mark.filterwarnings("ignore:.*scipy_minimize.* terminated")
    def test_the_runtime_settings_of_the_study_reach_it(self) -> None:
        study = newStudy(runtime={"dtype": "float32"})

        assert study.surrogate(MATERN).model.train_inputs[0].dtype == torch.float32

    def test_an_unknown_surrogate_type_lists_the_registered_names(self) -> None:
        with pytest.raises(ConfigError) as caught:
            newStudy().surrogate({"type": "no_such_gp_v1"})

        assert "single_task_gp_v1" in str(caught.value)

    def test_a_bad_field_carries_its_path(self) -> None:
        with pytest.raises(ConfigError) as caught:
            newStudy().surrogate(
                {"type": "single_task_gp_v1", "kernel": {"type": "matern_v1", "nu": 9}}
            )

        assert caught.value.field_path == "kernel.nu"

    def test_a_configuration_that_is_neither_a_mapping_nor_an_object_is_refused(self) -> None:
        with pytest.raises(ConfigError):
            newStudy().surrogate("single_task_gp_v1")  # type: ignore[arg-type]

    def test_a_validated_configuration_object_is_accepted(self) -> None:
        study = newStudy()

        surrogate = study.surrogate(SingleTaskGPConfig())

        assert surrogate.status.n_observations == 8


class TestAStudyWhosePolicyHasNoSurrogate:
    def test_asking_for_the_policys_surrogate_names_the_policy_and_the_way_out(self) -> None:
        study = newStudy(policy=RANDOM_POLICY)

        with pytest.raises(ConfigError) as caught:
            study.surrogate()

        assert "random_policy_v1" in str(caught.value)
        assert "study.surrogate(" in str(caught.value)

    def test_an_explicit_configuration_fits_the_trials_all_the_same(self) -> None:
        study = newStudy(policy=RANDOM_POLICY)

        surrogate = study.surrogate({"type": "single_task_gp_v1"})

        means = surrogate.predict([{"x": x} for x in PROBES]).mean["y"]
        for x, mean in zip(PROBES, means, strict=True):
            assert mean == pytest.approx(hill(x), abs=GP_ERROR)

    def test_the_classifier_of_a_binary_outcome_is_fitted_on_the_labels_of_the_study(
        self,
    ) -> None:
        # Forty labels of the half-line `x > 0.5`, attached from outside to a study that is
        # driven by random search: the study has no model of its own and the caller brings one.
        study = Study(
            problemOf(Outcome(name="y", type="binary")),
            levelSet("y", 0.5),
            policy=RANDOM_POLICY,
            seed=1,
        )
        for i in range(40):
            x = (i + 0.5) / 40
            study.attach({"x": x}, {"y": x > 0.5})

        surrogate = study.surrogate({"type": "variational_gp_classifier_v1"})

        probabilities = surrogate.predict(
            [{"x": 0.1}, {"x": 0.9}], PredictionConfig(through_link=True)
        )
        assert probabilities.space == "response"
        assert probabilities.mean["y"][0] < 0.5 < probabilities.mean["y"][1]


class TestTheStudyAsAProviderOfSurrogates:
    def test_it_honours_the_protocol_that_analyses_are_given(self) -> None:
        def modelOf(provider: SurrogateProvider) -> Surrogate:
            return provider.surrogate()

        study = newStudy()

        assert modelOf(study) is study.surrogate()

    def test_it_works_for_a_goal_that_is_not_optimization(self) -> None:
        study = Study(
            problemOf(*continuous("y")),
            explore("y"),
            policy={
                "type": "composed_v1",
                "design": {"type": "sobol_v1", "n_points": 4},
                "surrogate": {"type": "single_task_gp_v1"},
                "acquisition": {"type": "neg_integrated_variance_v1"},
                "acquisition_optimizer": {"type": "botorch_mixed_v1"},
            },
            seed=2,
        )
        for i in range(1, 6):
            study.attach({"x": i / 10}, {"y": hill(i / 10)})

        assert study.surrogate().status.n_observations == 5


CLASSIFIER = {"type": "variational_gp_classifier_v1"}
CLASSIFIER_PROBES = [{"x": 0.3}, {"x": 0.52}]


def labelledStudy(seed: int = 5, count: int = 30) -> Study:
    """A study of one binary outcome with the default recipe of a level-set goal (a classifier
    with the straddle), and `count` labels of the half-line `x > 0.5` attached to it."""
    study = Study(problemOf(Outcome(name="y", type="binary")), levelSet("y"), seed=seed)
    for i in range(count):
        x = (i + 0.5) / count
        study.attach({"x": x}, {"y": x > 0.5})
    return study


def latentMeans(surrogate: Surrogate) -> list[float]:
    """The latent mean of the classifier at two points."""
    return list(surrogate.predict(CLASSIFIER_PROBES).mean["y"])


class TestWithAFitThatDrawsRandomNumbers:
    """The exact GP's fit does not depend on the seed, so these tests use the classifier, whose
    variational fit starts from a draw (measured: seeds 1 and 2 differ by 0.005 in the latent
    mean at 0.3), and where a wrong stream is therefore a different model."""

    def test_the_default_recipe_of_the_goal_has_a_classifier(self) -> None:
        study = labelledStudy()

        assert (
            study.resolvedPolicyConfig()["surrogate"]["type"] == "variational_gp_classifier_v1"
        )
        assert study.surrogate().link is not None

    def test_the_policys_surrogate_is_fitted_on_the_stream_of_the_next_ask(self) -> None:
        # Read through the study, and fitted by the policy itself for ask 0 of a twin study:
        # the same stream, so the same model to the last bit.
        read = labelledStudy().surrogate()
        twin = labelledStudy()
        from planexs.core.RngTree import RngTree
        from planexs.policies.StudyStateView import StudyStateView

        view = StudyStateView(
            problem=twin.problem,
            goal=twin.goal,
            trials=twin.trials(),
            history_version=twin.history_version,
            ask_index=0,
            random_sources=RngTree(twin.seed),
        )

        fitted_by_the_policy = composedPolicyOf(twin).surrogate(view)

        assert latentMeans(read) == latentMeans(fitted_by_the_policy)

    def test_reading_the_model_first_gives_the_same_next_suggestion(self) -> None:
        plain = labelledStudy()
        reader = labelledStudy()

        reader.surrogate()

        # One point: the straddle takes no pending points, so it cannot build a batch.
        assert askLikeTheStudy(reader, 1) == askLikeTheStudy(plain, 1)

    def test_an_explicit_configuration_is_fitted_on_the_stream_of_the_study_seed(self) -> None:
        study = labelledStudy(seed=5)

        from_study = study.surrogate(CLASSIFIER)

        def alone(seed: int) -> Surrogate:
            return buildSurrogate(
                study.problem,
                CLASSIFIER,
                study.trials(),
                BuildSurrogateConfig(
                    runtime=study.runtime,
                    parameterization_check=study.parameterization_check,
                    seed=seed,
                ),
            )

        assert latentMeans(from_study) == latentMeans(alone(study.seed))
        assert latentMeans(from_study) != latentMeans(alone(study.seed + 1))

    def test_two_studies_with_the_same_seed_give_the_same_explicit_surrogate(self) -> None:
        assert latentMeans(labelledStudy(seed=8).surrogate(CLASSIFIER)) == latentMeans(
            labelledStudy(seed=8).surrogate(CLASSIFIER)
        )


class TestTheStudysTolerancesReachTheSurrogate:
    """A study that accepts a point can ask its own surrogate about it (the finding (b) of
    task P6-12): the tolerances of its parameterization check travel with the surrogate."""

    def steppedStudy(self, **settings: Any) -> Study:
        problem = Problem(
            search_space=SearchSpace([Real("x", 0.0, 1.0, step_size=0.1)]),
            outcomes=[Outcome(name="y", type="continuous")],
        )
        study = Study(problem, maximize("y"), policy=composed(), seed=3, **settings)
        for i in range(1, 9):
            study.attach({"x": i / 10}, {"y": hill(i / 10)})
        return study

    def test_the_policys_surrogate_accepts_what_the_study_accepted(self) -> None:
        study = self.steppedStudy(parameterization_check=LOOSE_GRID)
        study.attach({"x": OFF_GRID}, {"y": hill(0.3)})

        mean = study.surrogate().predict([{"x": OFF_GRID}]).mean["y"][0]

        assert mean == pytest.approx(hill(0.3), abs=GP_ERROR)

    def test_an_explicit_surrogate_accepts_it_too(self) -> None:
        study = self.steppedStudy(parameterization_check=LOOSE_GRID)
        study.attach({"x": OFF_GRID}, {"y": hill(0.3)})

        mean = study.surrogate(MATERN).predict([{"x": OFF_GRID}]).mean["y"][0]

        assert mean == pytest.approx(hill(0.3), abs=GP_ERROR)

    def test_a_study_with_the_default_tolerances_refuses_the_point_everywhere(self) -> None:
        study = self.steppedStudy()

        with pytest.raises(ParameterizationError):
            study.attach({"x": OFF_GRID}, {"y": hill(0.3)})
        with pytest.raises(ParameterizationError):
            study.surrogate().predict([{"x": OFF_GRID}])
        with pytest.raises(ParameterizationError):
            study.surrogate(MATERN).predict([{"x": OFF_GRID}])
