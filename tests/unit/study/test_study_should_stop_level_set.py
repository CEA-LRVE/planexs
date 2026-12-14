"""`Study.shouldStop` with the `level_set_resolved_v1` criterion, on real surrogates (roadmap
task P7-10, specification 5.10, 5.13, FR20, FR28).

What is tested: that the criterion continues while the history is too short for a model and
while the fit is flagged low-data, and stops once the level set of a known function is
resolved, with the exact GP and with the classifier; that it reads the same level set that
`Study.analyze` reports and the same model that `surrogate()` keeps (one fit, not two); that
the settings of the nested estimate reach the decision; that a study with no model-reading
criterion never fits one; that the study refuses the criterion when it is built if it cannot
work; and that the configuration survives a round trip.

The numbers come from measurements, stated where they are used: the function is `y = x * x`
with the level 0.25 (crossing at `x = 0.5`) and the points are attached in a fixed order, so
the share of uncertain candidates is a deterministic function of how many have been attached.
"""

from __future__ import annotations

from typing import Any

import pytest
from study_component_fakes import defineProbeCriterion
from study_fakes import levelSet, maximize, problemOf

from planexs.analyses.LevelSetEstimateResult import LevelSetEstimateResult
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.domain.Outcome import Outcome
from planexs.goals.LevelSetGoal import LevelSetGoal
from planexs.goals.LevelSetGoalConfig import LevelSetGoalConfig
from planexs.study.Study import Study
from planexs.study.StudySurrogateProvider import StudySurrogateProvider

#: The points of the continuous studies, in the order they are attached. After 5, 6 and 7 of
#: them the share of uncertain candidates (default band, 1024 candidates) is 0.085, 0.060 and
#: 0.040, so a threshold of 0.05 is crossed between the sixth and the seventh.
XS = [0.0, 1.0, 0.5, 0.25, 0.75, 0.4, 0.6, 0.9, 0.1, 0.55, 0.45, 0.35]

#: The same for the classifier, which is labelled 1 above 0.5: with a band of 0.5 the share of
#: uncertain candidates is 0.092 after 11 labels, so a threshold of 0.2 is passed by then; with
#: the default band it is still 0.79 after 12.
PHASE_XS = [0.0, 1.0, 0.5, 0.25, 0.75, 0.4, 0.6, 0.9, 0.1, 0.55, 0.45, 0.35, 0.65]

NARROW = {"type": "level_set_estimate_v1", "band_width": 0.5}


def fitsOf(study: Study) -> int:
    """How many surrogates the policy's own cache has fitted so far: its misses.

    A miss is a fit, and a hit is a surrogate that was already there, so this counts the work
    and not the requests. It is the cache that `Study.surrogate()` and the composed policy
    share, which is the point of the tests that use it.
    """
    cache = study._policy.surrogate_cache  # type: ignore[attr-defined]
    return int(cache.misses)


def resolved(threshold: float, **settings: Any) -> dict[str, Any]:
    """The configuration of the criterion with `threshold` and the settings given."""
    return {
        "type": "level_set_resolved_v1",
        "uncertain_fraction_threshold": threshold,
        **settings,
    }


def continuousStudy(n: int, threshold: float = 0.05, **settings: Any) -> Study:
    """A level-set study of `y = x * x` at 0.25, with `n` points attached and the criterion."""
    study = Study(
        problemOf(),
        levelSet("y", 0.25),
        seed=3,
        stopping=[resolved(threshold, **settings)],
    )
    for x in XS[:n]:
        study.attach({"x": x}, {"y": x * x})
    return study


def phaseStudy(n: int, threshold: float = 0.2, **settings: Any) -> Study:
    """A level-set study of a phase that is 1 above `x = 0.5`, with `n` labels attached."""
    study = Study(
        problemOf(Outcome(name="phase", type="binary")),
        LevelSetGoal(LevelSetGoalConfig(outcome="phase")),
        seed=3,
        stopping=[resolved(threshold, **settings)],
    )
    for x in PHASE_XS[:n]:
        study.attach({"x": x}, {"phase": int(x > 0.5)})
    return study


class TestTheExactGP:
    def test_a_history_too_short_for_a_model_continues_and_says_why(self) -> None:
        answer = continuousStudy(1).shouldStop()

        assert answer.stop is False
        assert "cannot be made yet" in answer.reason
        assert "needs at least 2" in answer.reason

    def test_a_fit_the_surrogate_flags_low_data_cannot_end_the_study(self) -> None:
        # Four observations are fewer than the five of the surrogate's own low-data threshold.
        answer = continuousStudy(4, threshold=1.0).shouldStop()

        assert answer.stop is False
        assert "flags as low-data" in answer.reason
        assert "fitted on 4 observations" in answer.reason

    def test_it_continues_while_the_share_is_above_the_threshold(self) -> None:
        answer = continuousStudy(6).shouldStop()

        assert answer.stop is False
        assert "not below the threshold of 0.05" in answer.reason

    def test_it_stops_once_the_level_set_is_resolved(self) -> None:
        answer = continuousStudy(7).shouldStop()

        assert answer.stop is True
        assert "below the threshold of 0.05" in answer.reason
        assert "so the level set is resolved" in answer.reason

    def test_it_stays_stopped_as_more_points_arrive(self) -> None:
        assert all(continuousStudy(n).shouldStop().stop for n in (9, 12))

    def test_the_decision_names_the_criterion_and_the_history_it_was_made_on(self) -> None:
        study = continuousStudy(7)

        answer = study.shouldStop()

        (decision,) = answer.decisions
        assert decision.criterion == "level_set_resolved_v1"
        assert decision.history_version == study.history_version == answer.history_version


class TestTheClassifier:
    def test_it_continues_on_a_handful_of_labels(self) -> None:
        answer = phaseStudy(6, estimate=NARROW).shouldStop()

        assert answer.stop is False
        assert "flags as low-data" in answer.reason

    def test_it_stops_once_the_boundary_is_resolved_with_a_band_that_suits_a_classifier(
        self,
    ) -> None:
        answer = phaseStudy(12, estimate=NARROW).shouldStop()

        assert answer.stop is True
        assert "of 'phase'" in answer.reason
        assert "level 0.5" in answer.reason

    def test_the_default_band_is_so_wide_on_a_classifier_that_the_same_data_does_not_resolve(
        self,
    ) -> None:
        # The band is on the latent function of the classifier, which is wide until many labels
        # have been seen: the nested estimate is the knob for it, not the threshold alone.
        answer = phaseStudy(12).shouldStop()

        assert answer.stop is False
        assert "not below the threshold of 0.2" in answer.reason


class TestTheSettingsOfTheEstimate:
    def test_a_narrower_band_resolves_the_level_set_that_the_default_has_not(self) -> None:
        default = continuousStudy(6)
        narrow = continuousStudy(6, estimate=NARROW)

        assert default.shouldStop().stop is False
        assert narrow.shouldStop().stop is True

    def test_the_number_of_candidates_is_the_estimates_and_shows_in_the_reason(self) -> None:
        study = continuousStudy(
            7, estimate={"type": "level_set_estimate_v1", "n_candidates": 64}
        )

        assert "of the 64 candidates" in study.shouldStop().reason

    def test_the_low_data_rule_can_be_turned_off(self) -> None:
        strict = continuousStudy(4, threshold=1.0)
        lenient = continuousStudy(4, threshold=1.0, stop_on_low_data_fit=True)

        assert strict.shouldStop().stop is False
        assert lenient.shouldStop().stop is True


class TestItReadsWhatTheStudyReports:
    def test_the_counts_are_those_of_the_level_set_estimate_of_analyze(self) -> None:
        study = continuousStudy(7)

        reason = study.shouldStop().reason
        estimate = study.analyze("level_set_estimate_v1")

        assert isinstance(estimate, LevelSetEstimateResult)
        assert f"{estimate.n_uncertain} of the {estimate.n_candidates} candidates" in reason

    def test_the_criterion_and_the_surrogate_of_the_study_share_one_fit(self) -> None:
        study = continuousStudy(7)

        study.shouldStop()
        kept = study.surrogate()
        study.shouldStop()

        assert fitsOf(study) == 1
        assert study.surrogate() is kept

    def test_a_new_trial_means_a_new_fit(self) -> None:
        study = continuousStudy(7)
        study.shouldStop()

        study.attach({"x": 0.8}, {"y": 0.64})
        study.shouldStop()

        assert fitsOf(study) == 2

    def test_asking_twice_with_no_change_does_not_fit_again(self) -> None:
        study = continuousStudy(7)

        first = study.shouldStop()
        second = study.shouldStop()

        assert first == second
        assert fitsOf(study) == 1


class TestAStudyThatReadsNoModel:
    def test_it_never_fits_one(self) -> None:
        study = Study(
            problemOf(),
            maximize("y"),
            seed=1,
            stopping=[{"type": "max_trials_v1", "n_trials": 2}],
        )
        study.attach({"x": 0.1}, {"y": 1.0})
        study.attach({"x": 0.2}, {"y": 2.0})

        assert study.shouldStop().stop is True
        assert fitsOf(study) == 0


class TestSeveralCriteria:
    def test_another_criterion_can_stop_the_study_while_the_level_set_is_not_resolved(
        self,
    ) -> None:
        study = Study(
            problemOf(),
            levelSet("y", 0.25),
            seed=3,
            stopping=[resolved(0.05), {"type": "max_trials_v1", "n_trials": 3}],
        )
        for x in XS[:3]:
            study.attach({"x": x}, {"y": x * x})

        answer = study.shouldStop()

        assert answer.stop is True
        assert [d.stop for d in answer.decisions] == [False, True]
        assert answer.reason.startswith("max_trials_v1: ")
        assert "level_set_resolved_v1" not in answer.reason


class TestWhatTheStudyPasses:
    def test_a_criterion_is_given_a_provider_and_never_the_study(
        self, componentKinds: KindTable
    ) -> None:
        probe = defineProbeCriterion()
        study = Study(
            problemOf(),
            maximize("y"),
            policy={"type": "random_policy_v1"},
            seed=1,
            stopping=[{"type": "probe_stopping_v1"}],
        )

        study.shouldStop()

        (provider,) = probe.providers
        assert isinstance(provider, StudySurrogateProvider)
        assert not isinstance(provider, Study) and not hasattr(provider, "attach")


class TestTheStudyRefusesWhatCannotWork:
    def test_a_goal_that_is_not_a_level_set_goal_is_refused_when_the_study_is_built(
        self,
    ) -> None:
        with pytest.raises(CompatibilityError) as raised:
            Study(problemOf(), maximize("y"), seed=1, stopping=[resolved(0.1)])

        assert "goal:level_set" in str(raised.value)
        assert "level_set_resolved_v1" in str(raised.value)

    def test_a_policy_with_no_surrogate_is_refused_and_the_surrogates_that_would_work_named(
        self,
    ) -> None:
        with pytest.raises(CompatibilityError) as raised:
            Study(
                problemOf(),
                levelSet("y", 0.25),
                policy={"type": "random_policy_v1"},
                seed=1,
                stopping=[resolved(0.1)],
            )

        assert "posterior:marginal_normal" in str(raised.value)
        assert "single_task_gp_v1" in str(raised.value)

    def test_an_estimate_that_is_not_a_registered_analysis_is_refused_with_its_path(
        self,
    ) -> None:
        with pytest.raises(ConfigError) as raised:
            continuousStudy(0, estimate={"type": "level_set_estimat_v1"})

        assert raised.value.field_path == "stopping[0].estimate.type"


class TestTheConfiguration:
    def test_the_study_stores_the_criterion_with_every_default_of_its_estimate(self) -> None:
        stored = continuousStudy(0).toConfig()["stopping"]

        (criterion,) = stored
        assert criterion["type"] == "level_set_resolved_v1"
        assert criterion["uncertain_fraction_threshold"] == 0.05
        assert criterion["stop_on_low_data_fit"] is False
        assert criterion["estimate"]["type"] == "level_set_estimate_v1"
        assert len(criterion["estimate"]) > 1

    def test_it_is_a_fixed_point_and_the_rebuilt_study_decides_the_same(self) -> None:
        study = continuousStudy(7, estimate=NARROW)
        config = study.toConfig()

        rebuilt = Study.fromConfig(config)
        for x in XS[:7]:
            rebuilt.attach({"x": x}, {"y": x * x})

        assert rebuilt.toConfig() == config
        assert rebuilt.shouldStop() == study.shouldStop()
