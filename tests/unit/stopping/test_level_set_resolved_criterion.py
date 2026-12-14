"""Unit tests for the `level_set_resolved_v1` criterion (roadmap task P7-10, specification
5.10, FR20, FR28).

What is tested, with a stand-in estimate whose counts are written in each test: both outcomes
of the decision, and the edges of the threshold; what the decision says and which history it
names; that the nested estimate is the one that is run, once, on the state given; that a
history too short for a model is "continue" and not an error, and that a fit flagged low-data
cannot end the study unless the setting says so; and the mistakes that are refused (no
provider, a goal that is not a level-set goal, a result that is not an estimate, an estimate
that needs more than the criterion declares).
"""

from __future__ import annotations

from typing import Any

import pytest
from level_set_resolved_fakes import (
    LEVEL,
    STAND_IN,
    StandInProvider,
    defineStandInEstimate,
    makeCriterion,
    makeOptimizeGoal,
    makeState,
)

from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.stopping.LevelSetResolved import LevelSetResolved
from planexs.stopping.StopDecision import StopDecision


@pytest.fixture
def standIn(kindsWithStandIns: KindTable) -> Any:
    """The stand-in estimate analysis, registered in the swapped table, for one test."""
    return defineStandInEstimate()


def criterionOver(
    threshold: float, n_candidates: int, n_uncertain: int, **settings: Any
) -> LevelSetResolved:
    """The criterion with a stand-in estimate of `n_uncertain` out of `n_candidates`."""
    return makeCriterion(
        threshold,
        estimate={"type": STAND_IN, "n_candidates": n_candidates, "n_uncertain": n_uncertain},
        **settings,
    )


def decide(
    threshold: float,
    n_candidates: int,
    n_uncertain: int,
    *,
    provider: StandInProvider | None = None,
    **settings: Any,
) -> StopDecision:
    """The decision of the criterion on an empty state, with a healthy stand-in provider."""
    criterion = criterionOver(threshold, n_candidates, n_uncertain, **settings)
    return criterion.evaluate(makeState(), StandInProvider() if provider is None else provider)


@pytest.mark.usefixtures("standIn")
class TestBothOutcomesOfTheDecision:
    def test_it_stops_when_the_share_of_uncertain_candidates_is_below_the_threshold(
        self,
    ) -> None:
        decision = decide(0.10, 100, 5)

        assert decision.stop is True
        assert "5 of the 100 candidates are uncertain" in decision.reason
        assert "a fraction of 0.05" in decision.reason
        assert "below the threshold of 0.1" in decision.reason
        assert decision.reason.endswith("so the level set is resolved.")

    def test_it_continues_when_the_share_is_not_below_the_threshold(self) -> None:
        decision = decide(0.10, 100, 30)

        assert decision.stop is False
        assert "30 of the 100 candidates are uncertain" in decision.reason
        assert "not below the threshold of 0.1" in decision.reason
        assert decision.reason.endswith("so the level set is not resolved yet.")


@pytest.mark.usefixtures("standIn")
class TestTheEdgesOfTheThreshold:
    @pytest.mark.parametrize(
        ("threshold", "n_candidates", "n_uncertain", "stops"),
        [
            (0.10, 100, 9, True),  # 0.09 is below 0.10
            (0.10, 100, 10, False),  # exactly equal: "below" is strict, so it continues
            (0.10, 100, 11, False),
            (0.02, 1000, 19, True),
            (0.02, 1000, 20, False),
            (0.50, 4, 1, True),
            (0.50, 4, 2, False),  # 0.5 is not below 0.5
            (1.00, 10, 9, True),  # a threshold of 1 stops once any candidate is decided
            (1.00, 10, 10, False),  # every candidate uncertain: nothing is resolved
            (0.01, 7, 0, True),  # no candidate is uncertain: resolved for any threshold
        ],
    )
    def test_the_comparison_is_strictly_below(
        self, threshold: float, n_candidates: int, n_uncertain: int, stops: bool
    ) -> None:
        assert decide(threshold, n_candidates, n_uncertain).stop is stops

    def test_a_single_candidate_that_is_uncertain_is_a_share_of_one(self) -> None:
        assert decide(0.99, 1, 1).stop is False

    def test_the_threshold_is_the_setting_and_nothing_else_decides(self) -> None:
        # The same estimate, two thresholds: only the comparison differs.
        assert decide(0.06, 100, 5).stop is True
        assert decide(0.04, 100, 5).stop is False


@pytest.mark.usefixtures("standIn")
class TestTheDecision:
    def test_it_names_the_criterion_and_the_history_it_was_made_on(self) -> None:
        criterion = criterionOver(0.1, 100, 5)

        decision = criterion.evaluate(makeState(history_version=17), StandInProvider())

        assert isinstance(decision, StopDecision)
        assert decision.criterion == "level_set_resolved_v1"
        assert decision.history_version == 17

    def test_the_reason_names_the_outcome_and_the_level_of_the_goal(self) -> None:
        decision = decide(0.1, 100, 5)

        assert f"the level {LEVEL} of 'y'" in decision.reason

    def test_the_reason_gives_the_fraction_with_its_counts(self) -> None:
        decision = decide(0.1, 1000, 25)

        assert "25 of the 1000 candidates" in decision.reason
        assert "a fraction of 0.025" in decision.reason

    def test_the_reason_is_never_blank_whichever_way_it_answers(self) -> None:
        for n_uncertain in (0, 50, 100):
            assert decide(0.1, 100, n_uncertain).reason.strip()

    def test_the_same_state_gives_the_same_decision(self) -> None:
        criterion = criterionOver(0.1, 100, 5)
        state = makeState(history_version=3)

        assert criterion.evaluate(state, StandInProvider()) == criterion.evaluate(
            state, StandInProvider()
        )


class TestTheEstimateThatIsRun:
    def test_it_is_the_nested_analysis_run_once_on_the_state_given(self, standIn: Any) -> None:
        criterion = criterionOver(0.1, 100, 5)
        state = makeState()

        criterion.evaluate(state, StandInProvider())

        assert standIn.ran == [state]

    def test_the_settings_of_the_nested_analysis_reach_the_decision(
        self, standIn: Any
    ) -> None:
        few = decide(0.10, 100, 5)
        many = decide(0.10, 100, 40)

        assert few.stop is True and many.stop is False
        assert len(standIn.ran) == 2

    def test_the_default_estimate_is_the_real_level_set_estimate(self) -> None:
        criterion = makeCriterion(0.1)

        assert criterion.config.estimate.type == "level_set_estimate_v1"

    def test_a_criterion_that_is_not_given_a_goal_it_can_answer_fits_no_model(self) -> None:
        # The real estimate checks the goal before it asks for the surrogate. The criterion
        # must keep that order, so that a study never pays for a fit that cannot be used.
        criterion = makeCriterion(0.1, goal=makeOptimizeGoal())
        provider = StandInProvider()

        with pytest.raises(ConfigError) as raised:
            criterion.evaluate(makeState(goal=makeOptimizeGoal()), provider)

        assert provider.calls == 0
        assert "level_set_estimate_v1" in str(raised.value)


@pytest.mark.usefixtures("standIn")
class TestAHistoryTooShortForAModel:
    def test_it_is_continue_and_not_an_error_and_the_reason_says_why(self) -> None:
        error = ModelNotReadyError("The surrogate needs at least 2 observations, and has 1.")

        decision = decide(0.1, 100, 0, provider=StandInProvider(error=error))

        assert decision.stop is False
        assert "cannot be made yet" in decision.reason
        assert "needs at least 2 observations, and has 1" in decision.reason

    def test_even_an_estimate_that_would_have_resolved_it_does_not_stop_without_a_model(
        self,
    ) -> None:
        error = ModelNotReadyError("too few observations")

        assert decide(0.5, 100, 0, provider=StandInProvider(error=error)).stop is False

    def test_the_estimate_was_tried_and_the_provider_asked_once(self, standIn: Any) -> None:
        provider = StandInProvider(error=ModelNotReadyError("too few observations"))

        decide(0.1, 100, 0, provider=provider)

        assert len(standIn.ran) == 1 and provider.calls == 1

    @pytest.mark.parametrize("error", [RuntimeError("boom"), ConfigError("no surrogate")])
    def test_any_other_error_of_the_provider_is_passed_on(self, error: Exception) -> None:
        with pytest.raises(type(error)) as raised:
            decide(0.1, 100, 0, provider=StandInProvider(error=error))

        assert raised.value is error


@pytest.mark.usefixtures("standIn")
class TestAFitFlaggedLowData:
    def test_it_cannot_end_the_study_and_the_reason_gives_why_and_the_fraction(self) -> None:
        provider = StandInProvider(n_observations=4, low_data=True)

        decision = decide(0.10, 100, 5, provider=provider)

        assert decision.stop is False
        assert "fitted on 4 observations" in decision.reason
        assert "flags as low-data" in decision.reason
        assert "stop_on_low_data_fit is False" in decision.reason
        assert "5 of the 100 candidates are uncertain" in decision.reason
        assert "against the threshold of 0.1" in decision.reason

    def test_the_setting_lets_the_fraction_decide_alone(self) -> None:
        provider = StandInProvider(n_observations=4, low_data=True)

        decision = decide(0.10, 100, 5, provider=provider, stop_on_low_data_fit=True)

        assert decision.stop is True
        assert "low-data" not in decision.reason

    def test_with_the_setting_a_share_that_is_too_high_still_continues(self) -> None:
        provider = StandInProvider(n_observations=4, low_data=True)

        assert (
            decide(0.10, 100, 40, provider=provider, stop_on_low_data_fit=True).stop is False
        )

    def test_a_fit_that_is_not_flagged_is_decided_by_the_fraction(self) -> None:
        provider = StandInProvider(n_observations=40, low_data=False)

        assert decide(0.10, 100, 5, provider=provider).stop is True

    def test_the_threshold_of_what_is_little_data_is_the_surrogates_not_the_criterions(
        self,
    ) -> None:
        # The criterion reads the flag; it does not count observations itself.
        few_but_trusted = StandInProvider(n_observations=2, low_data=False)

        assert decide(0.10, 100, 5, provider=few_but_trusted).stop is True

    def test_the_provider_is_asked_by_the_estimate_and_once_more_for_the_status(self) -> None:
        provider = StandInProvider()

        decide(0.10, 100, 5, provider=provider)

        assert provider.calls == 2


class TestAMistakeThatIsRefused:
    def test_no_provider_is_a_config_error_that_names_the_criterion_and_the_fix(
        self, standIn: Any
    ) -> None:
        criterion = criterionOver(0.1, 100, 5)

        with pytest.raises(ConfigError) as raised:
            criterion.evaluate(makeState())

        assert raised.value.field_path == "provider"
        assert "level_set_resolved_v1" in str(raised.value)
        assert "Study.shouldStop" in str(raised.value)
        assert standIn.ran == []

    def test_a_result_that_is_not_a_level_set_estimate_is_refused_and_named(
        self, standIn: Any
    ) -> None:
        criterion = makeCriterion(0.1, estimate={"type": STAND_IN, "returns": "other"})

        with pytest.raises(ConfigError) as raised:
            criterion.evaluate(makeState(), StandInProvider())

        assert raised.value.field_path == "estimate"
        assert "OtherResult" in str(raised.value)
        assert STAND_IN in str(raised.value)

    def test_an_estimate_that_needs_more_than_the_criterion_declares_is_refused_when_built(
        self, kindsWithStandIns: KindTable
    ) -> None:
        defineStandInEstimate("greedy_estimate_v1", needs=frozenset({"posterior:gaussian"}))

        with pytest.raises(ConfigError) as raised:
            makeCriterion(0.1, estimate={"type": "greedy_estimate_v1"})

        assert raised.value.field_path == "estimate"
        assert "posterior:gaussian" in str(raised.value)
        assert "level_set_resolved_v1" in str(raised.value)

    def test_an_estimate_that_needs_less_is_accepted(self, standIn: Any) -> None:
        # The stand-in needs no tag at all, which is within what the criterion declares.
        assert makeCriterion(0.1, estimate={"type": STAND_IN}) is not None


@pytest.mark.usefixtures("standIn")
class TestItChangesNothing:
    def test_the_state_is_as_it_was(self) -> None:
        criterion = criterionOver(0.1, 100, 5)
        state = makeState(history_version=5)
        before = (state.history_version, list(state.trials), state.ask_index)

        criterion.evaluate(state, StandInProvider())

        assert before == (state.history_version, list(state.trials), state.ask_index)

    def test_the_criterion_keeps_no_memory_between_evaluations(self) -> None:
        criterion = criterionOver(0.10, 100, 5)
        slow = StandInProvider(error=ModelNotReadyError("too few observations"))

        first = criterion.evaluate(makeState(), slow)
        second = criterion.evaluate(makeState(), StandInProvider())
        third = criterion.evaluate(makeState(), slow)

        assert (first.stop, second.stop, third.stop) == (False, True, False)
