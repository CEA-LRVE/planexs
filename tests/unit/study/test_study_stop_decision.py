"""Unit tests for `StudyStopDecision`, the answer of `Study.shouldStop` (roadmap task P7-11,
specification 5.10, FR28).

What is tested: the rule that combines the criteria (one `stop` is enough, and a study with no
criterion never says it can stop); what the reason holds and in which order; that the decision
checks that it adds up when it is built; and that it is immutable, compared by value and
JSON-compatible, as the decision of a criterion is.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from planexs.stopping.StopDecision import StopDecision
from planexs.study.StudyStopDecision import StudyStopDecision


def decision(
    criterion: str, stop: bool, reason: str | None = None, *, version: int = 5
) -> StopDecision:
    """The decision of one criterion on the history version 5, unless another is given."""
    return StopDecision(
        criterion=criterion,
        history_version=version,
        stop=stop,
        reason=reason or f"{criterion} says {'stop' if stop else 'continue'}.",
    )


def combine(*decisions: StopDecision, version: int = 5) -> StudyStopDecision:
    """The combination of the decisions, on the history version 5, unless another is given."""
    return StudyStopDecision.combine(decisions, history_version=version)


class TestNoCriterion:
    def test_it_cannot_stop_and_says_why(self) -> None:
        answer = combine()

        assert answer.stop is False
        assert answer.decisions == ()
        assert "No stopping criterion is configured" in answer.reason

    def test_it_still_carries_the_version_it_was_asked_on(self) -> None:
        assert combine(version=9).history_version == 9


class TestOneStopIsEnough:
    def test_one_criterion_that_continues_gives_a_study_that_continues(self) -> None:
        assert combine(decision("a_v1", False)).stop is False

    def test_one_criterion_that_stops_gives_a_study_that_stops(self) -> None:
        assert combine(decision("a_v1", True)).stop is True

    @pytest.mark.parametrize(
        "flags", [(True, False, False), (False, True, False), (False, False, True)]
    )
    def test_whichever_of_three_stops_the_study_can_stop(
        self, flags: tuple[bool, ...]
    ) -> None:
        decisions = [decision(f"c{i}_v1", flag) for i, flag in enumerate(flags)]

        assert combine(*decisions).stop is True

    def test_all_of_them_must_continue_for_the_study_to_continue(self) -> None:
        decisions = [decision(f"c{i}_v1", False) for i in range(3)]

        assert combine(*decisions).stop is False

    def test_the_order_of_the_criteria_does_not_change_the_answer(self) -> None:
        a, b = decision("a_v1", False), decision("b_v1", True)

        assert combine(a, b).stop == combine(b, a).stop is True


class TestTheReason:
    def test_each_sentence_names_the_criterion_that_wrote_it(self) -> None:
        answer = combine(decision("max_trials_v1", True, "The budget is used up."))

        assert answer.reason == "max_trials_v1: The budget is used up."

    def test_when_the_study_can_stop_only_the_criteria_that_said_so_are_in_it(self) -> None:
        answer = combine(
            decision("a_v1", False, "Not yet."),
            decision("b_v1", True, "Enough."),
            decision("c_v1", False, "Still improving."),
        )

        assert answer.reason == "b_v1: Enough."

    def test_when_several_say_stop_all_of_them_are_in_it_in_the_order_configured(self) -> None:
        answer = combine(
            decision("a_v1", True, "First."),
            decision("b_v1", False, "Not this one."),
            decision("c_v1", True, "Third."),
        )

        assert answer.reason == "a_v1: First. c_v1: Third."

    def test_when_the_study_continues_every_criterion_is_in_it_in_the_order_configured(
        self,
    ) -> None:
        answer = combine(
            decision("a_v1", False, "Two to go."), decision("b_v1", False, "Far.")
        )

        assert answer.reason == "a_v1: Two to go. b_v1: Far."

    def test_the_reason_is_never_blank(self) -> None:
        for answer in (
            combine(),
            combine(decision("a_v1", False)),
            combine(decision("a_v1", True)),
        ):
            assert answer.reason.strip()


class TestTheDecisionsItHolds:
    def test_they_are_those_given_in_the_order_given(self) -> None:
        first, second = decision("a_v1", False), decision("b_v1", True)

        assert combine(first, second).decisions == (first, second)
        assert combine(second, first).decisions == (second, first)

    def test_a_decision_made_on_another_version_is_refused(self) -> None:
        stale = decision("a_v1", False, version=4)

        with pytest.raises(ValueError, match=r"another one") as caught:
            combine(stale, version=5)

        assert "a_v1" in str(caught.value)

    def test_a_list_is_accepted_as_well_as_a_tuple(self) -> None:
        listed = StudyStopDecision.combine([decision("a_v1", True)], history_version=5)

        assert listed.decisions == (decision("a_v1", True),)


class TestItChecksThatItAddsUp:
    def build(self, **changes: Any) -> StudyStopDecision:
        fields: dict[str, Any] = {
            "history_version": 5,
            "stop": True,
            "reason": "a_v1: Enough.",
            "decisions": (decision("a_v1", True),),
        }
        fields.update(changes)
        return StudyStopDecision(**fields)

    def test_a_consistent_decision_builds(self) -> None:
        assert self.build().stop is True

    def test_stop_must_be_what_the_decisions_give(self) -> None:
        with pytest.raises(ValidationError, match=r"StudyStopDecision\.combine"):
            self.build(stop=False)

    def test_a_stop_with_no_decision_behind_it_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="stop is True"):
            self.build(decisions=())

    def test_a_blank_reason_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="must say something"):
            self.build(reason="   ")

    def test_a_negative_version_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            self.build(history_version=-1, decisions=(decision("a_v1", True, version=-1),))

    @pytest.mark.parametrize("stop", ["yes", 1, None])
    def test_stop_is_a_real_boolean(self, stop: Any) -> None:
        with pytest.raises(ValidationError):
            self.build(stop=stop)

    def test_an_unknown_field_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            self.build(advice="stop now")


class TestAValue:
    def test_it_is_immutable(self) -> None:
        answer = combine(decision("a_v1", True))

        with pytest.raises(ValidationError):
            answer.stop = False  # type: ignore[misc]

    def test_two_with_the_same_parts_are_equal(self) -> None:
        assert combine(decision("a_v1", True)) == combine(decision("a_v1", True))
        assert combine(decision("a_v1", True)) != combine(decision("a_v1", False))

    def test_it_is_json_compatible_and_reads_back_equal(self) -> None:
        answer = combine(decision("a_v1", False), decision("b_v1", True))

        data = answer.model_dump(mode="json")

        assert json.loads(json.dumps(data)) == data
        assert StudyStopDecision.model_validate(data) == answer
