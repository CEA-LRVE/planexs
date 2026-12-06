"""Unit tests for `StopDecision` (roadmap task P7-08, specification 5.10, 6; FR28).

What is tested: the two values of a decision with their reasons, what a decision refuses when
it is built or loaded, that it is immutable, and that it survives JSON.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from planexs.stopping.StopDecision import StopDecision


def fields(**changed: Any) -> dict[str, Any]:
    """The fields of a decision to continue, with some replaced."""
    return {
        "criterion": "max_trials_v1",
        "history_version": 3,
        "stop": False,
        "reason": "The number of completed trials, 2, is below the limit of 5.",
        **changed,
    }


class TestTheTwoValues:
    def test_a_decision_to_continue_has_a_reason_too(self) -> None:
        decision = StopDecision(**fields())

        assert decision.stop is False
        assert decision.reason == "The number of completed trials, 2, is below the limit of 5."

    def test_a_decision_to_stop_has_a_reason(self) -> None:
        decision = StopDecision(**fields(stop=True, reason="The budget is spent."))

        assert decision.stop is True
        assert decision.reason == "The budget is spent."

    def test_it_says_which_criterion_made_it_and_on_which_history(self) -> None:
        decision = StopDecision(**fields(criterion="no_improvement_v1", history_version=12))

        assert decision.criterion == "no_improvement_v1"
        assert decision.history_version == 12

    def test_a_history_that_has_not_changed_since_the_start_is_version_zero(self) -> None:
        assert StopDecision(**fields(history_version=0)).history_version == 0

    def test_the_reason_is_kept_as_it_was_written(self) -> None:
        reason = "  Two spaces around it, and a second line.\nHere it is.  "

        assert StopDecision(**fields(reason=reason)).reason == reason

    def test_decisions_are_compared_by_value(self) -> None:
        assert StopDecision(**fields()) == StopDecision(**fields())
        assert StopDecision(**fields()) != StopDecision(**fields(stop=True))
        assert StopDecision(**fields()) != StopDecision(**fields(reason="Another."))
        assert StopDecision(**fields()) != StopDecision(**fields(history_version=4))
        assert StopDecision(**fields()) != StopDecision(**fields(criterion="other_v1"))
        assert hash(StopDecision(**fields())) == hash(StopDecision(**fields()))


class TestWhatIsRefused:
    @pytest.mark.parametrize("reason", ["", " ", "\n\t "], ids=["empty", "space", "blanks"])
    def test_a_reason_that_says_nothing(self, reason: str) -> None:
        with pytest.raises(ValidationError, match="reason"):
            StopDecision(**fields(reason=reason))

    @pytest.mark.parametrize("value", [None, 5, b"stop"], ids=["none", "number", "bytes"])
    def test_a_reason_that_is_not_text(self, value: object) -> None:
        with pytest.raises(ValidationError, match="reason"):
            StopDecision(**fields(reason=value))

    def test_a_decision_without_a_reason(self) -> None:
        data = fields()
        del data["reason"]

        with pytest.raises(ValidationError, match="reason"):
            StopDecision(**data)

    @pytest.mark.parametrize("value", [0, 1, "yes", None], ids=["0", "1", "text", "none"])
    def test_a_stop_that_is_not_a_boolean(self, value: object) -> None:
        with pytest.raises(ValidationError, match="stop"):
            StopDecision(**fields(stop=value))

    @pytest.mark.parametrize(
        "value", ["", None, 3, b"max"], ids=["empty", "none", "number", "bytes"]
    )
    def test_a_criterion_that_is_not_a_name(self, value: object) -> None:
        with pytest.raises(ValidationError, match="criterion"):
            StopDecision(**fields(criterion=value))

    @pytest.mark.parametrize(
        "value", [-1, 1.5, "3", True, None], ids=["negative", "float", "text", "bool", "none"]
    )
    def test_a_history_version_that_is_not_a_counter(self, value: object) -> None:
        with pytest.raises(ValidationError, match="history_version"):
            StopDecision(**fields(history_version=value))

    def test_a_field_that_it_does_not_have(self) -> None:
        with pytest.raises(ValidationError, match="confidence"):
            StopDecision(**fields(confidence=0.9))

    def test_every_field_is_described(self) -> None:
        for name, field in StopDecision.model_fields.items():
            assert field.description, name


class TestImmutability:
    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("stop", True),
            ("reason", "Another."),
            ("criterion", "x_v1"),
            ("history_version", 9),
        ],
    )
    def test_no_field_can_be_assigned(self, name: str, value: object) -> None:
        decision = StopDecision(**fields())

        with pytest.raises(ValidationError):
            setattr(decision, name, value)

        assert decision == StopDecision(**fields())


class TestJson:
    @pytest.mark.parametrize("stop", [False, True])
    def test_a_decision_survives_json_exactly(self, stop: bool) -> None:
        decision = StopDecision(**fields(stop=stop))

        written = json.dumps(decision.model_dump(mode="json"))
        loaded = StopDecision.model_validate(json.loads(written))

        assert loaded == decision

    def test_the_data_is_plain_and_named_after_the_fields(self) -> None:
        data = StopDecision(**fields()).model_dump(mode="json")

        assert data == fields()
