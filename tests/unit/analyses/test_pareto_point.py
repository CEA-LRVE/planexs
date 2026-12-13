"""One point of a Pareto front (roadmap task P7-03, spec 5.10, FR2)."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
from pydantic import ValidationError

from planexs.analyses.FrontObjective import FrontObjective
from planexs.analyses.ParetoPoint import ParetoPoint


def makePoint(**overrides: Any) -> ParetoPoint:
    """A valid point, with fields overridden."""
    fields: dict[str, Any] = {
        "trial_ids": (2,),
        "parameters": {"x0": 0.25, "kind": "a", "n": 3, "flag": True},
        "values": {"yield": 4.0, "cost": 1.5},
    }
    fields.update(overrides)
    return ParetoPoint(**fields)


class TestAValidPoint:
    """What a point holds."""

    def test_it_holds_what_it_was_given(self) -> None:
        point = makePoint()
        assert point.trial_ids == (2,)
        assert dict(point.parameters) == {"x0": 0.25, "kind": "a", "n": 3, "flag": True}
        assert dict(point.values) == {"yield": 4.0, "cost": 1.5}
        assert point.std is None

    def test_parameter_types_survive_validation(self) -> None:
        point = makePoint()
        assert point.parameters["flag"] is True
        assert type(point.parameters["n"]) is int
        assert type(point.parameters["x0"]) is float

    def test_several_trials_may_stand_for_one_point(self) -> None:
        assert makePoint(trial_ids=(1, 4, 9)).trial_ids == (1, 4, 9)

    def test_the_standard_deviation_of_a_prediction_is_kept(self) -> None:
        point = makePoint(std={"yield": 0.1, "cost": 0.0})
        assert dict(point.std or {}) == {"yield": 0.1, "cost": 0.0}

    def test_a_json_list_is_read_back_as_a_tuple_of_trials(self) -> None:
        assert ParetoPoint.model_validate({**makePoint().model_dump(), "trial_ids": [3]}) == (
            makePoint(trial_ids=(3,))
        )


class TestImmutability:
    """A point is a value: nothing in it can be changed."""

    def test_a_field_cannot_be_assigned(self) -> None:
        with pytest.raises(ValidationError):
            makePoint().trial_ids = (5,)  # type: ignore[misc]

    def test_the_mappings_are_read_only(self) -> None:
        point = makePoint(std={"yield": 0.1, "cost": 0.2})
        with pytest.raises(TypeError):
            point.parameters["x0"] = 9.0  # type: ignore[index]
        with pytest.raises(TypeError):
            point.values["yield"] = 9.0  # type: ignore[index]
        assert point.std is not None
        with pytest.raises(TypeError):
            point.std["yield"] = 9.0  # type: ignore[index]

    def test_changing_the_source_mapping_does_not_change_the_point(self) -> None:
        values = {"yield": 1.0, "cost": 2.0}
        point = makePoint(values=values)
        values["yield"] = 99.0
        assert point.values["yield"] == 1.0


class TestTheTrialsOfAPoint:
    """The trials are listed once, in order."""

    def test_a_point_stands_for_at_least_one_trial(self) -> None:
        with pytest.raises(ValidationError, match="trial_ids"):
            makePoint(trial_ids=())

    def test_the_trials_must_be_ascending(self) -> None:
        with pytest.raises(ValidationError, match="ascending order"):
            makePoint(trial_ids=(4, 1))

    def test_a_trial_is_not_listed_twice(self) -> None:
        with pytest.raises(ValidationError, match="no repeats"):
            makePoint(trial_ids=(1, 1))

    def test_a_trial_identifier_is_not_negative(self) -> None:
        with pytest.raises(ValidationError, match="negative"):
            makePoint(trial_ids=(-1,))

    def test_a_trial_identifier_is_an_integer(self) -> None:
        with pytest.raises(ValidationError):
            makePoint(trial_ids=(1.5,))


class TestTheValues:
    """The values are numbers that JSON can hold."""

    def test_a_point_has_the_value_of_at_least_one_outcome(self) -> None:
        with pytest.raises(ValidationError, match="values is empty"):
            makePoint(values={})

    @pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
    def test_a_value_that_is_not_finite_is_refused(self, bad: float) -> None:
        with pytest.raises(ValidationError):
            makePoint(values={"yield": bad, "cost": 1.0})

    def test_a_parameter_that_is_not_finite_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            makePoint(parameters={"x0": math.nan})

    def test_the_standard_deviation_must_cover_the_outcomes_of_the_values(self) -> None:
        with pytest.raises(ValidationError, match="same outcomes"):
            makePoint(std={"yield": 0.1})
        with pytest.raises(ValidationError, match="same outcomes"):
            makePoint(std={"yield": 0.1, "cost": 0.1, "extra": 0.1})

    def test_a_standard_deviation_is_not_negative(self) -> None:
        with pytest.raises(ValidationError, match=r"\['cost'\]"):
            makePoint(std={"yield": 0.1, "cost": -0.1})

    def test_a_field_that_the_point_does_not_have_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            makePoint(label="above")


class TestEqualityAndHash:
    """Equal points are equal and hash alike; unequal ones differ."""

    def test_equal_points_are_equal_and_hash_alike(self) -> None:
        a, b = makePoint(), makePoint()
        assert a == b
        assert hash(a) == hash(b)
        assert len({a, b}) == 1

    def test_the_order_of_the_names_does_not_change_the_hash(self) -> None:
        a = makePoint(values={"yield": 4.0, "cost": 1.5})
        b = makePoint(values={"cost": 1.5, "yield": 4.0})
        assert a == b
        assert hash(a) == hash(b)

    @pytest.mark.parametrize(
        "change",
        [
            {"trial_ids": (3,)},
            {"parameters": {"x0": 0.5}},
            {"values": {"yield": 4.0, "cost": 1.6}},
            {"std": {"yield": 0.0, "cost": 0.0}},
        ],
    )
    def test_a_different_point_differs_in_value_and_hash(self, change: dict[str, Any]) -> None:
        other = makePoint(**change)
        assert other != makePoint()
        assert hash(other) != hash(makePoint())


class TestSerialization:
    """A point is written as plain data and read back unchanged."""

    def test_it_dumps_to_json_and_back(self) -> None:
        point = makePoint(trial_ids=(1, 3), std={"yield": 0.1, "cost": 0.2})
        data = point.model_dump(mode="json")
        again = ParetoPoint.model_validate(json.loads(json.dumps(data)))
        assert again == point
        assert data["trial_ids"] == [1, 3]
        assert isinstance(data["parameters"], dict)

    def test_the_dump_holds_only_plain_data(self) -> None:
        data = makePoint().model_dump(mode="json")
        assert type(data["values"]) is dict
        assert type(data["parameters"]) is dict


class TestFrontObjective:
    """One objective of a front: an outcome and a direction."""

    def test_it_holds_an_outcome_and_a_direction(self) -> None:
        objective = FrontObjective(outcome="yield", direction="maximize")
        assert (objective.outcome, objective.direction) == ("yield", "maximize")

    def test_the_direction_is_one_of_two(self) -> None:
        with pytest.raises(ValidationError):
            FrontObjective(outcome="yield", direction="up")  # type: ignore[arg-type]

    def test_the_outcome_has_a_name(self) -> None:
        with pytest.raises(ValidationError):
            FrontObjective(outcome="", direction="minimize")

    def test_it_is_frozen_and_hashable(self) -> None:
        objective = FrontObjective(outcome="cost", direction="minimize")
        with pytest.raises(ValidationError):
            objective.direction = "maximize"  # type: ignore[misc]
        assert hash(objective) == hash(FrontObjective(outcome="cost", direction="minimize"))

    def test_an_unknown_field_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            FrontObjective(outcome="x", direction="minimize", weight=1)  # type: ignore[call-arg]
