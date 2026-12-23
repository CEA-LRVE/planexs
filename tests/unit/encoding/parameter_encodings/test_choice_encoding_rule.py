"""Unit tests for `ChoiceEncodingRule`, the rule of the `choice` parameter type.

The encoder's own tests say what an encoded search space does with its choices. These say what
the rule answers when it is asked alone, through the registry, as any code could ask it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from planexs import Boolean, Categorical, Choice, Fixed, Real
from planexs.core.resolveComponent import resolveComponent
from planexs.domain.parameters.Parameter import Parameter
from planexs.domain.parameters.ParameterValueError import ParameterValueError
from planexs.encoding.EncoderConfig import ChoiceOrderingRule, EncoderConfig
from planexs.encoding.parameter_encodings import ChoiceEncodingRule as choiceModule
from planexs.encoding.parameter_encodings.AbstractParameterEncodingRule import (
    AbstractParameterEncodingRule,
)
from planexs.encoding.parameter_encodings.parameterEncodingRegistry import (
    parameterEncodingRegistry,
)


def ruleOf(
    parameter: Parameter,
    ordering: ChoiceOrderingRule = "numeric_over_two_values",
    dtype: torch.dtype = torch.float64,
) -> AbstractParameterEncodingRule[Any]:
    """Makes the rule of a parameter the way the encoder does, from the registry entry."""
    resolved = resolveComponent(parameterEncodingRegistry(), {"type": "choice"})
    options = EncoderConfig(unset_choice_ordering=ordering)
    return resolved.entry.builder(resolved.config, parameter, options, dtype)


def point(*values: float) -> torch.Tensor:
    """An encoded point of one parameter."""
    return torch.tensor(values, dtype=torch.double)


SOLVENT = Categorical("solvent", ["water", "ethanol", "acetone"])
STIRRED = Boolean("stirred")
GRADE = Choice("grade", [8, 2, 4], "int")
CATALYST = Fixed("catalyst", "palladium")


class TestRegistration:
    def test_the_rule_is_registered_under_the_type_name_of_a_choice(self) -> None:
        entry = parameterEncodingRegistry().lookup("choice")

        assert entry.builder == choiceModule.ChoiceEncodingRule.fromConfig
        assert SOLVENT.toDict()["type"] == entry.name


class TestLayout:
    @pytest.mark.parametrize(
        ("parameter", "expected"),
        [
            (SOLVENT, ("categorical", 3, False, 3, ("water", "ethanol", "acetone"))),
            (STIRRED, ("categorical", 1, False, 2, (True, False))),
            (GRADE, ("ordered", 1, True, 0, (2, 4, 8))),
            (
                Choice("level", ["low", "high", "mid"], "str", is_ordered=True),
                ("ordered", 1, True, 0, ("low", "high", "mid")),
            ),
        ],
        ids=["one-hot", "two-values", "numbers-by-size", "strings-as-given"],
    )
    def test_each_kind_of_choice_has_its_layout(
        self, parameter: Parameter, expected: tuple[object, ...]
    ) -> None:
        rule = ruleOf(parameter)

        record = rule.describeLayout(2)

        assert (
            record.kind,
            rule.n_columns,
            rule.is_discrete_ordinal,
            rule.n_categories,
            record.levels,
        ) == expected
        assert (record.name, record.column, record.n_columns) == (
            parameter.name,
            2,
            rule.n_columns,
        )

    @pytest.mark.parametrize("ordered", [None, True], ids=["unset", "ordered"])
    def test_a_choice_of_one_value_is_not_searched(self, ordered: bool | None) -> None:
        rule = ruleOf(Choice("seed", [7], "int", is_ordered=ordered), ordering="numeric")

        assert (rule.n_columns, rule.is_discrete_ordinal, rule.n_categories) == (0, False, 0)

    def test_an_unset_order_follows_the_setting_of_the_encoder(self) -> None:
        assert ruleOf(GRADE, ordering="never").describeLayout(0).kind == "categorical"
        assert ruleOf(GRADE, ordering="numeric").describeLayout(0).kind == "ordered"

    def test_a_parameter_that_is_not_a_choice_is_refused(self) -> None:
        with pytest.raises(TypeError, match=r"encodes a Choice.*'x' is a 'Real'"):
            ruleOf(Real("x", 0.0, 1.0))


class TestValues:
    @pytest.mark.parametrize(
        ("parameter", "value", "encoded"),
        [
            (SOLVENT, "ethanol", [0.0, 1.0, 0.0]),
            (STIRRED, False, [1.0]),
            (GRADE, 4, [0.5]),
            (CATALYST, "palladium", []),
        ],
        ids=["one-hot", "two-values", "ordered", "fixed"],
    )
    def test_a_value_is_encoded_and_comes_back(
        self, parameter: Parameter, value: Any, encoded: list[float]
    ) -> None:
        rule = ruleOf(parameter)

        row = rule.encodeValue(value)

        assert row.tolist() == encoded
        assert rule.decode(row) == value

    @pytest.mark.parametrize(
        "parameter", [SOLVENT, GRADE, CATALYST], ids=["one-hot", "ordered", "fixed"]
    )
    def test_a_value_that_is_not_a_level_is_refused_by_name(
        self, parameter: Parameter
    ) -> None:
        with pytest.raises(ParameterValueError, match="is not one of the levels") as refusal:
            ruleOf(parameter).encodeValue("mercury")

        assert refusal.value.field_path == parameter.name

    @pytest.mark.parametrize(
        ("parameter", "neutral"),
        [
            (SOLVENT, [pytest.approx(1 / 3)] * 3),
            (STIRRED, [0.5]),
            (GRADE, [0.5]),
            (CATALYST, []),
        ],
        ids=["one-hot", "two-values", "ordered", "fixed"],
    )
    def test_the_neutral_value_prefers_no_level(
        self, parameter: Parameter, neutral: list[Any]
    ) -> None:
        assert ruleOf(parameter).neutralValue().tolist() == neutral


class TestSnap:
    def test_a_one_hot_block_is_resolved_to_its_largest_entry(self) -> None:
        relaxed = torch.tensor([[0.2, 0.7, 0.1], [2.0, -1.0, 0.5]], dtype=torch.double)

        snapped = ruleOf(SOLVENT).snap(relaxed)

        assert snapped.tolist() == [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
        assert relaxed[0].tolist() == [0.2, 0.7, 0.1]

    def test_a_two_value_column_is_cut_at_the_midpoint(self) -> None:
        relaxed = torch.tensor([[0.49], [0.5]], dtype=torch.float32)

        snapped = ruleOf(STIRRED).snap(relaxed)

        assert snapped.tolist() == [[0.0], [1.0]]
        assert snapped.dtype is torch.float32

    def test_an_ordered_column_is_rounded_to_the_nearest_level(self) -> None:
        assert ruleOf(GRADE).snap(point(0.3)).tolist() == [0.5]
        assert ruleOf(GRADE).snap(point(1.7)).tolist() == [1.0]

    def test_a_choice_of_one_value_has_nothing_to_snap(self) -> None:
        rule = ruleOf(CATALYST)

        assert rule.snap(point()).tolist() == []
        assert rule.decode(point()) == "palladium"


class TestSampling:
    def test_an_unordered_choice_takes_each_value_over_an_equal_share(self) -> None:
        latent = torch.tensor([0.0, 0.34, 0.99])

        assert ruleOf(SOLVENT).sample(latent).tolist() == [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
        assert ruleOf(STIRRED).sample(latent).tolist() == [[0.0], [0.0], [1.0]]

    def test_an_ordered_column_is_the_draw_itself_in_the_dtype_of_the_rule(self) -> None:
        points = ruleOf(GRADE, dtype=torch.float32).sample(point(0.3))

        assert points.dtype is torch.float32
        assert points.tolist() == [[pytest.approx(0.3)]]

    def test_a_choice_of_one_value_takes_no_column(self) -> None:
        assert ruleOf(CATALYST).sample(point(0.3, 0.9)).shape == (2, 0)


class TestRoundingNeighbors:
    def test_an_ordered_choice_gives_the_levels_around_the_point(self) -> None:
        assert ruleOf(GRADE).roundingNeighbors(point(0.3)).tolist() == [[0.0], [0.5]]
        assert ruleOf(GRADE).roundingNeighbors(point(0.5)).tolist() == [[0.5]]

    def test_an_unordered_choice_gives_the_snapped_point_alone(self) -> None:
        neighbors = ruleOf(SOLVENT).roundingNeighbors(point(0.2, 0.7, 0.1))

        assert neighbors.tolist() == [[0.0, 1.0, 0.0]]


class TestCategories:
    @pytest.mark.parametrize("parameter", [SOLVENT, STIRRED], ids=["one-hot", "two-values"])
    def test_each_category_is_the_encoding_of_a_level_and_is_already_snapped(
        self, parameter: Choice
    ) -> None:
        rule = ruleOf(parameter)

        for index, value in enumerate(parameter.values):
            columns = rule.encodeCategory(index)
            assert torch.equal(columns, rule.encodeValue(value))
            assert torch.equal(columns, rule.snap(columns))


class TestTheMarkersOfTheRules:
    def test_no_marker_of_a_rule_hides_anything_but_the_midpoint(self) -> None:
        # Specification 3.4: the only numbers that a rule may write are structural.
        folder = Path(str(choiceModule.__file__)).parent
        marked = [
            line
            for path in folder.glob("*Rule.py")
            for line in path.read_text(encoding="utf-8").splitlines()
            if "# structural:" in line
        ]

        assert marked
        assert all("0.5" in line and "unit-cube midpoint" in line for line in marked), marked
