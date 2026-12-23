"""`SearchSpaceEncoder` with parameter types that it has never heard of (roadmap task P10-02,
specification 5.5).

`EvenInteger` is a toy parameter type with a range-like rule: the even integers between two
even bounds, one column, a grid. Both are written as a plugin would write them, against the
public contracts only (`Parameter`, `AbstractParameterEncodingRule` and the two registration
decorators), and registered for one test in a copy of the kind table. The angle and the
constant of `parameter_encoding_fakes` show what a range cannot: two columns, no column, and
a layout that nothing is known about.
"""

from __future__ import annotations

from typing import Any, Literal

import pytest
import torch
from parameter_encoding_fakes import (
    ANGLE,
    CONSTANT,
    buildRule,
    defineAngleRule,
    defineConstantRule,
)
from pydantic import Field
from torch import Tensor

from planexs import Categorical, Choice, Real, SearchSpace
from planexs.analyses.gridAxisLevels import gridAxisLevels
from planexs.analyses.PredictionAxisConfig import PredictionAxisConfig
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.constraints.LinearConstraint import LinearConstraint
from planexs.domain.Outcome import Outcome
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.parameters.Parameter import Parameter
from planexs.domain.parameters.ParameterValueError import ParameterValueError
from planexs.domain.parameters.registerParameter import registerParameter
from planexs.domain.Problem import Problem
from planexs.encoding.EncodedConstraints import EncodedConstraints
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.parameter_encodings.AbstractParameterEncodingRule import (
    AbstractParameterEncodingRule,
)
from planexs.encoding.parameter_encodings.RangeEncodingConfig import RangeEncodingConfig
from planexs.encoding.parameter_encodings.RangeEncodingRule import RangeEncodingRule
from planexs.encoding.parameter_encodings.registerParameterEncoding import (
    registerParameterEncoding,
)
from planexs.encoding.ParameterEncoding import LevelValue, ParameterEncoding
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.goals.searchedDimension import searchedDimension

EVEN = "toy_even_v1"


class EvenConfig(ComponentConfig):
    """The stored form of an `EvenInteger`."""

    type: Literal["toy_even_v1"] = Field(default=EVEN, description="The registered name.")
    name: str = Field(description="The parameter's name.")
    low: int = Field(description="The smallest value, even.")
    high: int = Field(description="The largest value, even.")
    default: int | None = Field(default=None, description="The default value, if any.")


class EvenInteger(Parameter):
    """The even integers from `low` to `high`."""

    low: int
    high: int

    def __init__(self, name: str, low: int, high: int, default: int | None = None) -> None:
        super().__init__(name=name, low=low, high=high, default=default)

    def toDict(self) -> dict[str, Any]:
        return {"type": EVEN, **self.model_dump()}

    def validateValue(
        self, value: object, options: ParameterizationCheckConfig | None = None
    ) -> None:
        if not (isinstance(value, int) and value % 2 == 0 and self.low <= value <= self.high):
            raise ParameterValueError(f"{value!r} is not an even integer of {self.name!r}.")

    def _validate_default(self) -> None:
        if self.default is not None:
            self.validateValue(self.default)


class EvenEncodingConfig(ComponentConfig):
    """The toy rule has no setting."""

    type: Literal["toy_even_v1"] = Field(default=EVEN, description="The registered name.")


class EvenRule(AbstractParameterEncodingRule[EvenEncodingConfig]):
    """One column from `low` to `high`, snapped to the even integers."""

    @property
    def _bounds(self) -> tuple[int, int]:
        assert isinstance(self.parameter, EvenInteger)
        return self.parameter.low, self.parameter.high

    @property
    def _n_gaps(self) -> int:
        low, high = self._bounds
        return (high - low) // 2

    @property
    def n_columns(self) -> int:
        return 1

    @property
    def is_discrete_ordinal(self) -> bool:
        return True

    def describeLayout(self, column: int) -> ParameterEncoding:
        low, high = self._bounds
        return ParameterEncoding(
            name=self.parameter.name,
            kind="range",
            column=column,
            n_columns=1,
            lower=float(low),
            upper=float(high),
            step=2.0,
            is_int=True,
        )

    def toNatural(self, x: Tensor) -> Tensor:
        low, high = self._bounds
        return low + x[..., 0] * (high - low)

    def encodeValue(self, value: LevelValue) -> Tensor:
        low, high = self._bounds
        return torch.tensor([(float(value) - low) / (high - low)], dtype=self.dtype)

    def neutralValue(self) -> Tensor:
        return torch.full((1,), 0.5, dtype=self.dtype)

    def snap(self, x: Tensor) -> Tensor:
        return torch.round(x.clamp(0.0, 1.0) * self._n_gaps) / self._n_gaps

    def readValue(self, x: Tensor) -> LevelValue:
        return self._bounds[0] + 2 * round(float(x[0]) * self._n_gaps)

    def sample(self, latent: Tensor) -> Tensor:
        return latent.to(self.dtype).unsqueeze(-1)

    def roundingNeighbors(self, x: Tensor) -> Tensor:
        position = x.clamp(0.0, 1.0) * self._n_gaps
        neighbors = torch.cat([position.floor(), position.ceil()]).unique()
        return (neighbors / self._n_gaps).unsqueeze(-1)


class AngleParameterConfig(ComponentConfig):
    """The stored form of an `AngleParameter`."""

    type: Literal["fake_angle_v1"] = Field(default=ANGLE, description="The registered name.")
    name: str = Field(description="The parameter's name.")


class AngleParameter(Parameter):
    """An angle in degrees, whose rule is the fake `AngleRule` (eight steps of 45)."""

    def toDict(self) -> dict[str, Any]:
        return {"type": ANGLE, "name": self.name}

    def validateValue(
        self, value: object, options: ParameterizationCheckConfig | None = None
    ) -> None:
        if not isinstance(value, (int, float)) or value % 45 or not 0 <= value < 360:
            raise ParameterValueError(f"{value!r} is not an angle of {self.name!r}.")

    def _validate_default(self) -> None:
        return None


class ConstantParameterConfig(ComponentConfig):
    """The stored form of a `ConstantParameter`."""

    type: Literal["fake_constant_v1"] = Field(
        default=CONSTANT, description="The registered name."
    )
    name: str = Field(description="The parameter's name.")


class ConstantParameter(Parameter):
    """A parameter of one value, whose rule is the fake `ConstantRule` (no column)."""

    def toDict(self) -> dict[str, Any]:
        return {"type": CONSTANT, "name": self.name}

    def validateValue(
        self, value: object, options: ParameterizationCheckConfig | None = None
    ) -> None:
        if value != "only":
            raise ParameterValueError(f"{value!r} is not the value of {self.name!r}.")

    def _validate_default(self) -> None:
        return None


@pytest.fixture
def toyTypes(isolatedParameterEncodingKind: KindTable) -> KindTable:
    """The three toy types and their rules, registered for one test."""
    registerParameter(EVEN, config=EvenConfig, description="Even integers, for tests.")(
        EvenInteger
    )
    registerParameterEncoding(
        EVEN, config=EvenEncodingConfig, description="One column on a grid, for tests."
    )(EvenRule)
    registerParameter(ANGLE, config=AngleParameterConfig, description="An angle, for tests.")(
        AngleParameter
    )
    defineAngleRule()
    registerParameter(
        CONSTANT, config=ConstantParameterConfig, description="A constant, for tests."
    )(ConstantParameter)
    defineConstantRule()
    return isolatedParameterEncodingKind


def evenSpace() -> SearchSpace:
    """The toy type next to built-in ones."""
    return SearchSpace(
        [Real("x", 0.0, 1.0), EvenInteger("even", 2, 12), Categorical("kind", ["a", "b"])]
    )


def points(*rows: list[float]) -> Tensor:
    """Encoded points, in double precision."""
    return torch.tensor(rows, dtype=torch.double)


@pytest.mark.usefixtures("toyTypes")
class TestARangeLikeType:
    def test_it_is_laid_out_like_a_range(self) -> None:
        encoder = SearchSpaceEncoder(evenSpace())

        layout = [(e.name, e.kind, e.column, e.n_columns) for e in encoder.encodings]

        assert layout == [
            ("x", "range", 0, 1),
            ("even", "range", 1, 1),
            ("kind", "categorical", 2, 1),
        ]
        assert encoder.range_names == ["x", "even"]

    def test_every_legal_value_comes_back(self) -> None:
        encoder = SearchSpaceEncoder(evenSpace())

        for value in range(2, 13, 2):
            parameters = {"x": 0.25, "even": value, "kind": "b"}
            assert encoder.decode(encoder.encodeParameters(parameters)) == parameters

    def test_any_point_decodes_to_a_legal_value(self) -> None:
        encoder = SearchSpaceEncoder(evenSpace())

        decoded = {
            encoder.decode(points([0.5, u / 100, 0.0])[0])["even"] for u in range(-20, 121)
        }

        assert decoded == {2, 4, 6, 8, 10, 12}

    def test_samples_are_on_the_grid_only_when_snapped(self) -> None:
        encoder = SearchSpaceEncoder(evenSpace())

        snapped = encoder.sampleEncoded(32, seed=0)
        relaxed = encoder.sampleEncoded(32, seed=0, snap=False)

        assert torch.equal(snapped, encoder.snapColumns(relaxed))
        assert set(torch.round(snapped[:, 1] * 5).tolist()) == {0, 1, 2, 3, 4, 5}
        assert not torch.equal(snapped[:, 1], relaxed[:, 1])

    def test_rounding_neighbours_are_the_even_integers_around_a_point(self) -> None:
        encoder = SearchSpaceEncoder(evenSpace())

        neighbors = encoder.roundingNeighbors(points([0.3, 0.5, 1.0])[0])

        assert neighbors.tolist() == [[0.3, 0.4, 1.0], [0.3, 0.6, 1.0]]

    def test_it_counts_against_the_limit_on_ordinal_parameters(self) -> None:
        encoder = SearchSpaceEncoder(evenSpace(), config=EncoderConfig(max_ordinal_columns=0))

        assert len(encoder.roundingNeighbors(points([0.3, 0.5, 1.0])[0])) == 1

    def test_an_inactive_conditional_one_takes_the_neutral_value(self) -> None:
        space = SearchSpace(
            [
                Categorical("kind", ["a", "b"], dependent_parameters={"b": ["even"]}),
                EvenInteger("even", 2, 12),
            ]
        )
        encoder = SearchSpaceEncoder(space)

        row = encoder.encodeParameters({"kind": "a"})

        assert row.tolist() == [0.0, 0.5]
        assert encoder.decode(row) == {"kind": "a"}

    def test_constraints_read_its_natural_values(self) -> None:
        space = SearchSpace(
            [Real("x", 0.0, 10.0), EvenInteger("even", 2, 12)],
            [LinearConstraint({"x": 1.0, "even": 1.0}, 9.0, "<=")],
        )
        encoder = SearchSpaceEncoder(space)
        inside = encoder.encodeParameters({"x": 1.0, "even": 8})
        outside = encoder.encodeParameters({"x": 2.0, "even": 8})

        feasible = EncodedConstraints(space, encoder).isFeasible(
            torch.stack([inside, outside])
        )

        assert feasible.tolist() == [True, False]
        assert encoder.rawRangeValues(outside).tolist() == pytest.approx([2.0, 8.0])

    def test_an_axis_of_a_grid_sweeps_it(self) -> None:
        space = evenSpace()
        axis = PredictionAxisConfig(parameter="even", n_points=11)

        values = gridAxisLevels(
            axis,
            space.parameters[1],
            SearchSpaceEncoder(space),
            RuntimeConfig(),
            default_points=5,
            max_points=100,
            component="analysis",
            field_path="axes[0]",
        )

        assert values == (2, 4, 6, 8, 10, 12)


@pytest.mark.usefixtures("toyTypes")
class TestATypeThatIsNotARange:
    def test_its_rule_places_as_many_columns_as_it_has(self) -> None:
        encoder = SearchSpaceEncoder(
            SearchSpace([AngleParameter(name="angle"), Real("x", 0.0, 1.0)])
        )

        first, second = encoder.encodings

        assert (first.kind, first.column, first.n_columns) == ("custom", 0, 2)
        assert first.is_discrete_ordinal
        assert (second.column, encoder.n_columns) == (2, 3)
        assert encoder.range_names == ["x"]
        assert encoder.categoricalFixedFeatures(10) == []

    def test_values_come_back_and_samples_take_one_draw_per_parameter(self) -> None:
        encoder = SearchSpaceEncoder(
            SearchSpace([AngleParameter(name="angle"), Real("x", 0.0, 1.0)])
        )
        dimensions = []

        def draw(n: int, dimension: int) -> Tensor:
            dimensions.append(dimension)
            return torch.full((n, dimension), 0.25, dtype=torch.double)

        sample = encoder.sampleEncoded(1, draw=draw)[0]

        assert dimensions == [2]
        assert encoder.decode(sample) == {"angle": 90.0, "x": 0.25}
        row = encoder.encodeParameters({"angle": 315.0, "x": 0.5})
        assert encoder.decode(row) == {"angle": 315.0, "x": 0.5}

    def test_its_rounding_neighbours_replace_all_its_columns(self) -> None:
        encoder = SearchSpaceEncoder(SearchSpace([AngleParameter(name="angle")]))
        between = encoder.sampleEncoded(1, draw=lambda n, d: torch.tensor([[0.3]]), snap=False)

        neighbors = encoder.roundingNeighbors(between[0])

        assert [encoder.decode(row)["angle"] for row in neighbors] == [90.0, 135.0]

    def test_an_axis_of_a_grid_needs_its_values_to_be_given(self) -> None:
        space = SearchSpace([AngleParameter(name="angle")])

        with pytest.raises(ConfigError, match="does not say which values") as refusal:
            gridAxisLevels(
                PredictionAxisConfig(parameter="angle", n_points=4),
                space.parameters[0],
                SearchSpaceEncoder(space),
                RuntimeConfig(),
                default_points=5,
                max_points=100,
                component="analysis",
                field_path="axes[0]",
            )

        assert refusal.value.field_path == "axes[0].values"

    def test_constraints_on_natural_values_cannot_name_it(self) -> None:
        space = SearchSpace(
            [AngleParameter(name="angle")], [LinearConstraint({"angle": 1.0}, 9.0, "<=")]
        )

        with pytest.raises(ValueError, match="not a searched Range"):
            EncodedConstraints(space, SearchSpaceEncoder(space))

    def test_a_rule_that_says_range_has_to_give_natural_values(self) -> None:
        rule = buildRule({"type": ANGLE})

        with pytest.raises(NotImplementedError, match="override toNatural"):
            rule.toNatural(rule.neutralValue())

    def test_a_rule_with_no_column_gives_a_value_that_is_not_searched(self) -> None:
        encoder = SearchSpaceEncoder(
            SearchSpace([ConstantParameter(name="only_one"), Real("x", 0.0, 1.0)])
        )

        assert encoder.getEncoding("only_one") is None
        assert encoder.n_columns == 1
        assert encoder.sampleEncoded(2, seed=0).shape == (2, 1)
        assert encoder.decode(points([0.5])[0]) == {"only_one": "only", "x": 0.5}
        assert encoder.encodeParameters({"only_one": "only", "x": 0.5}).tolist() == [0.5]

    def test_a_design_counts_it_like_the_encoder_does(self) -> None:
        problem = Problem(
            search_space=SearchSpace(
                [AngleParameter(name="angle"), EvenInteger("even", 2, 12)]
            ),
            outcomes=[Outcome(name="y", type="continuous")],
        )

        encoder = SearchSpaceEncoder(problem.search_space)

        assert searchedDimension(problem) == len(encoder.encodings) == 2


class TestWhereTheEncodingComesFrom:
    def test_a_type_with_no_rule_is_an_error_that_names_it_and_its_module(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        registerParameter(EVEN, config=EvenConfig, description="Even integers, for tests.")(
            EvenInteger
        )

        with pytest.raises(TypeError) as refusal:
            SearchSpaceEncoder(evenSpace())

        message = str(refusal.value)
        assert "kind 'EvenInteger' (parameter 'even')" in message
        assert "registered as 'toy_even_v1'" in message
        assert repr(EvenInteger.__module__) in message

    def test_ranges_are_encoded_by_whatever_rule_is_registered_for_them(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = KindTable.default()
        table = KindTable(real.vocabulary)
        for kind in real.kinds():
            copy = table.define(kind)
            for name in real.registry(kind).names():
                if (kind, name) != ("parameter_encoding", "range"):
                    copy.register(real.registry(kind).lookup(name))
        monkeypatch.setattr("planexs.core.KindTable._DEFAULT_TABLE", table)
        space = SearchSpace([Real("x", 0.0, 1.0)])

        with pytest.raises(TypeError, match="registered as 'range'"):
            SearchSpaceEncoder(space)

        @registerParameterEncoding(
            "range", config=RangeEncodingConfig, description="Another rule, for tests."
        )
        class ZeroNeutralRule(RangeEncodingRule):
            def neutralValue(self) -> Tensor:
                return torch.zeros(1, dtype=self.dtype)

        conditional = SearchSpace(
            [
                Categorical("kind", ["a", "b"], dependent_parameters={"b": ["x"]}),
                *space.parameters,
            ]
        )
        assert SearchSpaceEncoder(conditional).encodeParameters({"kind": "a"}).tolist() == [
            0.0,
            0.0,
        ]


class TestChoicesTheEncoderStillHandles:
    """A range now takes its neutral value from its rule. The choices keep the encoder's own,
    until they are ported (P10-03)."""

    def test_inactive_choices_take_equal_weights_or_the_midpoint(self) -> None:
        space = SearchSpace(
            [
                Categorical("kind", ["a", "b"], dependent_parameters={"b": ["c", "n"]}),
                Categorical("c", ["x", "y", "z", "w"]),
                Choice("n", [1, 2, 3], "int"),
            ]
        )

        row = SearchSpaceEncoder(space).encodeParameters({"kind": "a"})

        assert row.tolist() == [0.0, 0.25, 0.25, 0.25, 0.25, 0.5]
