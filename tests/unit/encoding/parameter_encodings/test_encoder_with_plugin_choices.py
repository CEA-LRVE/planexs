"""`SearchSpaceEncoder` with a parameter type that has alternatives it has never heard of
(roadmap task P10-03, specification 5.5).

`Shape` is a toy type that is neither a `Choice` nor ordered: its rule packs three shapes into
two columns that mean nothing as numbers, so an optimizer has to try the shapes one by one
(`n_categories`, `encodeCategory`). A shape can also switch another parameter on
(`activations`), as a choice can. Both are written as a plugin would write them, against the
public contracts only, and registered for one test in a copy of the kind table.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import pytest
import torch
from parameter_encoding_fakes import ANGLE, buildRule, defineAngleRule
from pydantic import Field
from torch import Tensor

from planexs import Categorical, Integer, Real, SearchSpace
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.KindTable import KindTable
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.parameters.Parameter import Parameter
from planexs.domain.parameters.ParameterValueError import ParameterValueError
from planexs.domain.parameters.registerParameter import registerParameter
from planexs.encoding.parameter_encodings.AbstractParameterEncodingRule import (
    AbstractParameterEncodingRule,
)
from planexs.encoding.parameter_encodings.registerParameterEncoding import (
    registerParameterEncoding,
)
from planexs.encoding.ParameterEncoding import LevelValue
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder

SHAPE = "toy_shape_v1"
SHAPES = ("circle", "square", "star")
#: The two columns of each shape. They are codes: no shape lies between two others.
CODES = ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0))


class ShapeConfig(ComponentConfig):
    """The stored form of a `Shape`."""

    type: Literal["toy_shape_v1"] = Field(default=SHAPE, description="The registered name.")
    name: str = Field(description="The parameter's name.")
    star_switches_on: list[str] = Field(
        default_factory=list, description="Parameters that exist only for a star."
    )


class Shape(Parameter):
    """One of three shapes."""

    star_switches_on: list[str]

    def __init__(self, name: str, star_switches_on: Sequence[str] = ()) -> None:
        super().__init__(name=name, star_switches_on=list(star_switches_on))

    def toDict(self) -> dict[str, Any]:
        return {"type": SHAPE, **self.model_dump(exclude={"default"})}

    def activations(self) -> Mapping[Any, Sequence[str]]:
        return {"star": self.star_switches_on} if self.star_switches_on else {}

    def validateValue(
        self, value: object, options: ParameterizationCheckConfig | None = None
    ) -> None:
        if value not in SHAPES:
            raise ParameterValueError(f"{value!r} is not a shape of {self.name!r}.")

    def _validate_default(self) -> None:
        return None


class ShapeEncodingConfig(ComponentConfig):
    """The toy rule has no setting."""

    type: Literal["toy_shape_v1"] = Field(default=SHAPE, description="The registered name.")


class ShapeRule(AbstractParameterEncodingRule[ShapeEncodingConfig]):
    """Two code columns for three shapes."""

    @property
    def n_columns(self) -> int:
        return 2

    @property
    def is_discrete_ordinal(self) -> bool:
        return False

    @property
    def n_categories(self) -> int:
        return len(SHAPES)

    def encodeCategory(self, index: int) -> Tensor:
        return torch.tensor(CODES[index], dtype=self.dtype)

    def encodeValue(self, value: LevelValue) -> Tensor:
        return self.encodeCategory(SHAPES.index(str(value)))

    def neutralValue(self) -> Tensor:
        return torch.full((2,), 0.5, dtype=self.dtype)

    def snap(self, x: Tensor) -> Tensor:
        codes = torch.tensor(CODES, dtype=x.dtype)
        nearest = torch.cdist(x.reshape(-1, 2), codes).argmin(dim=-1)
        return codes[nearest].reshape(x.shape)

    def readValue(self, x: Tensor) -> LevelValue:
        return SHAPES[CODES.index((float(x[0]), float(x[1])))]

    def sample(self, latent: Tensor) -> Tensor:
        index = (latent * len(SHAPES)).floor().clamp(max=len(SHAPES) - 1).long()
        return torch.tensor(CODES, dtype=self.dtype)[index]

    def roundingNeighbors(self, x: Tensor) -> Tensor:
        return self.snap(x).unsqueeze(0)


@pytest.fixture
def toyShape(isolatedParameterEncodingKind: KindTable) -> KindTable:
    """The toy type and its rule, registered for one test."""
    registerParameter(SHAPE, config=ShapeConfig, description="A shape, for tests.")(Shape)
    registerParameterEncoding(
        SHAPE, config=ShapeEncodingConfig, description="Two code columns, for tests."
    )(ShapeRule)
    return isolatedParameterEncodingKind


def shapeSpace() -> SearchSpace:
    """The toy type between an ordered column and a built-in unordered choice."""
    return SearchSpace(
        [Integer("n", 1, 4), Shape(name="shape"), Categorical("colour", ["red", "blue"])]
    )


@pytest.mark.usefixtures("toyShape")
class TestEnumeration:
    def test_it_is_enumerated_with_the_built_in_choices(self) -> None:
        encoder = SearchSpaceEncoder(shapeSpace())

        assignments = encoder.categoricalFixedFeatures(10)

        # Column 0 is the integer, 1 and 2 are the shape, 3 is the colour.
        assert assignments == [
            {1: first, 2: second, 3: colour}
            for first, second in CODES
            for colour in (0.0, 1.0)
        ]

    def test_a_subset_is_drawn_from_its_alternatives_too(self) -> None:
        encoder = SearchSpaceEncoder(shapeSpace())

        subset = encoder.categoricalFixedFeatures(3, seed=4)

        assert len(subset) == 3
        assert all((a[1], a[2]) in CODES and a[3] in (0.0, 1.0) for a in subset)
        assert subset == encoder.categoricalFixedFeatures(3, seed=4)

    def test_every_assignment_decodes_to_the_alternative_it_stands_for(self) -> None:
        encoder = SearchSpaceEncoder(shapeSpace())

        decoded = []
        for assignment in encoder.categoricalFixedFeatures(10):
            row = torch.zeros(encoder.n_columns, dtype=torch.double)
            for column, level in assignment.items():
                row[column] = level
            values = encoder.decode(row)
            decoded.append((values["shape"], values["colour"]))

        assert decoded == [(shape, colour) for shape in SHAPES for colour in ("red", "blue")]


@pytest.mark.usefixtures("toyShape")
class TestItSwitchesAParameterOn:
    def space(self) -> SearchSpace:
        return SearchSpace(
            [Shape(name="shape", star_switches_on=["points"]), Integer("points", 4, 8)]
        )

    def test_the_parameter_is_there_only_for_the_value_that_switches_it_on(self) -> None:
        encoder = SearchSpaceEncoder(self.space())

        star = encoder.encodeParameters({"shape": "star", "points": 5})
        circle = encoder.encodeParameters({"shape": "circle"})

        assert encoder.decode(star) == {"shape": "star", "points": 5}
        assert circle.tolist() == [0.0, 0.0, 0.5]
        assert encoder.decode(circle) == {"shape": "circle"}

    def test_an_inactive_toy_type_takes_its_own_neutral_value(self) -> None:
        space = SearchSpace(
            [
                Categorical("kind", ["plain", "shaped"], {"shaped": ["shape"]}),
                Shape(name="shape"),
                Real("x", 0.0, 1.0),
            ]
        )

        row = SearchSpaceEncoder(space).encodeParameters({"kind": "plain", "x": 0.25})

        assert row.tolist() == [0.0, 0.5, 0.5, 0.25]


class TestTheHookOfARuleThatHasNone:
    def test_a_rule_has_no_alternatives_unless_it_says_so(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        defineAngleRule()
        rule = buildRule({"type": ANGLE})

        assert rule.n_categories == 0
        with pytest.raises(NotImplementedError, match="override encodeCategory"):
            rule.encodeCategory(0)
