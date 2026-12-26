"""`SearchSpaceEncoder` with computed parameter types, its own and ones it has never heard of,
and the rule that it names no parameter class (roadmap task P10-04, specification 5.5).

`Multiple` is a toy computed type: a factor times another parameter. It and its rule are
written as a plugin would write them, against the public contracts only, and registered for
one test in a copy of the kind table.
"""

from __future__ import annotations

import pkgutil
import re
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import Any, Literal

import pytest
import torch
from pydantic import Field
from torch import Tensor

from planexs import Categorical, Derived, Integer, Real, SearchSpace
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.KindTable import KindTable
from planexs.domain import parameters as parameters_package
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.parameters.Parameter import Parameter
from planexs.domain.parameters.registerParameter import registerParameter
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.parameter_encodings.AbstractParameterEncodingRule import (
    AbstractParameterEncodingRule,
)
from planexs.encoding.parameter_encodings.registerParameterEncoding import (
    registerParameterEncoding,
)
from planexs.encoding.ParameterEncoding import LevelValue, ParameterEncoding
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder

MULTIPLE = "toy_multiple_v1"
HALF = "toy_half_v1"

ENCODING_PACKAGE = Path(__file__).resolve().parents[4] / "src" / "planexs" / "encoding"

#: The files of `encoding/` that may name a parameter class, as paths inside it: the rules,
#: each of which encodes its own type, and the two files of the constraints, whose messages say
#: which parameters a constraint accepts (they are ported by roadmap task P10-05).
MAY_NAME_A_PARAMETER_CLASS = frozenset(
    {
        "parameter_encodings/ChoiceEncodingRule.py",
        "parameter_encodings/DerivedEncodingRule.py",
        "parameter_encodings/RangeEncodingRule.py",
        "EncodedConstraints.py",
        "toBotorchNonlinearConstraints.py",
    }
)


class MultipleConfig(ComponentConfig):
    """The stored form of a `Multiple`."""

    type: Literal["toy_multiple_v1"] = Field(default=MULTIPLE, description="The name.")
    name: str = Field(description="The parameter's name.")
    of: str = Field(description="The parameter that is multiplied.")
    factor: float = Field(description="The factor.")


class Multiple(Parameter):
    """`factor` times the value of the parameter `of`: computed, never searched."""

    of: str
    factor: float

    def __init__(self, name: str, of: str, factor: float) -> None:
        super().__init__(name=name, of=of, factor=factor)

    @property
    def is_computed(self) -> bool:
        return True

    def toDict(self) -> dict[str, Any]:
        return {"type": MULTIPLE, "name": self.name, "of": self.of, "factor": self.factor}

    def validateValue(
        self, value: object, options: ParameterizationCheckConfig | None = None
    ) -> None:
        return None

    def _validate_default(self) -> None:
        return None


class MultipleEncodingConfig(ComponentConfig):
    """The toy rule has no setting."""

    type: Literal["toy_multiple_v1"] = Field(default=MULTIPLE, description="The name.")


class NoColumnRule(AbstractParameterEncodingRule[MultipleEncodingConfig]):
    """The methods about columns of a computed type, and nothing that computes."""

    @property
    def _multiple(self) -> Multiple:
        assert isinstance(self.parameter, Multiple)
        return self.parameter

    @property
    def n_columns(self) -> int:
        return 0

    @property
    def is_discrete_ordinal(self) -> bool:
        return False

    def encodeValue(self, value: LevelValue) -> Tensor:
        return torch.zeros(0, dtype=self.dtype)

    def neutralValue(self) -> Tensor:
        return torch.zeros(0, dtype=self.dtype)

    def snap(self, x: Tensor) -> Tensor:
        return x.clone()

    def readValue(self, x: Tensor) -> LevelValue:
        raise TypeError("computed")

    def sample(self, latent: Tensor) -> Tensor:
        return torch.zeros(len(latent), 0, dtype=self.dtype)

    def roundingNeighbors(self, x: Tensor) -> Tensor:
        return x.unsqueeze(0)


class MultipleRule(NoColumnRule):
    """Computes the multiple. `readNumber` is left as the contract gives it."""

    @property
    def input_names(self) -> frozenset[str]:
        return frozenset({self._multiple.of})

    def computeNumber(self, inputs: Mapping[str, Tensor]) -> Tensor:
        return inputs[self._multiple.of] * self._multiple.factor


def register(rule: type[NoColumnRule]) -> None:
    """Registers the toy type and a rule for it."""
    registerParameter(MULTIPLE, config=MultipleConfig, description="A multiple, for tests.")(
        Multiple
    )
    registerParameterEncoding(
        MULTIPLE, config=MultipleEncodingConfig, description="No column, for tests."
    )(rule)


@pytest.fixture
def multiple(isolatedParameterEncodingKind: KindTable) -> KindTable:
    """The toy computed type and its rule, registered for one test."""
    register(MultipleRule)
    return isolatedParameterEncodingKind


def decodeAt(space: SearchSpace, *point: float) -> dict[str, LevelValue]:
    """Decodes one encoded point of a space."""
    return SearchSpaceEncoder(space).decode(torch.tensor(point, dtype=torch.float64))


class TestAPluginComputedType:
    def test_it_takes_no_column_and_is_computed_when_a_point_is_decoded(
        self, multiple: KindTable
    ) -> None:
        space = SearchSpace([Multiple("triple", "x", 3.0), Real("x", 0.0, 2.0)])

        encoder = SearchSpaceEncoder(space)

        assert encoder.n_columns == 1
        assert [record.name for record in encoder.encodings] == ["x"]
        assert encoder.getEncoding("triple") is None
        assert encoder.sampleEncoded(4, seed=0).shape == (4, 1)
        assert decodeAt(space, 0.5) == {"triple": 3.0, "x": 1.0}
        assert encoder.encodeParameters({"triple": 3.0, "x": 1.0}).tolist() == [0.5]

    def test_it_and_a_derived_parameter_use_each_other_in_any_order(
        self, multiple: KindTable
    ) -> None:
        space = SearchSpace(
            [
                Multiple("last", "middle", 10.0),
                Derived("middle", "first + 1", "float"),
                Multiple("first", "x", 2.0),
                Real("x", 0.0, 1.0),
            ]
        )

        assert decodeAt(space, 1.0) == {"last": 30.0, "middle": 3.0, "first": 2.0, "x": 1.0}

    def test_it_is_left_out_when_what_it_uses_is_inactive(self, multiple: KindTable) -> None:
        space = SearchSpace(
            [
                Categorical("kind", ["a", "b"], dependent_parameters={"b": ["x"]}),
                Real("x", 0.0, 1.0),
                Multiple("triple", "x", 3.0),
            ]
        )

        assert decodeAt(space, 0.0, 0.5) == {"kind": "a"}
        assert decodeAt(space, 1.0, 0.5) == {"kind": "b", "x": 0.5, "triple": 1.5}


class TestTheNumberThatOtherParametersGet:
    def test_it_is_the_computed_one_and_not_the_rounded_value(self) -> None:
        space = SearchSpace(
            [
                Real("a", 0.0, 1.0),
                Derived("rounded", "a * 1.4", "int"),
                Derived("tenfold", "rounded * 10", "float"),
            ]
        )

        values = decodeAt(space, 1.0)

        assert values["rounded"] == 1
        assert values["tenfold"] == pytest.approx(14.0)


class TestRefusals:
    def test_a_computed_type_whose_rule_has_columns(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        class OneColumnRule(MultipleRule):
            @property
            def n_columns(self) -> int:
                return 1

        register(OneColumnRule)
        space = SearchSpace([Real("x", 0.0, 1.0), Multiple("triple", "x", 3.0)])

        with pytest.raises(TypeError, match=r"OneColumnRule.*'triple' has 1 column"):
            SearchSpaceEncoder(space)

    def test_a_computed_value_that_uses_a_name_that_is_no_parameter(
        self, multiple: KindTable
    ) -> None:
        space = SearchSpace([Real("x", 0.0, 1.0), Multiple("triple", "w", 3.0)])

        with pytest.raises(ValueError, match=r"'triple'.*\['w'\].*not among the available"):
            SearchSpaceEncoder(space)

    def test_a_derived_expression_that_uses_a_name_that_is_no_parameter(self) -> None:
        space = SearchSpace([Real("x", 0.0, 1.0), Derived("d", "x + w", "float")])

        with pytest.raises(ValueError, match=r"'d'.*\['w'\].*not among the available"):
            SearchSpaceEncoder(space)

    def test_a_computed_type_whose_rule_does_not_compute(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        register(NoColumnRule)
        encoder = SearchSpaceEncoder(
            SearchSpace([Real("x", 0.0, 1.0), Multiple("triple", "x", 3.0)])
        )

        with pytest.raises(NotImplementedError, match="override computeNumber"):
            encoder.decode(torch.tensor([0.5], dtype=torch.float64))


class HalfConfig(ComponentConfig):
    """The toy rule has no setting."""

    type: Literal["toy_half_v1"] = Field(default=HALF, description="The name.")


class Half(Parameter):
    """A toy type whose rule says that its columns are ordinal, and no more."""

    def toDict(self) -> dict[str, Any]:
        return {"type": HALF, "name": self.name}

    def validateValue(
        self, value: object, options: ParameterizationCheckConfig | None = None
    ) -> None:
        return None

    def _validate_default(self) -> None:
        return None


class HalfRule(AbstractParameterEncodingRule[HalfConfig]):
    """Two levels on a column, whose record claims a range and says nothing of ordinality."""

    @property
    def n_columns(self) -> int:
        return 1

    @property
    def is_discrete_ordinal(self) -> bool:
        return True

    def describeLayout(self, column: int) -> ParameterEncoding:
        return ParameterEncoding(
            name=self.parameter.name, kind="range", column=column, n_columns=1
        )

    def toNatural(self, x: Tensor) -> Tensor:
        return x[..., 0]

    def encodeValue(self, value: LevelValue) -> Tensor:
        return torch.tensor([float(value)], dtype=self.dtype)

    def neutralValue(self) -> Tensor:
        return torch.zeros(1, dtype=self.dtype)

    def snap(self, x: Tensor) -> Tensor:
        return torch.round(x.clamp(0.0, 1.0))

    def readValue(self, x: Tensor) -> LevelValue:
        return int(x[0])

    def sample(self, latent: Tensor) -> Tensor:
        return latent.to(self.dtype).unsqueeze(-1)

    def roundingNeighbors(self, x: Tensor) -> Tensor:
        return torch.tensor([[0.0], [1.0]], dtype=self.dtype)


class TestTheRuleSaysWhatIsOrdinal:
    def test_the_record_and_the_rounding_follow_the_rule(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        registerParameter(HALF, config=HalfConfig, description="A half, for tests.")(Half)
        registerParameterEncoding(HALF, config=HalfConfig, description="For tests.")(HalfRule)
        space = SearchSpace([Half(name="half"), Integer("n", 0, 4)])
        point = torch.tensor([0.4, 0.3], dtype=torch.float64)

        encoder = SearchSpaceEncoder(space, config=EncoderConfig(max_ordinal_columns=1))

        assert all(record.is_discrete_ordinal for record in encoder.encodings)
        # Two ordinal columns are over the limit of one, so only the nearest rounding.
        assert len(encoder.roundingNeighbors(point)) == 1
        assert len(encoder.roundingNeighbors(point, max_ordinal=2)) == 4

    @pytest.mark.parametrize(
        ("parameter", "ordinal"),
        [
            (Real("p", 0.0, 1.0), False),
            (Integer("p", 0, 4), True),
            (Categorical("p", ["a", "b", "c"]), False),
        ],
        ids=["continuous", "grid", "unordered"],
    )
    def test_the_records_of_the_built_in_rules_say_it_too(
        self, parameter: Parameter, ordinal: bool
    ) -> None:
        record = SearchSpaceEncoder(SearchSpace([parameter])).encodings[0]

        assert (record.ordinal, record.is_discrete_ordinal) == (ordinal, ordinal)


def parameterClassNames() -> frozenset[str]:
    """The names of the concrete parameter classes of the domain, registered or sugar."""
    for module in pkgutil.iter_modules(parameters_package.__path__):
        import_module(f"{parameters_package.__name__}.{module.name}")
    found: set[str] = set()
    pending: list[type[Parameter]] = [Parameter]
    while pending:
        for subclass in pending.pop().__subclasses__():
            pending.append(subclass)
            if subclass.__module__.startswith(parameters_package.__name__):
                found.add(subclass.__name__)
    return frozenset(found)


def namedClasses(source: str, names: frozenset[str]) -> set[str]:
    """Which of `names` appear in a source text as whole words."""
    return {name for name in names if re.search(rf"\b{name}\b", source)}


class TestTheEncoderNamesNoParameterClass:
    def test_the_checker_finds_a_name_and_not_a_part_of_one(self) -> None:
        names = parameterClassNames()

        assert {"Range", "Choice", "Derived", "Fixed"} <= names
        assert namedClasses("isinstance(p, Derived)", names) == {"Derived"}
        assert namedClasses("DerivedEncodingRule derived ranges", names) == set()

    def test_no_other_file_of_the_layer_names_one(self) -> None:
        names = parameterClassNames()
        files = {
            path.relative_to(ENCODING_PACKAGE).as_posix(): path
            for path in ENCODING_PACKAGE.rglob("*.py")
        }
        assert "SearchSpaceEncoder.py" in files
        assert set(files) >= MAY_NAME_A_PARAMETER_CLASS

        found = {
            relative: sorted(named)
            for relative, path in files.items()
            if relative not in MAY_NAME_A_PARAMETER_CLASS
            and (named := namedClasses(path.read_text(encoding="utf-8"), names))
        }

        assert found == {}
