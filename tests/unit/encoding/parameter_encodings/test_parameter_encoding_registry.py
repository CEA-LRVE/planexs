"""Unit tests for the `parameter_encoding` kind and its registry (roadmap task P10-01,
specification 5.12, 10.6), and the evidence that the registry contract test covers the kind.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
from parameter_encoding_fakes import ANGLE, AngleRule, defineAngleRule
from pydantic import Field

import planexs.encoding  # noqa: F401  (importing the layer defines the kind)
from planexs.core.CapabilityVocabulary import CapabilityVocabulary
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.encoding.parameter_encodings.parameterEncodingRegistry import (
    parameterEncodingRegistry,
)
from planexs.encoding.parameter_encodings.registerParameterEncoding import (
    registerParameterEncoding,
)

KIND = "parameter_encoding"

#: The registry of the real table, taken before any test swaps it.
_REAL_REGISTRY = parameterEncodingRegistry()


def loadContractTest() -> ModuleType:
    """The module of the registry contract test, loaded by its path: the test directories have
    no `__init__.py`, so it cannot be imported by name from here.
    """
    path = Path(__file__).resolve().parents[2] / "core" / "test_registry_contract.py"
    name = "registry_contract_for_parameter_encoding"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(program: str) -> str:
    """Runs `program` in a new interpreter and returns what it printed."""
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


class TestTheKind:
    def test_the_registry_is_the_one_of_the_process_wide_table(self) -> None:
        assert parameterEncodingRegistry() is KindTable.default().registry(KIND)
        assert parameterEncodingRegistry().kind == KIND
        assert parameterEncodingRegistry().vocabulary is CapabilityVocabulary.default()

    def test_an_unknown_parameter_type_is_an_error_that_names_the_kind(self) -> None:
        with pytest.raises(RegistryError, match="Unknown parameter_encoding 'nonexistent'"):
            parameterEncodingRegistry().lookup("nonexistent")

    def test_a_swapped_table_is_followed_and_the_real_one_is_left_alone(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        defineAngleRule()

        assert parameterEncodingRegistry() is isolatedParameterEncodingKind.registry(KIND)
        assert parameterEncodingRegistry() is not _REAL_REGISTRY
        assert ANGLE not in _REAL_REGISTRY

    @pytest.mark.parametrize(
        "module",
        [
            "planexs.encoding",
            "planexs.encoding.parameter_encodings.registerParameterEncoding",
        ],
    )
    def test_importing_the_layer_or_the_decorator_alone_defines_the_kind(
        self, module: str
    ) -> None:
        program = (
            f"import {module}\n"
            "from planexs.core.KindTable import KindTable\n"
            f"print({KIND!r} in KindTable.default())\n"
        )

        assert run(program) == "True"


class UndescribedConfig(ComponentConfig):
    """A schema with a field that has no description."""

    type: str = Field(default="undescribed_v1", description="The registered name.")
    n_steps: int = 8


class TestTheContractTestCoversTheKind:
    def test_the_kind_is_one_of_the_cases_of_the_contract_test(self) -> None:
        assert ("default", KIND) in loadContractTest().CONTRACT_CASES

    def test_a_rule_registered_with_the_decorator_honours_the_contract(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        contract = loadContractTest()
        defineAngleRule()

        assert ANGLE in isolatedParameterEncodingKind.registry(KIND).names()
        assert contract.kindViolations(isolatedParameterEncodingKind, KIND) == []

    def test_a_rule_that_breaks_the_contract_is_reported(
        self, isolatedParameterEncodingKind: KindTable
    ) -> None:
        contract = loadContractTest()
        registerParameterEncoding(
            "undescribed_v1", config=UndescribedConfig, description="Not described."
        )(AngleRule)

        violations = contract.kindViolations(isolatedParameterEncodingKind, KIND)

        assert [(v.rule, v.name) for v in violations] == [
            ("field_descriptions", "undescribed_v1")
        ]
