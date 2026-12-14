"""Unit tests for the `stopping` kind and its registry (roadmap task P7-08, specification 5.12,
10.6).

The registry contract test (`tests/unit/core/test_registry_contract.py`) runs over every kind
of the process-wide table, so the kind is covered by it as soon as it is in the table: what is
tested here is that it is, and what makes it so.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import pytest
from stopping_fakes import defineFake

import planexs.stopping  # importing the package defines the kind, as the contract test's does
from planexs.core.CapabilityVocabulary import CapabilityVocabulary
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.stopping.stoppingRegistry import stoppingRegistry

#: The registry of the real table, taken before any test swaps it.
_REAL_REGISTRY = stoppingRegistry()


class TestTheKind:
    def test_the_stopping_kind_is_in_the_process_wide_table(self) -> None:
        # The contract test parametrizes over `KindTable.default().kinds()`: this is what puts
        # the criteria under it, and under the completeness test beside it.
        assert "stopping" in KindTable.default()
        assert "stopping" in KindTable.default().kinds()

    def test_the_registry_is_the_one_of_the_table(self) -> None:
        assert stoppingRegistry() is KindTable.default().registry("stopping")
        assert stoppingRegistry().kind == "stopping"

    def test_the_registry_checks_tags_against_the_process_wide_vocabulary(self) -> None:
        assert stoppingRegistry().vocabulary is CapabilityVocabulary.default()

    def test_an_unknown_criterion_is_an_error_that_names_the_kind(self) -> None:
        with pytest.raises(
            RegistryError, match=r"Unknown stopping 'nonexistent_v1'"
        ) as caught:
            stoppingRegistry().lookup("nonexistent_v1")

        assert caught.value.component == "stopping"

    def test_the_kind_adds_no_tag_to_the_vocabulary_of_its_own(self) -> None:
        # What a criterion needs and supports is said with the tags of the layers whose
        # objects it uses, registered where they are defined: no tag starts with the kind.
        assert not [
            tag for tag in CapabilityVocabulary.default().tags() if tag.startswith("stopping:")
        ]

    def test_the_first_criterion_is_registered(self) -> None:
        assert "max_trials_v1" in stoppingRegistry()


class TestTheRegistryIsLookedUpAtEachCall:
    def test_a_swapped_table_is_followed(self, isolatedStoppingKind: KindTable) -> None:
        swapped = isolatedStoppingKind.registry("stopping")

        assert stoppingRegistry() is swapped
        assert swapped is not _REAL_REGISTRY

    def test_the_swapped_table_starts_with_no_criterion_and_holds_what_a_test_adds(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        assert stoppingRegistry().names() == []

        defineFake("only_in_the_test_v1")

        assert stoppingRegistry().names() == ["only_in_the_test_v1"]

    def test_the_swapped_table_holds_the_real_kinds_the_tests_depend_on(
        self, isolatedStoppingKind: KindTable
    ) -> None:
        # A problem looks its outcome kinds up in the table, and a goal its own entry.
        assert "continuous" in isolatedStoppingKind.registry("outcome_kind")
        assert "explore_v1" in isolatedStoppingKind.registry("goal")

    def test_the_real_registry_is_back_after_the_test(self) -> None:
        # Runs after the tests above in file order, and fails if the swap leaked.
        assert "only_in_the_test_v1" not in stoppingRegistry()
        assert "fake_stopping_v1" not in stoppingRegistry()
        assert stoppingRegistry() is _REAL_REGISTRY


class TestImportingThePackage:
    """The kind exists as soon as `planexs.stopping` is imported, in a fresh interpreter that
    has imported nothing else: the population rule (specification 5.12).
    """

    def run(self, program: str) -> str:
        result = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    def test_it_defines_the_kind_and_registers_the_criteria(self) -> None:
        program = (
            "import planexs.stopping\n"
            "from planexs.core.KindTable import KindTable\n"
            "table = KindTable.default()\n"
            "print('stopping' in table.kinds(), table.registry('stopping').names())\n"
        )

        # One name for each criterion of the package: roadmap tasks P7-08, P7-09 and P7-10.
        assert self.run(program) == (
            "True ['level_set_resolved_v1', 'max_trials_v1', 'no_improvement_v1']"
        )

    def test_importing_the_registration_decorator_alone_defines_the_kind(self) -> None:
        # A plugin imports `registerStopping` and nothing else of the layer.
        program = (
            "from planexs.stopping.registerStopping import registerStopping\n"
            "from planexs.stopping.stoppingRegistry import stoppingRegistry\n"
            "print(stoppingRegistry().kind)\n"
        )

        assert self.run(program) == "stopping"


class TestThePackageHonoursItsLayer:
    """The layer rule, read from the source: a criterion reads a study through the state that
    an analysis gets, and imports none of the layers above it (specification 5.1).
    """

    HIGHER = ("policies", "persistence", "config", "study", "adapters")

    def imports(self) -> set[str]:
        root = pathlib.Path(planexs.stopping.__file__).parent
        found: set[str] = set()
        for path in root.glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom) and node.module:
                    found.add(node.module)
                elif isinstance(node, ast.Import):
                    found.update(alias.name for alias in node.names)
        return found

    @pytest.mark.parametrize("layer", HIGHER)
    def test_it_imports_no_higher_layer(self, layer: str) -> None:
        offenders = {
            name for name in self.imports() if name.split(".")[:2] == ["planexs", layer]
        }

        assert not offenders

    def test_it_is_built_on_the_state_that_an_analysis_is_given(self) -> None:
        assert "planexs.analyses.AnalysisState" in self.imports()
