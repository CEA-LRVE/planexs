"""Unit tests for the `repository` kind and its registry (roadmap task P8-03, specification
5.11, 5.12, 10.6).

The registry contract test (`tests/unit/core/test_registry_contract.py`) runs over every kind
of the process-wide table, so the kind is covered by it as soon as it is in the table, and
`json_v1` and `memory_v1` with it: what is tested here is that they are, and what makes it so.
"""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import pytest
from repository_fakes import defineFake

import planexs.persistence  # importing the package defines the kind, as the contract does
from planexs.core.CapabilityVocabulary import CapabilityVocabulary
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.persistence.repositoryRegistry import repositoryRegistry

#: The registry of the real table, taken before any test swaps it.
_REAL_REGISTRY = repositoryRegistry()


class TestTheKind:
    def test_the_repository_kind_is_in_the_process_wide_table(self) -> None:
        # The contract test parametrizes over `KindTable.default().kinds()`: this is what puts
        # the repositories under it, and under the completeness test beside it.
        assert "repository" in KindTable.default()
        assert "repository" in KindTable.default().kinds()

    def test_the_registry_is_the_one_of_the_table(self) -> None:
        assert repositoryRegistry() is KindTable.default().registry("repository")
        assert repositoryRegistry().kind == "repository"

    def test_the_registry_checks_tags_against_the_process_wide_vocabulary(self) -> None:
        assert repositoryRegistry().vocabulary is CapabilityVocabulary.default()

    @pytest.mark.parametrize("name", ["json_v1", "memory_v1"])
    def test_the_two_repositories_are_registered_with_a_one_line_description(
        self, name: str
    ) -> None:
        assert name in repositoryRegistry()
        description = repositoryRegistry().lookup(name).description
        assert description.strip() and description.splitlines() == [description]

    def test_there_are_exactly_two_repositories_and_no_other(self) -> None:
        assert repositoryRegistry().names() == ["json_v1", "memory_v1"]

    def test_an_unknown_repository_is_an_error_that_names_the_kind_and_the_known_ones(
        self,
    ) -> None:
        with pytest.raises(RegistryError, match=r"Unknown repository 'sql_v1'") as caught:
            repositoryRegistry().lookup("sql_v1")

        assert caught.value.component == "repository"
        assert "json_v1" in caught.value.message and "memory_v1" in caught.value.message


class TestTheRegistryIsLookedUpAtEachCall:
    def test_a_swapped_table_is_followed(self, isolatedRepositoryKind: KindTable) -> None:
        swapped = isolatedRepositoryKind.registry("repository")

        assert repositoryRegistry() is swapped
        assert swapped is not _REAL_REGISTRY

    def test_the_swapped_table_holds_the_real_repositories_and_what_a_test_adds(
        self, isolatedRepositoryKind: KindTable
    ) -> None:
        defineFake("only_in_the_test_v1")

        assert repositoryRegistry().names() == ["json_v1", "memory_v1", "only_in_the_test_v1"]

    def test_the_real_registry_is_back_after_the_test(self) -> None:
        # Runs after the test above in file order, and fails if the swap leaked.
        assert "only_in_the_test_v1" not in repositoryRegistry()
        assert "fake_repository_v1" not in repositoryRegistry()


class TestImportingThePackage:
    """The kind and the repositories exist as soon as `planexs.persistence` is imported, in a
    fresh interpreter that has imported nothing else: the population rule (specification
    5.12).
    """

    def run(self, program: str) -> str:
        result = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", program],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()

    def test_it_defines_the_kind_and_registers_the_built_in_repositories(self) -> None:
        output = self.run(
            "import planexs.persistence\n"
            "from planexs.persistence.repositoryRegistry import repositoryRegistry\n"
            "print(repositoryRegistry().names())\n"
        )

        assert output == "['json_v1', 'memory_v1']"

    def test_importing_the_registration_decorator_alone_defines_the_kind(self) -> None:
        # A plugin imports `registerRepository` and nothing else of the layer.
        output = self.run(
            "from planexs.persistence.registerRepository import registerRepository\n"
            "from planexs.core.KindTable import KindTable\n"
            "print('repository' in KindTable.default())\n"
        )

        assert output == "True"

    def test_importing_one_repository_module_registers_that_one(self) -> None:
        output = self.run(
            "from planexs.persistence.MemoryRepository import MemoryRepository\n"
            "from planexs.persistence.repositoryRegistry import repositoryRegistry\n"
            "print('memory_v1' in repositoryRegistry())\n"
        )

        assert output == "True"

    def test_the_legacy_modules_are_not_pulled_in_by_the_package(self) -> None:
        output = self.run(
            "import sys\n"
            "import planexs.persistence\n"
            "legacy = ('LegacyStudySnapshot', 'StudyRepository', 'JsonStudyRepository')\n"
            "print(any(name.endswith(legacy) for name in sys.modules))\n"
        )

        assert output == "False"


class TestTheLayerKeepsToItsDependencies:
    def test_no_module_of_the_layer_imports_a_layer_above_the_domain(self) -> None:
        # The layering table says `persistence` may import `core` and `domain`. Read from the
        # source, as the layering check does. Every module of the layer is read, the legacy
        # ones included.
        allowed = {"core", "domain", "persistence"}
        found: list[str] = []
        for path in sorted(pathlib.Path(planexs.persistence.__file__).parent.glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                modules = (
                    [alias.name for alias in node.names]
                    if isinstance(node, ast.Import)
                    else [node.module or ""]
                    if isinstance(node, ast.ImportFrom)
                    else []
                )
                found += [
                    f"{path.name}: {module}"
                    for module in modules
                    if module.startswith("planexs.") and module.split(".")[1] not in allowed
                ]

        assert found == []
