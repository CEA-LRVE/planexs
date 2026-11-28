"""Unit tests for the `acquisition_optimizer` kind and its registry (roadmap task P5-11,
specification 5.12, 10.6).

The registry contract test (`tests/unit/core/test_registry_contract.py`) runs over every kind
of the process-wide table, so the kind is covered by it as soon as it is in the table: what is
tested here is that it is, and what makes it so.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
from optimizer_fakes import defineFake

import planexs.optimizers  # noqa: F401  (defines the kind, as the contract test's import does)
from planexs.core.CapabilityVocabulary import CapabilityVocabulary
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.optimizers.optimizerRegistry import optimizerRegistry

#: The registry and the kinds of the real table, taken before any test swaps it.
_REAL_REGISTRY = optimizerRegistry()
_REAL_KINDS = KindTable.default().kinds()


def run(program: str) -> list[str]:
    """Runs `program` in a fresh interpreter and returns the words it printed.

    Args:
        program: Python source. It must exit with status 0.
    """
    result = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.split()


class TestTheKind:
    def test_the_kind_is_in_the_process_wide_table(self) -> None:
        # The contract test parametrizes over `KindTable.default().kinds()`: this is what puts
        # the optimizers under it, and under the completeness test beside it.
        assert "acquisition_optimizer" in KindTable.default()
        assert "acquisition_optimizer" in KindTable.default().kinds()

    def test_the_registry_is_the_one_of_the_table(self) -> None:
        assert optimizerRegistry() is KindTable.default().registry("acquisition_optimizer")
        assert optimizerRegistry().kind == "acquisition_optimizer"

    def test_the_registry_checks_tags_against_the_process_wide_vocabulary(self) -> None:
        assert optimizerRegistry().vocabulary is CapabilityVocabulary.default()

    def test_it_is_the_same_registry_at_every_call(self) -> None:
        assert optimizerRegistry() is optimizerRegistry()

    def test_an_unknown_optimizer_is_an_error_that_names_the_kind(self) -> None:
        with pytest.raises(
            RegistryError, match=r"Unknown acquisition_optimizer 'nonexistent_v1'"
        ) as caught:
            optimizerRegistry().lookup("nonexistent_v1")

        assert caught.value.component == "acquisition_optimizer"

    def test_the_kind_is_named_as_the_specification_names_it(self) -> None:
        # Specification 6: `acquisition_optimizer`. The package, the decorator and the registry
        # function say `optimizer`, as the roadmap names them; the kind keeps its full name,
        # which is what a configuration, an error message and a plugin write.
        assert optimizerRegistry().kind == "acquisition_optimizer"
        assert "optimizer" not in KindTable.default()


class TestTheRegistryIsLookedUpAtEachCall:
    def test_a_swapped_table_is_followed(self, isolatedOptimizerKind: KindTable) -> None:
        swapped = isolatedOptimizerKind.registry("acquisition_optimizer")

        assert optimizerRegistry() is swapped
        assert swapped is not _REAL_REGISTRY

    def test_the_isolated_kind_starts_empty(self, isolatedOptimizerKind: KindTable) -> None:
        # What the registration tests count and list must not depend on the real optimizers
        # that the package registers by then.
        assert isolatedOptimizerKind.registry("acquisition_optimizer").names() == []

    def test_what_a_test_registers_in_a_swapped_table_never_reaches_the_real_one(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        defineFake("only_in_the_test_v1")

        assert "only_in_the_test_v1" in optimizerRegistry()
        assert "only_in_the_test_v1" in isolatedOptimizerKind.registry("acquisition_optimizer")

    def test_the_real_registry_is_back_after_the_test(self) -> None:
        # Runs after the test above in file order, and fails if the swap leaked.
        assert optimizerRegistry() is _REAL_REGISTRY
        assert "only_in_the_test_v1" not in optimizerRegistry()
        assert "fake_v1" not in optimizerRegistry()

    def test_the_other_kinds_are_copied_with_their_entries(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        # A test builds a search space, whose parameters and constraints look their kinds up
        # in the registries of the process-wide table. `KindTable.default()` is the swapped
        # table here, so the real kinds are the ones taken before the swap. Kinds are only ever
        # added (another test module may import a layer after this one is imported), so what
        # is checked is that none of the kinds known then is missing from the copy.
        assert set(_REAL_KINDS) <= set(isolatedOptimizerKind.kinds())
        for kind in ("parameter", "constraint"):
            assert isolatedOptimizerKind.registry(kind).names() != []
        assert isolatedOptimizerKind.registry("acquisition_optimizer") is not _REAL_REGISTRY


class TestImportingThePackage:
    """The kind and its tags exist as soon as `planexs.optimizers` is imported, in a fresh
    interpreter that has imported nothing else: the population rule (specification 5.12).
    """

    FIVE = (
        "space:categorical",
        "space:conditional",
        "constraints:linear",
        "constraints:equality",
        "constraints:nonlinear",
    )

    def test_it_defines_the_kind_and_has_the_five_tags(self) -> None:
        program = (
            "import planexs.optimizers\n"
            "from planexs.core.CapabilityVocabulary import CapabilityVocabulary\n"
            "from planexs.core.KindTable import KindTable\n"
            "vocabulary = CapabilityVocabulary.default()\n"
            "print('acquisition_optimizer' in KindTable.default())\n"
            f"for tag in {self.FIVE!r}:\n"
            "    print(tag in vocabulary)\n"
        )

        assert run(program) == ["True"] * 6

    def test_importing_the_registry_module_alone_is_enough_to_define_the_kind(self) -> None:
        program = (
            "from planexs.optimizers.optimizerRegistry import optimizerRegistry\n"
            "print(optimizerRegistry().kind)\n"
        )

        assert run(program) == ["acquisition_optimizer"]

    def test_importing_the_decorator_alone_defines_the_kind_and_the_tags(self) -> None:
        # What a plugin imports first: it declares tags right after, so they must exist.
        program = (
            "from planexs.optimizers.registerOptimizer import registerOptimizer\n"
            "from planexs.core.CapabilityVocabulary import CapabilityVocabulary\n"
            "from planexs.core.KindTable import KindTable\n"
            "vocabulary = CapabilityVocabulary.default()\n"
            "print('acquisition_optimizer' in KindTable.default())\n"
            f"for tag in {self.FIVE!r}:\n"
            "    print(tag in vocabulary)\n"
        )

        assert run(program) == ["True"] * 6

    def test_the_tag_that_an_optimizer_needs_from_the_acquisition_exists_too(self) -> None:
        # `botorch_relaxed_v1` needs `acquisition:differentiable`, a tag of the acquisition
        # layer: it must exist whichever of the two layers a plugin imports first.
        program = (
            "from planexs.optimizers.registerOptimizer import registerOptimizer\n"
            "from planexs.core.CapabilityVocabulary import CapabilityVocabulary\n"
            "print('acquisition:differentiable' in CapabilityVocabulary.default())\n"
        )

        assert run(program) == ["True"]

    def test_the_package_pulls_in_no_engine_it_does_not_need(self) -> None:
        # The layer may import BoTorch, but never Ax: only `adapters` may (specification 5.1).
        program = (
            "import sys\n"
            "import planexs.optimizers\n"
            "from planexs.optimizers.registerOptimizer import registerOptimizer\n"
            "print('ax' in sys.modules)\n"
        )

        assert run(program) == ["False"]
