"""The snapshot model imports nothing above the domain (roadmap task P8-02, specification 5.1).

`persistence` may depend on `core` and `domain` only, so that a process with no
machine-learning library, and no configuration or study layer, can read, validate and write a
snapshot. `scripts/check_layering.py` reads the source for this. The check here looks at what a
fresh interpreter has loaded after importing the new modules, which sees what a reader of the
source cannot: an import built from a string, or one that happens through another library.

The check is a helper that takes the directory to read, and the last tests run it on a
throwaway tree that holds a module with a forbidden import, so the evidence that it fails when
it should is part of the suite (the same method as `test_layer_purity.py`).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[3] / "src"

#: The modules of the new snapshot, which nothing above the domain may be reached from.
SNAPSHOT_MODULES = (
    "planexs.persistence.Snapshot",
    "planexs.persistence.ManifestEntry",
    "planexs.persistence.PluginOrigin",
    "planexs.persistence.ReproducibilityMetadata",
)

#: The layers a snapshot may be built from, and the libraries it must never load.
ALLOWED_LAYERS = {"core", "domain", "persistence"}
MACHINE_LEARNING_LIBRARIES = ("torch", "botorch", "gpytorch", "ax")

_SCRIPT = """
import importlib, json, sys

for name in sys.argv[1:]:
    importlib.import_module(name)
print(json.dumps(sorted(sys.modules)))
"""


def loadedBy(modules: tuple[str, ...], source: Path) -> set[str]:
    """Imports `modules` in a fresh interpreter that reads planexs from `source`.

    Args:
        modules: The dotted names to import.
        source: The directory that holds the top-level `planexs` directory. It is first on the
            interpreter's path, so the planexs that is read is the one there.

    Returns:
        The name of every module that the interpreter holds afterwards.
    """
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", _SCRIPT, *modules],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": str(source)},
    )
    assert result.returncode == 0, result.stderr
    return set(json.loads(result.stdout))


def layersOf(loaded: set[str]) -> set[str]:
    """The layers of planexs that have a module loaded (`core`, `domain`, ...)."""
    return {name.split(".")[1] for name in loaded if name.startswith("planexs.")}


def librariesOf(loaded: set[str]) -> list[str]:
    """The machine-learning libraries that are loaded, by their top-level name."""
    return sorted({name.split(".")[0] for name in loaded} & set(MACHINE_LEARNING_LIBRARIES))


# Module-level, and not a method of the class: a class-scoped fixture that is an instance
# method is deprecated (it runs once per class but would be bound to one test's instance).
@pytest.fixture(scope="module")
def loaded() -> set[str]:
    return loadedBy(SNAPSHOT_MODULES, SRC)


class TestTheSnapshotModules:
    def test_every_module_was_imported(self, loaded: set[str]) -> None:
        # Without this, a check that imported nothing would pass for any snapshot.
        assert set(SNAPSHOT_MODULES) <= loaded

    def test_only_the_core_the_domain_and_persistence_are_loaded(
        self, loaded: set[str]
    ) -> None:
        assert layersOf(loaded) == ALLOWED_LAYERS

    def test_no_machine_learning_library_is_loaded(self, loaded: set[str]) -> None:
        assert librariesOf(loaded) == []

    def test_the_legacy_snapshot_and_repository_are_not_pulled_in(
        self, loaded: set[str]
    ) -> None:
        assert "planexs.persistence.LegacyStudySnapshot" not in loaded
        assert "planexs.persistence.JsonStudyRepository" not in loaded


def writeTree(root: Path, files: dict[str, str]) -> Path:
    """Writes a throwaway source tree: `files` maps a path under `root` to its source.

    The tree holds a `planexs` package with a clean `core`, `domain` and `persistence`, an
    `encoding` layer that `persistence` must not reach, and a stub for each machine-learning
    library, so that a scratch module can import one without the real library being loaded.
    """
    clean = {
        "planexs/__init__.py": "",
        "planexs/core/__init__.py": "",
        "planexs/domain/__init__.py": "",
        "planexs/domain/clean.py": "from planexs.core import __name__ as _core\n",
        "planexs/encoding/__init__.py": "",
        "planexs/persistence/__init__.py": "",
        "planexs/persistence/clean.py": "from planexs.domain import clean\n",
        **{f"{library}.py": "" for library in MACHINE_LEARNING_LIBRARIES},
        **files,
    }
    for relative, source in clean.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source), encoding="utf-8")
    return root


class TestTheCheckCanFail:
    """The checks above, run on trees with a bad module in them: they must notice. Each test
    also checks that the interpreter read the scratch tree, by looking for a module that
    exists only there.
    """

    def test_a_clean_tree_passes(self, tmp_path: Path) -> None:
        tree = writeTree(tmp_path, {})

        loaded = loadedBy(("planexs.persistence.clean",), tree)

        assert "planexs.persistence.clean" in loaded
        assert layersOf(loaded) == ALLOWED_LAYERS
        assert librariesOf(loaded) == []

    def test_a_persistence_module_that_imports_a_layer_above_the_domain(
        self, tmp_path: Path
    ) -> None:
        tree = writeTree(
            tmp_path, {"planexs/persistence/reaches_up.py": "import planexs.encoding\n"}
        )

        loaded = loadedBy(("planexs.persistence.reaches_up",), tree)

        assert "planexs.persistence.reaches_up" in loaded  # the scratch tree was read
        assert layersOf(loaded) - ALLOWED_LAYERS == {"encoding"}

    def test_a_persistence_module_that_reaches_up_through_a_from_import(
        self, tmp_path: Path
    ) -> None:
        tree = writeTree(
            tmp_path, {"planexs/persistence/reaches_up.py": "from planexs import encoding\n"}
        )

        loaded = loadedBy(("planexs.persistence.reaches_up",), tree)

        assert layersOf(loaded) - ALLOWED_LAYERS == {"encoding"}

    @pytest.mark.parametrize("library", MACHINE_LEARNING_LIBRARIES)
    def test_a_persistence_module_that_imports_a_machine_learning_library(
        self, tmp_path: Path, library: str
    ) -> None:
        tree = writeTree(tmp_path, {"planexs/persistence/leaky.py": f"import {library}\n"})

        loaded = loadedBy(("planexs.persistence.leaky",), tree)

        assert "planexs.persistence.leaky" in loaded
        assert librariesOf(loaded) == [library]

    def test_a_chain_of_modules_that_ends_in_a_library(self, tmp_path: Path) -> None:
        tree = writeTree(
            tmp_path,
            {
                "planexs/persistence/front.py": "from planexs.persistence import middle\n",
                "planexs/persistence/middle.py": "from planexs.domain import back\n",
                "planexs/domain/back.py": "import botorch\n",
            },
        )

        loaded = loadedBy(("planexs.persistence.front",), tree)

        assert librariesOf(loaded) == ["botorch"]

    def test_the_check_reads_the_tree_it_is_given_and_not_the_installed_package(
        self, tmp_path: Path
    ) -> None:
        # The real persistence layer has a module called `Snapshot`. The scratch one does not:
        # if the interpreter read the installed package, it would find one.
        tree = writeTree(tmp_path, {})

        loaded = loadedBy(("planexs.persistence.clean",), tree)

        assert "planexs.persistence.Snapshot" not in loaded
