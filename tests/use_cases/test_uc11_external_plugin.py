"""UC-11: a study that uses components defined outside the package (roadmap task P9-11;
specification 7, 1.3, FR18, FR19; plugins, decision D-10, 5.11 and 5.12).

The extension guarantee of the specification is that anything that fits the loop of a study can
be added by writing components and registering them, with no change to planexs. It is tested
here, and not promised, on a package that planexs does not contain: `uc11_lab_plugin`, in
`tests/use_cases/external_plugin/`. It defines

- a kernel, `lab_rational_quadratic_v1` (a rational quadratic covariance function),
- an acquisition, `lab_quantile_bound_v1` (the quantile `mean + z * std` of the predicted
  objective, as a native BoTorch acquisition function written in the package), and
- an analysis, `lab_fit_report_v1` (the best value after each trial, and the kernel and the
  lengthscales of the model that was fitted),

and imports from planexs only the contracts of those kinds (checked below, from the source of
the package). The test installs it as a distribution would be installed: the package is
copied into a directory beside a `.dist-info` directory that holds the name, the version and an
entry point in the group `planexs.plugins` (`installPlugin.py` next to the package), and the
directory is put on `sys.path`. Nothing else tells planexs the plugin exists.

**What the scenario shows.**

1. A study is described by a configuration that names the three components, and nothing else
   (FR18): the kernel inside the surrogate, the acquisition, the analysis. `loadPlugins`
   finds the plugin by its entry point, and the study runs on 2 parameters and 1 outcome for a
   budget of 16 evaluations. The model that the policy fits has the plugin's kernel, the
   acquisition that chooses the points is the plugin's, and `analyze` returns the plugin's
   result (FR19).
2. The study is saved in the middle of the run, in one file that names the plugin of each
   plugin component, with its version. It is loaded with the plugin present and continues as
   if it had never stopped.
3. Loaded without the plugin, it fails with a `RegistryError` that names each component, the
   plugin and its version, and says to install it and to call `loadPlugins()`; with the plugin
   installed but not loaded, the error says that, instead. Loading a file never imports the
   plugin: the snapshot is data (5.11).
4. The library is the same before and after: no file under `src/planexs` mentions the plugin,
   and the processes that load the plugin do it into a copy of the table of registries, so the
   rest of the test session never sees it.

**What a simulated process is.** Registered names are permanent (3.7): a component cannot be
unregistered, so a test that registered the plugin in the process-wide table would leave it
there for every other test. The test keeps the real table untouched. `Interpreter` is the
state that a new process starts from, as far as the plugin is concerned: a copy of the table
that holds only what planexs registers itself (the same technique as the `isolatedKindTable`
fixture of the unit tests of `core`), the plugin's modules not imported, and the directory of
the installation on `sys.path` or not. One `with Interpreter(...)` block is one process.
`test_the_example_runs_in_a_new_interpreter` runs the whole scenario in a real new one.

**The acceptance numbers, and how each was chosen.**

- `BUDGET = 16`: 6 evaluations of a Sobol design (3 for each parameter, twice the 3
  hyperparameters of the kernel: two lengthscales and the scale-mixture parameter) and then
  10 chosen by the model. It is the smallest budget of 8, 10, 12, 14 and 16 at which the study
  of every seed from 3 to 8 is under the bar of the next point: the best value after 8, 10, 12,
  14 and 16 evaluations was over 1.0 for 6, 5, 5, 3 and 0 of the 6 seeds (Python 3.13.18).
- `GOOD_ENOUGH = 1.0`: the best observed value of the study, on the Branin function (minimum
  0.398, which the study cannot know). Random search with the same budget has a median of
  1.43 over the 15 seeds of `RANDOM_SEEDS`, a best of 0.61 and a worst of 9.64. The study, run
  with the seeds 3 to 8, found 0.424, 0.425, 0.563, 0.432, 0.478 and 0.416. The bar is above
  all six (the worst is 0.563) and under the median of random search (the test checks that
  too), so it asks that the plugin steer the search, not that it find the optimum.
- `SAVE_AFTER = 8`: the save is made after 8 evaluations, 2 asks into the model phase, so the
  reloaded study has to refit a model with the plugin's kernel and choose points with the
  plugin's acquisition, and not only to go on with the design.
- `REPLAY_TOLERANCE = 1e-9`: the largest difference allowed between a suggestion made after a
  reload and the same suggestion of the uninterrupted run, in the units of the parameters. The
  replay test (P8-08) and UC-10 measure 0.0 and use the same number, which is far below the
  difference that a lost ask counter makes (1.4e-3 or more, measured in UC-10).
- `EXACT_TOLERANCE = 1e-9`: the plugin's acquisition against `-mean + z * std` computed from
  the posterior of the same model, over 81 points of the encoded space, in 64-bit floats. The
  measured gap is 0.0, so the bound is only the rounding that a different order of operations
  could add.
- `ENGINE_TOLERANCE = 1e-5`: the same against `ucb_v1`, which scores the same quantity with
  BoTorch's own function (its `beta` is the normal quantile of the level, `z`). The engine
  keeps `beta` in a 32-bit buffer, so its multiplier is off by up to 6e-8 of itself: at most
  6e-8 * z * std, which is 3.3e-6 for the largest `std` measured over the 81 points (42.3),
  and the gap measured is 3.1e-7 (Python 3.13.18). The bound is three times that largest
  possible gap. Whole studies that differ only in this choice do not give the same points,
  and the test does not ask for it: the optimizer draws from a stream derived for the
  component, so its starting points change with the name of the acquisition (the points of
  the two studies differ by up to 9e-3, in the units of the parameters, over 6 seeds, and
  both find 0.42 to 0.56).
- `KERNEL_TOLERANCE = 1e-12`: the plugin's kernel against the closed form of the rational
  quadratic function, `(1 + r^2 / (2 * alpha)) ** -alpha` with `r` the distance in units of
  the lengthscales, in 64-bit floats and at the `alpha` and lengthscales that the kernel holds.

Every study is seeded, and the function it is run on has no noise, so the test is
deterministic.
"""

from __future__ import annotations

import ast
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from types import ModuleType
from typing import Any

import pytest
import torch

from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.acquisitionRegistry import acquisitionRegistry
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ConfigError import ConfigError
from planexs.core.configFiles import parseConfig
from planexs.core.KindTable import KindTable
from planexs.core.loadPlugins import PLUGIN_ENTRY_POINT_GROUP, loadPlugins
from planexs.core.RegistryError import RegistryError
from planexs.core.resolveComponent import resolveComponent
from planexs.study.Study import Study
from planexs.surrogates.kernels.kernelRegistry import kernelRegistry

# --------------------------------------------------------------------------------------------
# The numbers of the acceptance, explained in the docstring of the module.
# --------------------------------------------------------------------------------------------

#: Evaluations of each study: the design, and then the model.
DESIGN_POINTS = 6
BUDGET = 16

#: The study is saved after this many evaluations, two of them chosen by the model.
SAVE_AFTER = 8

#: The best observed value that a study must reach, and the seeds of the studies.
GOOD_ENOUGH = 1.0
STUDY_SEED = 3
RANDOM_SEEDS = tuple(range(101, 116))

#: The tolerances, in the units of what they compare.
REPLAY_TOLERANCE = 1e-9
EXACT_TOLERANCE = 1e-9
ENGINE_TOLERANCE = 1e-5
KERNEL_TOLERANCE = 1e-12

#: The level of the quantile of the acquisition in the configuration, and the quantity of
#: `ucb_v1` that scores the same thing: its `beta` is the normal quantile of the level.
LEVEL = 0.9
BETA = NormalDist().inv_cdf(LEVEL)

#: The registered names of the plugin, as they are written in a configuration.
KERNEL = "lab_rational_quadratic_v1"
ACQUISITION = "lab_quantile_bound_v1"
ANALYSIS = "lab_fit_report_v1"
COMPONENTS = (("acquisition", ACQUISITION), ("analysis", ANALYSIS), ("kernel", KERNEL))

REPOSITORY = Path(__file__).parents[2]
PLUGIN_DIRECTORY = Path(__file__).parent / "external_plugin"
EXAMPLE = REPOSITORY / "examples" / "uc11_external_plugin.py"

#: The study of the scenario, as a laboratory would write it. The three components of the
#: plugin are named here and in no other place of the scenario: the kernel inside the
#: surrogate, the acquisition, and the analysis.
CONFIG_YAML = f"""\
problem:
  search_space:
    parameters:
      - {{type: range, name: x1, bounds: [-5.0, 10.0]}}
      - {{type: range, name: x2, bounds: [0.0, 15.0]}}
  outcomes:
    - {{name: y, type: continuous}}
goal:
  type: optimize_v1
  outcomes: {{y: minimize}}
seed: {STUDY_SEED}
policy:
  type: composed_v1
  design: {{type: sobol_v1, n_points: {DESIGN_POINTS}}}
  surrogate:
    type: single_task_gp_v1
    kernel: {{type: {KERNEL}, alpha: 1.0}}
  acquisition: {{type: {ACQUISITION}, level: {LEVEL}}}
  acquisition_optimizer: {{type: botorch_mixed_v1}}
analyses:
  - {{type: {ANALYSIS}}}
"""

#: What a plugin may import from planexs: the contract of each kind (the abstract class that a
#: component derives from, the decorator that registers it, and the types that the contract
#: hands over or asks for), the base of every configuration and the error of a bad one.
#: `planexs.goals.OptimizeGoalConfig` is the one name that is not a contract of the three
#: kinds: an acquisition must read the direction of the objective, and the abstract goal has
#: no way to give it, so the plugin reads the schema of the goal that planexs ships (see the
#: note of the roadmap task).
PUBLIC_CONTRACTS = frozenset(
    {
        "planexs.surrogates.kernels.AbstractKernelBuilder",
        "planexs.surrogates.kernels.registerKernel",
        "planexs.acquisition.AbstractAcquisitionBuilder",
        "planexs.acquisition.AcquisitionBuildContext",
        "planexs.acquisition.registerAcquisition",
        "planexs.analyses.AbstractAnalysis",
        "planexs.analyses.AnalysisResult",
        "planexs.analyses.AnalysisState",
        "planexs.analyses.SurrogateProvider",
        "planexs.analyses.registerAnalysis",
        "planexs.core.ComponentConfig",
        "planexs.core.ConfigError",
        "planexs.domain.TrialState",
        "planexs.goals.OptimizeGoalConfig",
    }
)


def _loadInstaller() -> ModuleType:
    """The installer that sits next to the package of the plugin, loaded by its path: the test
    directories have no `__init__.py`, so a module is imported only from its own directory."""
    path = PLUGIN_DIRECTORY / "installPlugin.py"
    spec = importlib.util.spec_from_file_location("uc11_install_plugin", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


installer = _loadInstaller()
PACKAGE: str = installer.PACKAGE
DISTRIBUTION: str = installer.DISTRIBUTION
VERSION: str = installer.VERSION
ENTRY_POINT: str = installer.ENTRY_POINT

#: The process-wide table, as it is when this module is imported. Nothing here registers into
#: it, and a fixture checks at the end of the module that nothing did.
REAL_TABLE = KindTable.default()


def copyOfTable(source: KindTable) -> KindTable:
    """A new table that holds the same components as `source`, and shares no state with it."""
    copy = KindTable(source.vocabulary)
    for kind in source.kinds():
        registry = copy.define(kind)
        for name in source.registry(kind).names():
            registry.register(source.registry(kind).lookup(name))
    return copy


def isPluginModule(name: str) -> bool:
    """Whether a module belongs to the package of the plugin."""
    return name == PACKAGE or name.startswith(f"{PACKAGE}.")


class Interpreter:
    """The state of a new Python process, as far as the plugin is concerned.

    Inside the block the process-wide table is a copy of the real one (so what planexs
    registers is there, and what the plugin registers goes to the copy), the modules of the
    plugin are not imported, and `sys.path` starts with `sites`: the directories where the
    plugin was installed, if it was. On leaving, the real table is back, and so are the module
    list and the path.
    """

    def __init__(self, *sites: Path) -> None:
        self._sites = sites
        self._patch = pytest.MonkeyPatch()

    def __enter__(self) -> Interpreter:
        self._patch.setattr("planexs.core.KindTable._DEFAULT_TABLE", copyOfTable(REAL_TABLE))
        self._patch.setattr(sys, "path", [*map(str, self._sites), *sys.path])
        self._forgetPlugin()
        importlib.invalidate_caches()
        return self

    def __exit__(self, *exception: object) -> None:
        self._forgetPlugin()
        self._patch.undo()
        importlib.invalidate_caches()

    @staticmethod
    def _forgetPlugin() -> None:
        for name in [name for name in sys.modules if isPluginModule(name)]:
            del sys.modules[name]


def evaluate(parameters: Mapping[str, Any]) -> dict[str, float]:
    """The experiment: the Branin function, whose minimum is 0.397887. It is the same for the
    same arguments, so a study is deterministic through its seed alone."""
    x1, x2 = float(parameters["x1"]), float(parameters["x2"])
    b, c, t = 5.1 / (4.0 * math.pi**2), 5.0 / math.pi, 1.0 / (8.0 * math.pi)
    y = (x2 - b * x1**2 + c * x1 - 6.0) ** 2 + 10.0 * (1.0 - t) * math.cos(x1) + 10.0
    return {"y": y}


def newStudy() -> Study:
    """The study of the scenario, from its configuration."""
    return Study.fromConfig(parseConfig(CONFIG_YAML, "yaml"))


@dataclass
class Run:
    """What a loop of asks and tells collected."""

    points: list[tuple[float, float]]
    values: list[float]
    phases: list[str]


def askAndTell(study: Study, asks: int) -> Run:
    """The loop of specification 5.2: one point at a time, evaluated and told at once."""
    run = Run([], [], [])
    for _ in range(asks):
        (trial,) = study.ask(1)
        value = evaluate(trial.parameters)["y"]
        study.tell(trial.id, {"y": value})
        run.points.append((float(trial.parameters["x1"]), float(trial.parameters["x2"])))
        run.values.append(value)
        run.phases.append(str(trial.metadata["phase"]))
    return run


def largestDifference(
    left: Sequence[tuple[float, float]], right: Sequence[tuple[float, float]]
) -> float:
    """The largest difference between two sequences of points, over every coordinate."""
    assert len(left) == len(right)
    return max(
        abs(a - b) for p, q in zip(left, right, strict=True) for a, b in zip(p, q, strict=True)
    )


def repository(path: Path) -> dict[str, str]:
    """The repository configuration of a snapshot file (specification 5.11)."""
    return {"type": "json_v1", "path": str(path)}


# --------------------------------------------------------------------------------------------
# The scenario, run once for the module.
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def theRealTableIsLeftAlone() -> Iterator[None]:
    """Checks at the end of the module that the plugin never reached the real table, and that
    none of its modules stayed imported."""
    yield
    for kind, name in COMPONENTS:
        assert name not in REAL_TABLE.registry(kind), f"{name} leaked into the real table"
    assert not [name for name in sys.modules if isPluginModule(name)]


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A directory with the plugin installed in it, as a package manager would leave it."""
    directory = tmp_path_factory.mktemp("site-packages")
    installer.installPlugin(directory)
    return directory


@pytest.fixture
def loadedPlugin(site: Path) -> Iterator[None]:
    """A new process in which the plugin is installed and loaded."""
    with Interpreter(site):
        loadPlugins()
        yield


@dataclass(frozen=True)
class Uninterrupted:
    """What the run that is never stopped produced."""

    entry_points: tuple[str, ...]
    run: Run
    reports: tuple[Any, ...]
    snapshot: Path
    final: Path
    kernel_class: str
    alpha: float
    gap_to_exact: float
    gap_to_ucb: float
    scores: tuple[float, ...]
    resolved_policy: dict[str, Any]
    study_config: dict[str, Any]


@pytest.fixture(scope="module")
def uninterrupted(site: Path, tmp_path_factory: pytest.TempPathFactory) -> Uninterrupted:
    """The study of the scenario, run through its budget in a process with the plugin loaded,
    and saved after `SAVE_AFTER` evaluations and at the end."""
    directory = tmp_path_factory.mktemp("snapshots")
    with Interpreter(site):
        entry_points = loadPlugins()
        study = newStudy()
        run = askAndTell(study, SAVE_AFTER)
        study.save(repository(directory / "middle.json"))
        later = askAndTell(study, BUDGET - SAVE_AFTER)
        run.points += later.points
        run.values += later.values
        run.phases += later.phases
        study.save(repository(directory / "end.json"))

        # The model and the acquisition that the policy really uses, read after the last ask.
        surrogate = study.surrogate()
        kernel = surrogate.model.covar_module
        context = AcquisitionBuildContext(
            surrogate=surrogate, goal=study.goal, generator=torch.Generator().manual_seed(0)
        )
        built = {}
        for config in (
            {"type": ACQUISITION, "level": LEVEL},
            {"type": "ucb_v1", "beta": BETA},
        ):
            resolved = resolveComponent(acquisitionRegistry(), config)
            built[config["type"]] = resolved.entry.builder(resolved.config).build(context)
        axis = torch.linspace(0.0, 1.0, 9, dtype=surrogate.encoder.dtype)
        grid = torch.cartesian_prod(axis, axis).reshape(-1, 1, 2)
        ours = built[ACQUISITION](grid).detach()
        theirs = built["ucb_v1"](grid).detach()
        # The quantity itself, from the posterior of the model: the objective is minimized, so
        # the score is `-mean + z * std`.
        posterior = surrogate.model.posterior(grid.reshape(-1, 2))
        exact = (-posterior.mean + BETA * posterior.variance.sqrt()).reshape(-1).detach()
        return Uninterrupted(
            entry_points=entry_points,
            run=run,
            reports=study.analyze(),
            snapshot=directory / "middle.json",
            final=directory / "end.json",
            kernel_class=type(kernel).__name__,
            alpha=float(kernel.alpha.detach()),
            gap_to_exact=float((ours - exact).abs().max()),
            gap_to_ucb=float((ours - theirs).abs().max()),
            scores=tuple(float(value) for value in ours.flatten()),
            resolved_policy=study.resolvedPolicyConfig(),
            study_config=study.toConfig(),
        )


@dataclass(frozen=True)
class Continued:
    """What the study loaded from the middle snapshot did, in a process of its own."""

    asks_at_load: int
    trials_at_load: int
    run: Run
    reports: tuple[Any, ...]


@pytest.fixture(scope="module")
def continued(site: Path, uninterrupted: Uninterrupted) -> Continued:
    """The study saved after `SAVE_AFTER` evaluations, loaded in a new process in which the
    plugin is installed and loaded, and run to the end of its budget."""
    with Interpreter(site):
        loadPlugins()
        study = Study.load(repository(uninterrupted.snapshot))
        asks, trials = study.ask_count, len(study.trials())
        run = askAndTell(study, BUDGET - SAVE_AFTER)
        return Continued(asks, trials, run, study.analyze())


@pytest.fixture(scope="module")
def randomSearch() -> list[float]:
    """The best value of random search at the same budget, for each seed of the baseline. It is
    the registered `random_policy_v1` policy written into the same configuration, and needs no
    plugin."""
    best = []
    for seed in RANDOM_SEEDS:
        config = parseConfig(CONFIG_YAML, "yaml")
        config["seed"] = seed
        config["policy"] = {"type": "random_policy_v1"}
        config["analyses"] = []
        best.append(min(askAndTell(Study.fromConfig(config), BUDGET).values))
    return best


# --------------------------------------------------------------------------------------------
# The plugin is outside the package, and uses only what a plugin is given.
# --------------------------------------------------------------------------------------------


def pluginSources() -> list[Path]:
    """The source files of the package of the plugin."""
    return sorted((PLUGIN_DIRECTORY / PACKAGE).glob("*.py"))


class TestThePluginIsOutsideThePackage:
    def test_it_is_not_importable_until_it_is_installed(self) -> None:
        with Interpreter():
            assert importlib.util.find_spec(PACKAGE) is None

    def test_it_imports_only_the_public_contracts_of_planexs(self) -> None:
        imported: set[str] = set()
        for path in pluginSources():
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    assert node.level == 0, f"{path.name}: a relative import"
                    modules = [node.module or ""]
                elif isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                else:
                    continue
                imported |= {m for m in modules if m == "planexs" or m.startswith("planexs.")}
        assert imported, "the plugin imports nothing from planexs: the check looks at nothing"
        assert imported <= PUBLIC_CONTRACTS, sorted(imported - PUBLIC_CONTRACTS)

    def test_each_public_contract_it_may_import_exists(self) -> None:
        for module in sorted(PUBLIC_CONTRACTS):
            assert importlib.util.find_spec(module) is not None, module

    def test_it_uses_the_contract_of_each_of_the_three_kinds(self) -> None:
        text = "\n".join(path.read_text(encoding="utf-8") for path in pluginSources())
        for decorator in ("registerKernel", "registerAcquisition", "registerAnalysis"):
            assert f"@{decorator}(" in text

    def test_its_package_imports_every_module_that_registers_something(self) -> None:
        init = (PLUGIN_DIRECTORY / PACKAGE / "__init__.py").read_text(encoding="utf-8")
        registering = [
            path.stem
            for path in pluginSources()
            if path.stem != "__init__" and "@register" in path.read_text(encoding="utf-8")
        ]
        assert len(registering) == 3
        for module in registering:
            assert module in init, f"{module} is not imported by the package"

    def test_no_file_of_the_library_mentions_the_plugin(self) -> None:
        names = (PACKAGE, "uc11", KERNEL, ACQUISITION, ANALYSIS, DISTRIBUTION)
        sources = sorted((REPOSITORY / "src" / "planexs").rglob("*.py"))
        assert len(sources) > 300, "the library was not found: the check looks at nothing"
        mentioning = [
            str(path.relative_to(REPOSITORY))
            for path in sources
            if any(name in path.read_text(encoding="utf-8") for name in names)
        ]
        assert mentioning == []


# --------------------------------------------------------------------------------------------
# The plugin is installed as a distribution, and discovered by its entry point.
# --------------------------------------------------------------------------------------------


class TestItIsInstalledAsADistribution:
    def test_the_distribution_says_what_it_is(self, site: Path) -> None:
        with Interpreter(site):
            distribution = importlib.metadata.distribution(DISTRIBUTION)
            assert distribution.version == VERSION
            points = [
                point
                for point in distribution.entry_points
                if point.group == PLUGIN_ENTRY_POINT_GROUP
            ]
            assert [(point.name, point.value) for point in points] == [(ENTRY_POINT, PACKAGE)]

    def test_loading_plugins_finds_it_by_its_entry_point_and_registers_its_components(
        self, site: Path
    ) -> None:
        with Interpreter(site):
            for kind, name in COMPONENTS:
                assert name not in KindTable.default().registry(kind)

            assert loadPlugins() == (ENTRY_POINT,)

            for kind, name in COMPONENTS:
                entry = KindTable.default().registry(kind).lookup(name)
                assert entry.config_schema.__module__.startswith(f"{PACKAGE}.")
                assert entry.description
            assert Path(sys.modules[PACKAGE].__file__ or "").is_relative_to(site)
            assert not Path(sys.modules[PACKAGE].__file__ or "").is_relative_to(REPOSITORY)

    def test_loading_plugins_twice_changes_nothing(self, site: Path) -> None:
        with Interpreter(site):
            loadPlugins()
            names = {
                kind: KindTable.default().registry(kind).names() for kind, _ in COMPONENTS
            }
            loadPlugins()
            assert names == {
                kind: KindTable.default().registry(kind).names() for kind, _ in COMPONENTS
            }

    def test_a_package_without_an_entry_point_is_not_a_plugin(self, tmp_path: Path) -> None:
        installer.installPlugin(tmp_path, entry_point=False)
        with Interpreter(tmp_path):
            assert importlib.util.find_spec(PACKAGE) is not None
            assert loadPlugins() == ()
            for kind, name in COMPONENTS:
                assert name not in KindTable.default().registry(kind)


# --------------------------------------------------------------------------------------------
# What the three components are, and what the library does with them.
# --------------------------------------------------------------------------------------------


class TestTheComponentsAreRegisteredLikeAnyOther:
    def test_each_is_in_the_registry_of_its_kind_with_its_capability_tags(
        self, loadedPlugin: None
    ) -> None:
        acquisition = acquisitionRegistry().lookup(ACQUISITION)
        analysis = analysisRegistry().lookup(ANALYSIS)
        kernel = kernelRegistry().lookup(KERNEL)

        assert acquisition.needs == {
            "posterior:marginal_normal",
            "objectives:single",
            "goal:optimize",
        }
        assert acquisition.supports == {"acquisition:differentiable"}
        assert analysis.needs == {"goal:optimize", "objectives:single"}
        assert kernel.needs == frozenset()

    def test_loading_the_plugin_adds_these_three_names_and_changes_no_other(
        self, loadedPlugin: None
    ) -> None:
        added = {}
        for kind in REAL_TABLE.kinds():
            before = set(REAL_TABLE.registry(kind).names())
            after = set(KindTable.default().registry(kind).names())
            assert before <= after, f"a {kind} of planexs was lost"
            if after - before:
                added[kind] = sorted(after - before)

        assert added == {kind: [name] for kind, name in COMPONENTS}

    def test_a_name_that_is_taken_cannot_be_registered_again(self, loadedPlugin: None) -> None:
        entry = kernelRegistry().lookup(KERNEL)
        with pytest.raises(RegistryError, match="already registered"):
            kernelRegistry().register(entry)

    def test_the_kernel_is_the_rational_quadratic_function(self, loadedPlugin: None) -> None:
        resolved = resolveComponent(kernelRegistry(), {"type": KERNEL, "alpha": 2.0})
        kernel = resolved.entry.builder(resolved.config).makeKernel(2).double()
        left = torch.tensor([[0.1, 0.2], [0.9, 0.4], [0.5, 0.5]], dtype=torch.double)
        right = torch.tensor([[0.3, 0.7], [0.9, 0.4]], dtype=torch.double)

        got = kernel(left, right).to_dense().detach()

        # The parameters are read back from the kernel: it stores its starting values through
        # a softplus in 32 bits, so they differ from 2.0 and from the initial lengthscale in
        # the 8th digit, and the function is checked at the values it really holds.
        alpha = float(kernel.alpha.detach())
        scale = kernel.lengthscale.detach().reshape(-1)
        squared = (((left[:, None, :] - right[None, :, :]) / scale) ** 2).sum(-1)
        want = (1.0 + squared / (2.0 * alpha)) ** -alpha
        assert float((got - want).abs().max()) < KERNEL_TOLERANCE
        assert float(got[1, 1]) == pytest.approx(1.0, abs=KERNEL_TOLERANCE)
        assert alpha == pytest.approx(2.0, abs=1e-6)

    def test_the_kernel_has_one_lengthscale_for_each_column_or_one_for_all(
        self, loadedPlugin: None
    ) -> None:
        shapes = {}
        for ard in (True, False):
            resolved = resolveComponent(kernelRegistry(), {"type": KERNEL, "ard": ard})
            kernel = resolved.entry.builder(resolved.config).makeKernel(3)
            shapes[ard] = tuple(kernel.lengthscale.shape)
        assert shapes == {True: (1, 3), False: (1, 1)}

    def test_each_call_makes_a_new_kernel(self, loadedPlugin: None) -> None:
        resolved = resolveComponent(kernelRegistry(), {"type": KERNEL})
        builder = resolved.entry.builder(resolved.config)
        assert builder.makeKernel(2) is not builder.makeKernel(2)

    @pytest.mark.parametrize(
        ("kind", "settings", "field"),
        [
            ("kernel", {"type": KERNEL, "alpha": 500.0}, "alpha"),
            ("kernel", {"type": KERNEL, "alpha": 0.0}, "alpha"),
            ("kernel", {"type": KERNEL, "alpa": 1.0}, "alpa"),
            ("acquisition", {"type": ACQUISITION, "level": 0.3}, "level"),
            ("acquisition", {"type": ACQUISITION, "level": 1.0}, "level"),
            ("analysis", {"type": ANALYSIS, "lengthscales": "often"}, "lengthscales"),
        ],
    )
    def test_a_bad_setting_is_refused_with_the_path_of_the_field(
        self, loadedPlugin: None, kind: str, settings: dict[str, Any], field: str
    ) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveComponent(KindTable.default().registry(kind), settings)
        assert caught.value.field_path == field

    def test_the_library_checks_what_the_acquisition_needs_of_the_goal(
        self, loadedPlugin: None
    ) -> None:
        config = parseConfig(CONFIG_YAML, "yaml")
        config["goal"] = {"type": "level_set_v1", "outcome": "y", "level": 10.0}

        with pytest.raises(CompatibilityError) as caught:
            Study.fromConfig(config)

        message = str(caught.value)
        assert "goal:optimize" in message
        assert f"acquisition '{ACQUISITION}'" in message

    def test_the_configuration_resolves_to_the_plugin_by_name(
        self, loadedPlugin: None
    ) -> None:
        study = newStudy()

        policy = study.resolvedPolicyConfig()
        analyses = study.toConfig()["analyses"]

        assert policy["surrogate"]["kernel"]["type"] == KERNEL
        assert policy["surrogate"]["kernel"]["alpha"] == 1.0
        assert policy["acquisition"]["type"] == ACQUISITION
        assert policy["acquisition"]["level"] == LEVEL
        assert [item["type"] for item in analyses] == [ANALYSIS]


# --------------------------------------------------------------------------------------------
# The study runs on them.
# --------------------------------------------------------------------------------------------


class TestTheStudyRunsOnThePlugin:
    def test_the_plugin_was_found_by_its_entry_point(
        self, uninterrupted: Uninterrupted
    ) -> None:
        assert uninterrupted.entry_points == (ENTRY_POINT,)

    def test_the_study_describes_itself_with_the_names_of_the_configuration(
        self, uninterrupted: Uninterrupted
    ) -> None:
        policy = uninterrupted.resolved_policy
        assert policy["surrogate"]["kernel"]["type"] == KERNEL
        assert policy["acquisition"]["type"] == ACQUISITION
        analyses = uninterrupted.study_config["analyses"]
        assert [item["type"] for item in analyses] == [ANALYSIS]

    def test_the_design_comes_first_and_then_the_model(
        self, uninterrupted: Uninterrupted
    ) -> None:
        assert uninterrupted.run.phases == ["design"] * DESIGN_POINTS + ["model"] * (
            BUDGET - DESIGN_POINTS
        )

    def test_the_model_that_the_policy_fits_has_the_kernel_of_the_plugin(
        self, uninterrupted: Uninterrupted
    ) -> None:
        assert uninterrupted.kernel_class == "RQKernel"
        assert 0.1 <= uninterrupted.alpha <= 100.0

    def test_the_acquisition_scores_like_the_one_of_the_engine_that_means_the_same(
        self, uninterrupted: Uninterrupted
    ) -> None:
        assert len(uninterrupted.scores) == 81
        assert len(set(uninterrupted.scores)) > 20, "a flat score tells nothing"
        assert uninterrupted.gap_to_exact < EXACT_TOLERANCE
        assert uninterrupted.gap_to_ucb < ENGINE_TOLERANCE

    def test_the_search_is_better_than_random_search_with_the_same_budget(
        self, uninterrupted: Uninterrupted, randomSearch: list[float]
    ) -> None:
        best = min(uninterrupted.run.values)

        assert best <= GOOD_ENOUGH
        assert best < statistics.median(randomSearch)

    def test_the_analysis_of_the_plugin_reports_the_history_and_the_model(
        self, uninterrupted: Uninterrupted
    ) -> None:
        (report,) = uninterrupted.reports

        assert type(report).__module__.startswith(f"{PACKAGE}.")
        assert report.analysis == ANALYSIS
        assert len(report.best_so_far) == BUDGET
        assert report.best_so_far[-1] == min(uninterrupted.run.values)
        later = report.best_so_far[1:]
        assert all(a >= b for a, b in zip(report.best_so_far, later, strict=False))
        assert report.kernels == ("RQKernel",)
        assert [len(each) for each in report.lengthscales] == [2]
        assert all(value > 0.0 for value in report.lengthscales[0])


# --------------------------------------------------------------------------------------------
# Saving, and loading with the plugin present.
# --------------------------------------------------------------------------------------------


class TestTheSnapshotNamesThePlugin:
    def test_it_is_one_file_of_plain_json(self, uninterrupted: Uninterrupted) -> None:
        document = json.loads(uninterrupted.snapshot.read_text(encoding="utf-8"))
        assert isinstance(document, dict)

    def test_each_component_of_the_plugin_is_listed_with_its_distribution_and_version(
        self, uninterrupted: Uninterrupted
    ) -> None:
        manifest = json.loads(uninterrupted.snapshot.read_text(encoding="utf-8"))["manifest"]

        origins = {
            (item["kind"], item["name"]): item["plugin"]
            for item in manifest
            if item["plugin"] is not None
        }

        assert origins == {
            (kind, name): {"distribution": DISTRIBUTION, "version": VERSION}
            for kind, name in COMPONENTS
        }

    def test_the_components_of_planexs_are_listed_without_a_plugin(
        self, uninterrupted: Uninterrupted
    ) -> None:
        manifest = json.loads(uninterrupted.snapshot.read_text(encoding="utf-8"))["manifest"]
        own = {item["name"] for item in manifest if item["plugin"] is None}
        assert {"single_task_gp_v1", "sobol_v1", "botorch_mixed_v1", "optimize_v1"} <= own

    def test_the_snapshot_holds_no_code_of_the_plugin(
        self, uninterrupted: Uninterrupted
    ) -> None:
        text = uninterrupted.snapshot.read_text(encoding="utf-8")
        assert "import " not in text
        assert "def " not in text


class TestReloadedWithThePluginPresent:
    def test_the_study_comes_back_where_it_was_saved(self, continued: Continued) -> None:
        assert continued.asks_at_load == SAVE_AFTER
        assert continued.trials_at_load == SAVE_AFTER

    def test_it_continues_as_if_it_had_never_stopped(
        self, uninterrupted: Uninterrupted, continued: Continued
    ) -> None:
        want = uninterrupted.run.points[SAVE_AFTER:]

        assert continued.run.phases == uninterrupted.run.phases[SAVE_AFTER:]
        assert largestDifference(continued.run.points, want) < REPLAY_TOLERANCE

    def test_it_ends_with_the_same_analysis(
        self, uninterrupted: Uninterrupted, continued: Continued
    ) -> None:
        (before,) = uninterrupted.reports
        (after,) = continued.reports

        assert len(after.best_so_far) == BUDGET
        gaps = zip(before.best_so_far, after.best_so_far, strict=True)
        assert max(abs(a - b) for a, b in gaps) < REPLAY_TOLERANCE
        assert after.kernels == before.kernels

    def test_the_same_seed_gives_the_same_suggestions(
        self, loadedPlugin: None, uninterrupted: Uninterrupted
    ) -> None:
        again = askAndTell(newStudy(), SAVE_AFTER)

        assert largestDifference(again.points, uninterrupted.run.points[:SAVE_AFTER]) == 0.0


# --------------------------------------------------------------------------------------------
# Loading without the plugin.
# --------------------------------------------------------------------------------------------


class TestLoadedWithoutThePlugin:
    def test_it_fails_with_a_registry_error_that_names_each_component_and_the_plugin(
        self, uninterrupted: Uninterrupted
    ) -> None:
        with Interpreter(), pytest.raises(RegistryError) as caught:
            Study.load(repository(uninterrupted.snapshot))

        message = str(caught.value)
        for kind, name in COMPONENTS:
            assert f"{kind} '{name}'" in message
        assert message.count(f"{DISTRIBUTION} {VERSION}") == len(COMPONENTS)
        assert "not installed here" in message
        assert "loadPlugins()" in message
        assert caught.value.field_path == "manifest"

    def test_the_components_of_planexs_are_not_reported_missing(
        self, uninterrupted: Uninterrupted
    ) -> None:
        with Interpreter(), pytest.raises(RegistryError) as caught:
            Study.load(repository(uninterrupted.snapshot))
        for name in ("single_task_gp_v1", "sobol_v1", "botorch_mixed_v1"):
            assert name not in str(caught.value)

    def test_loading_a_file_runs_no_code_of_the_plugin(
        self, site: Path, uninterrupted: Uninterrupted
    ) -> None:
        with Interpreter(site):
            with pytest.raises(RegistryError):
                Study.load(repository(uninterrupted.snapshot))
            assert not [name for name in sys.modules if isPluginModule(name)]

    def test_with_the_plugin_installed_but_not_loaded_the_error_says_to_load_it(
        self, site: Path, uninterrupted: Uninterrupted
    ) -> None:
        with Interpreter(site), pytest.raises(RegistryError) as caught:
            Study.load(repository(uninterrupted.snapshot))

        message = str(caught.value)
        for kind, name in COMPONENTS:
            assert f"{kind} '{name}'" in message
        assert f"installed ({VERSION})" in message
        assert f"entry point '{ENTRY_POINT}'" in message
        assert "load it with loadPlugins()" in message
        assert "not installed here" not in message

    def test_after_loading_the_plugin_the_same_file_loads(
        self, site: Path, uninterrupted: Uninterrupted
    ) -> None:
        with Interpreter(site):
            with pytest.raises(RegistryError):
                Study.load(repository(uninterrupted.snapshot))

            loadPlugins()
            study = Study.load(repository(uninterrupted.snapshot))

            assert study.ask_count == SAVE_AFTER

    def test_a_study_that_does_not_use_the_plugin_loads_without_it(
        self, tmp_path: Path
    ) -> None:
        config = parseConfig(CONFIG_YAML, "yaml")
        config["policy"] = {"type": "random_policy_v1"}
        config["analyses"] = []
        study = Study.fromConfig(config)
        askAndTell(study, 3)
        study.save(repository(tmp_path / "plain.json"))

        with Interpreter():
            loaded = Study.load(repository(tmp_path / "plain.json"))

        assert len(loaded.trials()) == 3


# --------------------------------------------------------------------------------------------
# The whole scenario, in a process of its own.
# --------------------------------------------------------------------------------------------


def test_the_example_runs_in_a_new_interpreter() -> None:
    done = subprocess.run(
        [sys.executable, "-I", str(EXAMPLE), "--budget", "10", "--save-after", "7"],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONHASHSEED": "0"},
    )

    assert done.returncode == 0, done.stderr
    report = done.stdout
    for name in (KERNEL, ACQUISITION, ANALYSIS):
        assert name in report
    assert f"{DISTRIBUTION} {VERSION}" in report
    assert "loadPlugins()" in report
    assert "DIFFERENT" not in report
    assert "identical" in report
