"""Use case UC-11: a study that uses a kernel, an acquisition and an analysis that planexs does
not contain (roadmap task P9-11; specification 7, 1.3, FR18, FR19).

planexs cannot ship every kernel or acquisition function. What it guarantees is that a package
of your own can add them, with no change to planexs: write the components against the contract
of their kind, register each under a name of its own, and declare the package as a plugin. This
example shows the whole path with a small plugin, `uc11_lab_plugin`, kept in
`tests/use_cases/external_plugin/`:

- a kernel, `lab_rational_quadratic_v1`;
- an acquisition, `lab_quantile_bound_v1`;
- an analysis, `lab_fit_report_v1`.

The plugin imports only the contracts of planexs. A package declares itself a plugin with an
entry point in the group `planexs.plugins`, which is a name and the module that registers its
components (in a `pyproject.toml`, in the table `project.entry-points."planexs.plugins"`), and
`loadPlugins()` imports it. Here the plugin is installed into a temporary directory by the same
helper that its test uses, which writes what a package manager writes (the package, and a
`.dist-info` directory with its name, version and entry point), so that nothing is left on your
computer. With a real plugin you would run `pip install` instead.

The study is described by a configuration, in YAML, that names the three components, like any
other component of planexs (FR18). The example then:

1. installs the plugin and loads it;
2. runs the study, saves it in the middle, and goes on to the end of its budget;
3. loads the file with the plugin present, and shows that the study goes on exactly as the one
   that was never stopped;
4. loads the file in a new Python process that does not have the plugin, and prints the error:
   it names each missing component, the plugin and its version, and says how to get it.

Run it from the root of the repository, with the environment of the project::

    python examples/uc11_external_plugin.py [--budget 16] [--save-after 8]
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import math
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

from planexs.core.configFiles import parseConfig
from planexs.core.loadPlugins import loadPlugins
from planexs.study.Study import Study

#: Where the plugin is, as a source tree, and the helper that installs it.
PLUGIN_DIRECTORY = Path(__file__).parents[1] / "tests" / "use_cases" / "external_plugin"

#: The study. The three components of the plugin are the kernel inside the surrogate, the
#: acquisition, and the analysis: they are written here like any component of planexs.
CONFIG_YAML = """\
problem:
  search_space:
    parameters:
      - {type: range, name: x1, bounds: [-5.0, 10.0]}
      - {type: range, name: x2, bounds: [0.0, 15.0]}
  outcomes:
    - {name: y, type: continuous}
goal:
  type: optimize_v1
  outcomes: {y: minimize}
seed: 3
policy:
  type: composed_v1
  design: {type: sobol_v1, n_points: 6}
  surrogate:
    type: single_task_gp_v1
    kernel: {type: lab_rational_quadratic_v1, alpha: 1.0}
  acquisition: {type: lab_quantile_bound_v1, level: 0.9}
  acquisition_optimizer: {type: botorch_mixed_v1}
analyses:
  - {type: lab_fit_report_v1}
"""

#: What a colleague who has not installed the plugin runs: it loads the saved study, and prints
#: what planexs says. It is a new process, so nothing of this one is in it.
COLLEAGUE = """\
import sys

from planexs.core.RegistryError import RegistryError
from planexs.study.Study import Study

try:
    Study.load({"type": "json_v1", "path": sys.argv[1]})
except RegistryError as error:
    print(error)
else:
    print("LOADED")
"""

#: Two suggestions that differ by less than this are the same suggestion. The replay test of
#: planexs measures 0.0 and allows the same number.
TOLERANCE = 1e-9


def loadInstaller() -> ModuleType:
    """The helper that installs the plugin, loaded from its file next to the plugin."""
    path = PLUGIN_DIRECTORY / "installPlugin.py"
    spec = importlib.util.spec_from_file_location("uc11_install_plugin", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def evaluate(parameters: Mapping[str, Any]) -> dict[str, float]:
    """The experiment: the Branin function, whose minimum is 0.397887."""
    x1, x2 = float(parameters["x1"]), float(parameters["x2"])
    b, c, t = 5.1 / (4.0 * math.pi**2), 5.0 / math.pi, 1.0 / (8.0 * math.pi)
    return {"y": (x2 - b * x1**2 + c * x1 - 6.0) ** 2 + 10.0 * (1.0 - t) * math.cos(x1) + 10.0}


def askAndTell(study: Study, asks: int) -> list[tuple[float, float]]:
    """The loop of specification 5.2: one point at a time, evaluated and told at once. Returns
    the points that were suggested."""
    points = []
    for _ in range(asks):
        (trial,) = study.ask(1)
        study.tell(trial.id, evaluate(trial.parameters))
        points.append((float(trial.parameters["x1"]), float(trial.parameters["x2"])))
    return points


def largestDifference(
    left: Sequence[tuple[float, float]], right: Sequence[tuple[float, float]]
) -> float:
    """The largest difference between two sequences of points, over every coordinate."""
    assert len(left) == len(right)
    return max(
        abs(a - b) for p, q in zip(left, right, strict=True) for a, b in zip(p, q, strict=True)
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the example and prints what it shows. Returns 0, or 1 if a check of the example
    fails."""
    parser = argparse.ArgumentParser(description="UC-11: components defined outside planexs")
    parser.add_argument("--budget", type=int, default=16, help="evaluations of the study")
    parser.add_argument(
        "--save-after", type=int, default=8, help="evaluations before the save"
    )
    arguments = parser.parse_args(argv)
    budget, save_after = arguments.budget, arguments.save_after
    if not 6 < save_after < budget:
        parser.error(
            "--save-after must be above the 6 points of the design and below --budget"
        )

    installer = loadInstaller()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        site = root / "site-packages"
        site.mkdir()

        # 1. Install the plugin, and load it.
        installer.installPlugin(site)
        print(f"1. Installed {installer.DISTRIBUTION} {installer.VERSION} in a directory that")
        print(f"   holds {installer.PACKAGE} and its entry point '{installer.ENTRY_POINT}'")
        print("   in the group 'planexs.plugins'. Nothing in planexs knows about it yet.")
        sys.path.insert(0, str(site))
        importlib.invalidate_caches()
        loaded = loadPlugins()
        print(
            f"   loadPlugins() imported the plugin(s) {list(loaded)}; the package registered"
        )
        print("   lab_rational_quadratic_v1 (kernel), lab_quantile_bound_v1 (acquisition) and")
        print("   lab_fit_report_v1 (analysis).")

        # 2. Run the study from its configuration, and save it in the middle.
        study = Study.fromConfig(parseConfig(CONFIG_YAML, "yaml"))
        snapshot = root / "study.json"
        points = askAndTell(study, save_after)
        study.save({"type": "json_v1", "path": str(snapshot)})
        points += askAndTell(study, budget - save_after)
        (report,) = study.analyze()
        print(f"\n2. The study ran {budget} evaluations and was saved after {save_after}.")
        print(f"   Best value found: {report.best_so_far[-1]:.4f} (the minimum is 0.3979).")
        lengthscales = ", ".join(f"{value:.3f}" for value in report.lengthscales[0])
        print(f"   The analysis of the plugin says the fitted kernel is {report.kernels[0]},")
        print(f"   with lengthscales {lengthscales}.")

        # 3. Load it with the plugin present, and go on.
        loaded_study = Study.load({"type": "json_v1", "path": str(snapshot)})
        later = askAndTell(loaded_study, budget - save_after)
        difference = largestDifference(later, points[save_after:])
        verdict = "identical" if difference < TOLERANCE else "DIFFERENT"
        print(f"\n3. Loaded with the plugin present, the study made {len(later)} more asks.")
        print(f"   They are {verdict} to those of the study that was never stopped")
        print(f"   (largest difference {difference:.1e}).")

        # 4. Load it where the plugin is not installed: a new process, without the directory.
        done = subprocess.run(
            [sys.executable, "-I", "-c", COLLEAGUE, str(snapshot)],
            capture_output=True,
            text=True,
            check=False,
        )
        print("\n4. A colleague who has not installed the plugin loads the same file:")
        for line in (done.stdout or done.stderr).splitlines():
            print(f"   | {line}")
        if verdict != "identical" or "LOADED" in done.stdout or done.returncode != 0:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
