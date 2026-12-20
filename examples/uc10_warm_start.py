"""UC-10: warm start from existing data, then save, reload and continue.

This is the tenth reference use case of the specification (section 7): a campaign that does not
start from nothing (FR3), that is kept in a single file (FR11) and that can be taken up again
from that file as if it had never stopped (FR12 and deterministic replay). A caller describes
the problem and the goal in a configuration and takes the default policy, hands over a table of
observations that earlier experiments produced, and runs the loop of section 5.2: ask for a
point, evaluate it wherever and however the caller likes, tell the study what was measured.

The function is a smooth function of two parameters in [0, 1] with several local optima, to be
maximized. The table is what a laboratory might keep as a spreadsheet: three experiments that
were already done, as comma-separated text with a header.

What the example shows:

- a table of prior observations is read with the standard `csv` module and attached to the
  study row by row with `Study.attach`, before the first ask. Attaching uses no ask: the study
  has asked for nothing, and its history already holds the three trials;
- the default recipe designs 5 points before it fits a model, and it counts the completed
  trials that it already has. The cold study spends 5 evaluations on its design; the warm study
  spends 2, and goes to the model after them. The points of those 2 are the first 2 points of
  the design of the cold study: the design is cut short, not replaced;
- the warm study is saved to one JSON file in the middle of its run, loaded into a new study,
  and continued. Every suggestion that it makes after the load is the one that the study that
  was never saved makes, which the example checks and reports;
- the file holds the seed, the versions of the libraries and the whole history, the table
  included, which is what is needed to reproduce the study.

The acceptance test of the same use case is `tests/use_cases/test_uc10_warm_start.py`, which
states the number of rows, the places where the study is saved and the tolerance, and says how
they were chosen.

Run with:
    uv run python examples/uc10_warm_start.py
"""

from __future__ import annotations

import csv
import io
import json
import math
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from planexs.core.configFiles import parseConfig
from planexs.study.Study import Study

#: The number of evaluations that each study makes after the table: the same schedule length
#: as the acceptance test, less a few asks so that the example runs in seconds.
BUDGET = 8

#: How many asks the warm study makes before it is saved.
SAVED_AFTER = 4

#: The most that a suggestion after the load may differ from the one of the study that was
#: never saved, in the units of the parameters (which live in the unit interval). The
#: acceptance test uses the same number.
TOLERANCE = 1e-9

#: What the caller writes: the problem (two real parameters, one continuous outcome), the goal
#: and a seed. There is no policy: the goal proposes one.
CONFIG_YAML = """
problem:
  search_space:
    parameters:
      - {type: range, name: x1, bounds: [0.0, 1.0]}
      - {type: range, name: x2, bounds: [0.0, 1.0]}
  outcomes:
    - {name: y, type: continuous}
goal:
  type: optimize_v1
  outcomes: {y: maximize}
seed: 3
"""

#: The table of prior observations, as a laboratory would hand it over: where three earlier
#: experiments were run and what each measured.
PRIOR_CSV = """x1,x2,y
0.15,0.20,0.732768
0.50,0.80,0.173851
0.85,0.45,-0.135490
"""


def evaluate(parameters: Mapping[str, Any]) -> dict[str, float]:
    """The experiment: a smooth function with several local optima. It gives the same answer
    to every call with the same arguments."""
    x1, x2 = float(parameters["x1"]), float(parameters["x2"])
    return {"y": math.sin(3.0 * x1) + math.cos(5.0 * x2) - (x1 - 0.6) ** 2 - (x2 - 0.4) ** 2}


def readTable(text: str) -> list[dict[str, float]]:
    """Reads the table: one dictionary of floats for each row, keyed by the header."""
    return [
        {name: float(value) for name, value in row.items()}
        for row in csv.DictReader(io.StringIO(text))
    ]


def newStudy(rows: Sequence[Mapping[str, float]] = ()) -> Study:
    """A study from the configuration, with the rows of a table attached to it, in order."""
    study = Study.fromConfig(parseConfig(CONFIG_YAML, "yaml"))
    for row in rows:
        study.attach({"x1": row["x1"], "x2": row["x2"]}, {"y": row["y"]})
    return study


def askAndTell(study: Study, asks: int) -> None:
    """The loop of specification 5.2: one point at a time, evaluated and told at once."""
    for _ in range(asks):
        (trial,) = study.ask(1)
        study.tell(trial.id, evaluate(trial.parameters))


def asked(study: Study) -> list[Any]:
    """The trials that the policy suggested, in order, not those that were attached."""
    return [trial for trial in study.trials() if "phase" in trial.metadata]


def phasesOf(study: Study) -> Counter[str]:
    """How many suggestions each phase made."""
    return Counter(str(trial.metadata["phase"]) for trial in asked(study))


def pointsOf(study: Study) -> list[tuple[float, float]]:
    """The points that the policy suggested, in order."""
    return [(float(t.parameters["x1"]), float(t.parameters["x2"])) for t in asked(study)]


def largestDifference(
    left: Sequence[tuple[float, float]], right: Sequence[tuple[float, float]]
) -> float:
    """The largest difference between two sequences of points, over every coordinate."""
    assert len(left) == len(right)
    return max(
        (
            abs(a - b)
            for p, q in zip(left, right, strict=True)
            for a, b in zip(p, q, strict=True)
        ),
        default=0.0,
    )


def main(budget: int = BUDGET, saved_after: int = SAVED_AFTER) -> None:
    """Runs the cold and the warm study, saves and reloads the warm one in the middle of its
    run, and prints a short report.

    Args:
        budget: The number of evaluations of each study, not counting the table.
        saved_after: How many asks the warm study makes before it is saved.
    """
    rows = readTable(PRIOR_CSV)
    best_prior = max(row["y"] for row in rows)

    cold = newStudy()
    askAndTell(cold, budget)
    cold_phases = phasesOf(cold)

    warm = newStudy(rows)
    attached = (warm.ask_count, warm.history_version, len(warm.trials()))
    askAndTell(warm, budget)
    warm_phases = phasesOf(warm)
    shortened = pointsOf(warm)[: warm_phases["design"]]
    full = pointsOf(cold)[: warm_phases["design"]]

    # The same study again, saved in the middle of its run, loaded, and continued.
    resumed = newStudy(rows)
    askAndTell(resumed, saved_after)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "campaign.json"
        resumed.save({"type": "json_v1", "path": str(path)})
        size = path.stat().st_size
        document = json.loads(path.read_text(encoding="utf-8"))
        resumed = Study.load({"type": "json_v1", "path": str(path)})
    askAndTell(resumed, budget - saved_after)
    difference = largestDifference(pointsOf(warm), pointsOf(resumed))
    verdict = "identical" if difference <= TOLERANCE else "DIFFERENT"

    record = document["reproducibility"]
    versions = ", ".join(
        f"{name} {record['library_versions'][name]}" for name in ("planexs", "torch")
    )
    history = document["trials"]

    print(f"UC-10: warm start, save, reload, continue ({budget} evaluations, smooth function)")
    print(
        f"Prior table: {len(rows)} rows read from CSV text (x1, x2, y), "
        f"best measured value {best_prior:.3f}"
    )
    print(
        f"Cold start: {cold_phases['design']} evaluations from the design, "
        f"{cold_phases['model']} from the model"
    )
    print(
        f"Warm start: attaching the table used {attached[0]} asks and left {attached[2]} "
        f"completed trials (history version {attached[1]}); then "
        f"{warm_phases['design']} evaluations from the design, "
        f"{warm_phases['model']} from the model"
    )
    print(
        f"  the {len(shortened)} design points of the warm start are the first "
        f"{len(full)} of the cold start's design: "
        f"{'yes' if shortened == full else 'NO'}"
    )
    print(
        f"Saved after {saved_after} asks to one file ({size} bytes), loaded into a new study "
        f"and continued for {budget - saved_after} more"
    )
    print(
        f"  the {budget} suggestions are {verdict} to those of the study that was never saved "
        f"(largest difference {difference:.1e})"
    )
    print(
        f"  the file holds seed {record['random_seed']}, {versions} and {len(history)} trials "
        f"({sum(1 for t in history if not t['metadata'])} attached from the table, "
        f"{sum(1 for t in history if t['metadata'])} suggested)"
    )


if __name__ == "__main__":
    main()
