"""Scheduled runs of a study, for the tests of seeds and determinism (roadmap task P6-13).

A run is a fixed schedule of asks, each followed by the reports of its trials, so that two
studies that are given the same seed are asked the same questions and an answer can be compared
exactly. The module can also be run as a script, which is how a test makes a second process do
the same run: `python study_seed_runs.py <seed>` prints the run as JSON.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from typing import Any

from study_fakes import maximize, problemOf

from planexs.study.Study import Study

#: The size of each ask of a run on the default recipe of one real parameter. That recipe has
#: five design points, so the first two asks are made in the design phase (three points, then
#: two, with every trial reported in between) and the last two in the model phase.
BATCHES = (3, 2, 1, 2)

#: One entry for each trial that an ask gave, in order: the phase that chose it and its
#: parameters.
Run = list[list[tuple[str, dict[str, Any]]]]


def hill(x: float) -> float:
    """The function that the trials are observed from: a hill with its top at 0.5."""
    return -((x - 0.5) ** 2)


def observeHill(parameters: Mapping[str, Any]) -> dict[str, float]:
    """The outcome `y` of a trial of the one-parameter problem, with a small offset by the
    category when there is one, so that the categories are told apart."""
    offset = (
        {"a": 0.0, "b": 0.01, "c": -0.01}[parameters["kind"]] if "kind" in parameters else 0.0
    )
    return {"y": hill(float(parameters["x"])) + offset}


def drive(
    study: Study,
    observe: Callable[[Mapping[str, Any]], dict[str, float]] = observeHill,
    batches: tuple[int, ...] = BATCHES,
) -> Run:
    """Asks a study for each batch in turn and reports every trial before the next ask.

    Args:
        study: The study to run.
        observe: The outcomes of a parameterization.
        batches: The number of points of each ask.

    Returns:
        What each ask gave: the phase that chose each trial and its parameters. The phase is
        `""` for a policy that does not tag its trials.
    """
    run: Run = []
    for size in batches:
        trials = study.ask(size)
        run.append([(str(t.metadata.get("phase", "")), dict(t.parameters)) for t in trials])
        for trial in trials:
            study.tell(trial.id, observe(trial.parameters))
    return run


def defaultRun(seed: int, *, categorical: bool = False) -> Run:
    """The run of a study over one real parameter (and a categorical one if asked) that is
    given no policy, so the first recipe of the optimize goal, and `seed`."""
    study = Study(problemOf(categorical=categorical), maximize("y"), seed=seed)
    return drive(study)


if __name__ == "__main__":
    print(json.dumps(defaultRun(int(sys.argv[1]), categorical=True)))
