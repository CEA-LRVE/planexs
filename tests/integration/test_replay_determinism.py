"""Replay determinism: a study that is saved, loaded and continued asks what the uninterrupted
study asks (roadmap task P8-08; specification 5.11, 10.11, 3.7; ADR-0014 decision 3).

The scenario is a study as a caller gives it: a configuration (two real parameters, one
continuous outcome, an optimize goal that maximizes it, a seed) and nothing else, so it takes
the default recipe of its goal: a design phase, then a model phase. A deterministic fake
evaluation (`evaluate`, a pure function of the parameters: no noise, no random number, no
clock) answers every ask. The same schedule of asks and tells is run twice:

- **uninterrupted**: all `ASKS` asks on one study, which is the reference;
- **resumed**: the first `saved_after` asks on a study, which is saved to a JSON file and
  loaded into a new study, and the remaining asks on that one.

Every suggestion of the asks after the save is compared with the reference's. What the test
holds fixed and what it lets vary:

- the schedule is the same (`SIZES`: one ask after another, with a batch of two at ask 6) and
  it is driven by the test's own counter, never by the study's, so a study that lost its ask
  counter is still asked the same questions;
- `lag` says how many asks late a trial is told. With 0, every trial is told before the next
  ask. With 1, a trial is still pending when the next ask is made, which is how a worker that
  evaluates while another asks looks to the study (specification 5.2, FR23), so at every save
  there is a pending trial, and after the load it is told by its id. Only completed trials
  count towards the switch to the model phase, so the phase starts at ask 5 with a lag of 0
  and at ask 6 with a lag of 1 (`firstModelAsk`);
- the save is made at three places: inside the design phase, on the last ask of the design
  phase (so that the first model ask is made by the loaded study, whose surrogate cache is
  empty and which fits again), and inside the model phase.

Beyond the card, which a single process satisfies, `TestAnotherProcess` writes the file here
and has a new Python process (another hash seed, none of this process's state) load it and
make the remaining asks, as a campaign that is restarted would.
`TestWhatTheSuggestionsDoNotDependOn` sets the global random states of `random`, numpy and
torch differently for the reference and the replay, and repeats one replay through the
in-memory repository.

**Tolerances.** The comparison has two kinds of fields. Everything that is not the value of a
parameter (the phase and the components that made each trial, the ids, the number of
suggestions of an ask, the number of pending trials the ask saw, the state of every trial at
the end, the ask counter, the version of the history, the resolved configuration) must be
equal, with no tolerance. The value of a parameter must agree to `TOLERANCE`, an absolute 1e-9
on parameters that live in the unit interval. The two runs are made in one process, on one
machine, with one set of libraries, which is the case that specification 5.11 promises, and
there the points are equal to the last bit: the deviation measured while writing this test is
0.0 in every case. `TOLERANCE` is not zero only so that a reduction that another build of BLAS
orders differently cannot fail the test for a difference in the last digit; it is far under
`DETECTABLE`, the deviation that the tests below demand of a stream drawn from another
place, so it cannot hide one.

**Evidence that the test can fail.** `TestTheTestCanFail` runs the same scenarios on a loaded
study whose ask counter is put back to 0 in the document, which is what a load that did not
restore `ask_count` would give. The suggestions must then differ from the reference by more
than `DETECTABLE` in each save place, with each lag.

Measured (torch 2.14.0, botorch 0.18.1, two CPUs), with the counter kept the deviation is 0.0
in every case on Python 3.13 and on Python 3.11. With the counter lost, every design ask after
the load is 0.32 to 0.87 away on both, and the largest deviation after the load is 0.32 to
0.87 in all cases but the two of the model phase (saved at ask 6 with no lag, at ask 7 with a
lag): there it is 0.44 and 0.58 on 3.13 and only 0.021 and 0.0094 on 3.11, where the optimizer
finds nearly the same point whatever its random stream. A model ask taken alone can be as close
as 2.1e-3 to the reference, so the model phase is judged by the largest deviation over the asks
after the load and not by each ask. Those figures are why `DETECTABLE` is 1e-4 and not the 1e-2
that a first draft took from the 3.13 figures alone (a guess that the 3.11 run refuted): it is
five orders of magnitude over `TOLERANCE` and about 90 times under the smallest figure above.
The comparison that decides whether a run agrees uses `TOLERANCE` and was not changed.

The roadmap note of P8-08 also records the run of this module with the line of `Study.load`
that restores the counter removed.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import json
import math
import os
import random
import subprocess
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from planexs.domain.TrialState import TrialState
from planexs.persistence.MemoryRepository import MemoryRepository
from planexs.persistence.MemoryRepositoryConfig import MemoryRepositoryConfig
from planexs.study.Study import Study

# ---------------------------------------------------------------------------------------------
# The scenario, and how its numbers were chosen.
#
# - The problem has two parameters, so that the default recipe has its usual shape (a design of
#   5 points: 2 for each parameter, at least 5) and a model phase whose choice depends on the
#   random streams of the ask. A one-parameter hill does not: its optimum is the same point for
#   any stream, and a lost counter would hardly show.
# - SIZES has 9 asks. The first six have one point, so that five trials are completed after
#   ask 4 (the default `model_phase_start`). Ask 6 is a batch of two, so that the model phase
#   is also checked on a batch. With a lag of 0 the model asks are 5 to 8, with a lag of 1 they
#   are 6 to 8.
# - The evaluation is smooth and has several local optima, so that the acquisition has more
#   than one place to go. It was fixed before any measurement and was not adjusted afterwards.
# - STUDY_SEED = 3 is the first seed that was tried: no seed was chosen for its result.
# ---------------------------------------------------------------------------------------------

#: The number of points of each ask, in order.
SIZES = (1, 1, 1, 1, 1, 1, 2, 1, 1)

#: The number of asks, which is also the number of steps of the schedule.
ASKS = len(SIZES)

#: The seed of the study.
STUDY_SEED = 3

#: This file, which a second process runs to load a saved study (see `main`).
THIS_FILE = Path(__file__).resolve()

#: The largest accepted difference between two values of one parameter. Absolute, on a unit
#: interval: see the docstring of the module.
TOLERANCE = 1e-9

#: Two states of the global random generators, unlike each other and unlike the state that a
#: process starts with.
REFERENCE_STATE = 1001
REPLAY_STATE = 2002

#: The smallest difference that the scenarios must show when the ask counter is lost: 1e-4,
#: five orders of magnitude above `TOLERANCE` and about 90 times under the smallest figure
#: measured on either Python version (see the docstring of the module).
DETECTABLE = 1e-4

CONFIG: dict[str, Any] = {
    "problem": {
        "search_space": {
            "parameters": [
                {"type": "range", "name": "x1", "bounds": [0.0, 1.0]},
                {"type": "range", "name": "x2", "bounds": [0.0, 1.0]},
            ],
        },
        "outcomes": [{"name": "y", "type": "continuous"}],
    },
    "goal": {"type": "optimize_v1", "outcomes": {"y": "maximize"}},
    "seed": STUDY_SEED,
}


def evaluate(parameters: Mapping[str, Any]) -> dict[str, float]:
    """The fake evaluation: a smooth function of the two parameters with several local
    optima, which gives the same answer to every call with the same arguments."""
    x1, x2 = float(parameters["x1"]), float(parameters["x2"])
    value = math.sin(3.0 * x1) + math.cos(5.0 * x2) - (x1 - 0.6) ** 2 - (x2 - 0.4) ** 2
    return {"y": value}


@contextlib.contextmanager
def globalRandomState(seed: int) -> Iterator[None]:
    """Seeds the global generators of `random`, numpy and torch for the duration, and puts
    their states back after.
    """
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])


def firstModelAsk(lag: int) -> int:
    """The index of the first ask of the model phase: the one that finds five completed
    trials. With a lag the trial of the previous ask is still pending, so it comes later."""
    return 5 + lag


def savePlaces(lag: int) -> dict[str, tuple[int, set[str]]]:
    """The save places: the name, how many asks are made before the save, and the phases of
    the asks that come after it (which a test checks, so that a name cannot lie)."""
    first = firstModelAsk(lag)
    return {
        "inside the design phase": (2, {"design", "model"}),
        "on the last ask of the design phase": (first - 1, {"design", "model"}),
        "inside the model phase": (first + 1, {"model"}),
    }


@dataclass(frozen=True)
class Ask:
    """What one ask gave, in a form that two runs can be compared in."""

    ids: tuple[int, ...]
    phases: tuple[str, ...]
    metadata: tuple[dict[str, Any], ...]
    points: tuple[tuple[float, float], ...]
    pending_seen: int


@dataclass
class Run:
    """A study driven through the schedule, and what it was asked.

    The run keeps its own step counter and its own list of the trials that wait to be told, so
    that it can be handed from the study that was saved to the study that was loaded.

    Attributes:
        study: The study that is driven now.
        lag: How many asks late a trial is told.
        asks: What each ask gave, in the order of the schedule.
        waiting: The ids that are still to be told, one list for each ask that has some.
    """

    study: Study
    lag: int
    asks: list[Ask]
    waiting: list[list[int]]

    @classmethod
    def start(cls, lag: int) -> Run:
        """A new study from the configuration, at the first step of the schedule."""
        return cls(Study.fromConfig(copy.deepcopy(CONFIG)), lag, [], [])

    def step(self) -> None:
        """Makes the next ask of the schedule and then tells what is due.

        The ask comes first, so that with a lag of one the trials of the previous ask are
        still pending when the study is asked, and they are told after it.
        """
        size = SIZES[len(self.asks)]
        pending_seen = sum(1 for t in self.study.trials() if t.state is TrialState.pending)
        trials = self.study.ask(size)
        self.asks.append(
            Ask(
                ids=tuple(t.id for t in trials),
                phases=tuple(str(t.metadata.get("phase", "")) for t in trials),
                metadata=tuple(dict(t.metadata) for t in trials),
                points=tuple(
                    (float(t.parameters["x1"]), float(t.parameters["x2"])) for t in trials
                ),
                pending_seen=pending_seen,
            )
        )
        self.waiting.append([t.id for t in trials])
        while len(self.waiting) > self.lag:
            for trial_id in self.waiting.pop(0):
                self.study.tell(trial_id, evaluate(self.study.trials()[trial_id].parameters))

    def runTo(self, step: int) -> Run:
        """Makes asks until `step` of them have been made."""
        while len(self.asks) < step:
            self.step()
        return self

    def savedAndLoaded(self, path: Path, *, keep_counter: bool = True) -> Run:
        """Saves the study to a JSON file, loads it into a new study and hands the schedule
        over to that study.

        Args:
            path: The file.
            keep_counter: When false, the `ask_count` of the document is set to 0 before the
                load: what a load that did not restore the counter would give.

        Returns:
            A run on the loaded study that goes on from this run's next step. The old study
            is not used again.
        """
        repository = {"type": "json_v1", "path": str(path)}
        self.study.save(repository)
        if not keep_counter:
            loseAskCounter(path)
        return Run(
            Study.load(repository), self.lag, list(self.asks), copy.deepcopy(self.waiting)
        )


def readDocument(path: Path) -> dict[str, Any]:
    """The saved document, as plain data."""
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def loseAskCounter(path: Path) -> None:
    """Puts the `ask_count` of a saved document back to 0, the one field that is changed."""
    document = readDocument(path)
    document["ask_count"] = 0
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


@functools.cache
def uninterrupted(lag: int) -> Run:
    """The reference: every ask of the schedule on one study that is never saved. Cached,
    because a model-phase ask takes seconds; nothing may change it."""
    return Run.start(lag).runTo(ASKS)


def resumed(lag: int, saved_after: int, path: Path, *, keep_counter: bool = True) -> Run:
    """The run that is saved after `saved_after` asks, loaded, and continued to the end."""
    first_part = Run.start(lag).runTo(saved_after)
    return first_part.savedAndLoaded(path, keep_counter=keep_counter).runTo(ASKS)


def deviation(reference: Run, other: Run, first: int, last: int = ASKS) -> float:
    """How far the asks of `other`, from the ask `first` up to the ask `last` (excluded), are
    from the reference's.

    Everything but the value of a parameter must be equal, and a difference in it is an
    `AssertionError` that says where. The value of a parameter is compared by its largest
    absolute difference, which is returned.

    Args:
        reference: The uninterrupted run.
        other: The run to compare.
        first: The index of the first ask to compare.
        last: The index after the last ask to compare.

    Returns:
        The largest absolute difference between two values of a parameter, over the asks
        compared. 0.0 if they are equal.
    """
    assert len(other.asks) == len(reference.asks) == ASKS
    worst = 0.0
    for index in range(first, last):
        expected, got = reference.asks[index], other.asks[index]
        for field in ("ids", "phases", "metadata", "pending_seen"):
            assert getattr(got, field) == getattr(expected, field), f"ask {index}: {field}"
        for left, right in zip(expected.points, got.points, strict=True):
            worst = max(worst, *(abs(a - b) for a, b in zip(left, right, strict=True)))
    return worst


def continuedInAnotherProcess(
    reference: Run, saved_after: int, path: Path, hash_seed: str
) -> Run:
    """Saves a study after `saved_after` asks, here, and lets a new Python process load the
    file and make the rest of the asks (`main`), as a campaign that is restarted would.

    Args:
        reference: The uninterrupted run, whose first asks stand for the ones made here.
        saved_after: How many asks are made before the save.
        path: The file.
        hash_seed: `PYTHONHASHSEED` of the other process, which is never this one's, so that
            nothing may depend on the order of a set or a dictionary of strings.

    Returns:
        A run with the asks of the reference before the save and the ones the other process
        made after it, to be compared with `deviation`.
    """
    Run.start(reference.lag).runTo(saved_after).study.save(
        {"type": "json_v1", "path": str(path)}
    )
    done = subprocess.run(
        [
            sys.executable,
            "-I",
            str(THIS_FILE),
            str(path),
            str(reference.lag),
            str(saved_after),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONHASHSEED": hash_seed},
    )
    assert done.returncode == 0, done.stderr
    later = [
        Ask(
            ids=tuple(item["ids"]),
            phases=tuple(item["phases"]),
            metadata=tuple(item["metadata"]),
            points=tuple((a, b) for a, b in item["points"]),
            pending_seen=item["pending_seen"],
        )
        for item in json.loads(done.stdout)
    ]
    return Run(reference.study, reference.lag, reference.asks[:saved_after] + later, [])


def main(arguments: list[str]) -> None:
    """What the second process does: loads the document at `arguments[0]`, makes the asks of
    the schedule that remain (the lag is `arguments[1]`, the asks made before the save are
    `arguments[2]`) and prints what it asked, as JSON."""
    path, lag, saved_after = Path(arguments[0]), int(arguments[1]), int(arguments[2])
    study = Study.load({"type": "json_v1", "path": str(path)})
    pending = [t.id for t in study.trials() if t.state is TrialState.pending]
    before = Ask(ids=(), phases=(), metadata=(), points=(), pending_seen=0)
    run = Run(study, lag, [before] * saved_after, [pending] if pending else [])
    run.runTo(ASKS)
    print(json.dumps([dataclasses.asdict(ask) for ask in run.asks[saved_after:]]))


LAGS = pytest.mark.parametrize("lag", [0, 1], ids=["told-at-once", "told-one-ask-late"])
PLACES = pytest.mark.parametrize(
    "place", list(savePlaces(0)), ids=lambda name: name.replace(" ", "-")
)


class TestTheScenario:
    """The scenario is what the module says it is, so that the comparisons below mean it."""

    @LAGS
    def test_the_design_phase_and_then_the_model_phase_are_asked(self, lag: int) -> None:
        phases = [set(ask.phases) for ask in uninterrupted(lag).asks]
        first = firstModelAsk(lag)

        assert phases == [{"design"}] * first + [{"model"}] * (ASKS - first)

    @LAGS
    def test_the_sizes_of_the_asks_are_the_schedule(self, lag: int) -> None:
        assert [len(ask.ids) for ask in uninterrupted(lag).asks] == list(SIZES)

    def test_with_a_lag_the_study_is_asked_while_a_trial_is_pending(self) -> None:
        assert [ask.pending_seen for ask in uninterrupted(0).asks] == [0] * ASKS
        seen = [ask.pending_seen for ask in uninterrupted(1).asks]
        assert seen == [0] + [SIZES[index - 1] for index in range(1, ASKS)]

    @LAGS
    def test_the_points_are_all_different(self, lag: int) -> None:
        points = [p for ask in uninterrupted(lag).asks for p in ask.points]
        assert len(set(points)) == len(points) == sum(SIZES)

    def test_the_evaluation_is_deterministic(self) -> None:
        assert evaluate({"x1": 0.25, "x2": 0.75}) == evaluate({"x1": 0.25, "x2": 0.75})

    @LAGS
    @PLACES
    def test_the_save_places_are_where_they_say(self, lag: int, place: str) -> None:
        saved_after, phases = savePlaces(lag)[place]
        later = {
            phase for ask in uninterrupted(lag).asks[saved_after:] for phase in ask.phases
        }
        assert later == phases
        assert saved_after < ASKS


class TestSaveLoadAndContinue:
    """The card: save at step k, load, continue, and compare every later suggestion with the
    uninterrupted run that has the same seed."""

    @LAGS
    @PLACES
    def test_the_later_suggestions_are_those_of_the_uninterrupted_run(
        self, lag: int, place: str, tmp_path: Path
    ) -> None:
        saved_after, _ = savePlaces(lag)[place]

        run = resumed(lag, saved_after, tmp_path / "study.json")

        assert deviation(uninterrupted(lag), run, saved_after) <= TOLERANCE

    @LAGS
    def test_the_design_phase_suggestions_after_a_save_are_the_same(
        self, lag: int, tmp_path: Path
    ) -> None:
        saved_after, _ = savePlaces(lag)["inside the design phase"]
        first_model = firstModelAsk(lag)

        run = resumed(lag, saved_after, tmp_path / "study.json")

        assert first_model - saved_after >= 2  # more than one design ask is compared
        assert {p for ask in run.asks[saved_after:first_model] for p in ask.phases} == {
            "design"
        }
        assert deviation(uninterrupted(lag), run, saved_after, first_model) <= TOLERANCE

    @LAGS
    @PLACES
    def test_the_model_phase_suggestions_after_a_save_are_the_same(
        self, lag: int, place: str, tmp_path: Path
    ) -> None:
        saved_after, _ = savePlaces(lag)[place]
        first_model = firstModelAsk(lag)
        compared = max(saved_after, first_model)

        run = resumed(lag, saved_after, tmp_path / "study.json")

        assert ASKS - compared >= 2  # more than one model ask is compared
        assert {p for ask in run.asks[compared:] for p in ask.phases} == {"model"}
        assert deviation(uninterrupted(lag), run, compared) <= TOLERANCE

    @LAGS
    @PLACES
    def test_the_whole_run_agrees_from_the_first_ask(
        self, lag: int, place: str, tmp_path: Path
    ) -> None:
        saved_after, _ = savePlaces(lag)[place]

        run = resumed(lag, saved_after, tmp_path / "study.json")

        assert deviation(uninterrupted(lag), run, 0) <= TOLERANCE

    @LAGS
    @PLACES
    def test_the_loaded_study_ends_in_the_state_of_the_uninterrupted_one(
        self, lag: int, place: str, tmp_path: Path
    ) -> None:
        saved_after, _ = savePlaces(lag)[place]
        reference = uninterrupted(lag).study

        study = resumed(lag, saved_after, tmp_path / "study.json").study

        assert study.ask_count == reference.ask_count == ASKS
        assert study.history_version == reference.history_version
        assert [t.id for t in study.trials()] == [t.id for t in reference.trials()]
        assert [t.state for t in study.trials()] == [t.state for t in reference.trials()]
        assert study.toConfig() == reference.toConfig()
        assert study.seed == reference.seed == STUDY_SEED

    @LAGS
    @PLACES
    def test_the_observations_are_the_same(self, lag: int, place: str, tmp_path: Path) -> None:
        saved_after, _ = savePlaces(lag)[place]
        reference = uninterrupted(lag).study

        study = resumed(lag, saved_after, tmp_path / "study.json").study

        told = [t.observation.values["y"] for t in study.trials() if t.observation]
        expected = [t.observation.values["y"] for t in reference.trials() if t.observation]
        assert len(told) == len(expected) > 0
        for got, want in zip(told, expected, strict=True):
            assert abs(got - want) <= TOLERANCE

    def test_a_study_that_is_saved_at_every_step_asks_what_an_unsaved_one_asks(
        self, tmp_path: Path
    ) -> None:
        # Saving must not move the study: a run that is saved after every ask asks what a run
        # that is never saved asks.
        run = Run.start(0)
        for step in range(ASKS):
            run.step()
            run.study.save({"type": "json_v1", "path": str(tmp_path / f"{step}.json")})

        assert deviation(uninterrupted(0), run, 0) <= TOLERANCE

    @LAGS
    def test_a_study_that_is_loaded_at_every_step_asks_what_the_uninterrupted_one_asks(
        self, lag: int, tmp_path: Path
    ) -> None:
        # Save and load between every two asks: the counter, the history and the version
        # come through a document ASKS times, and the surrogate is fitted from an empty cache
        # at every model ask.
        run = Run.start(lag)
        for step in range(ASKS):
            run = run.runTo(step + 1).savedAndLoaded(tmp_path / "study.json")

        assert deviation(uninterrupted(lag), run, 0) <= TOLERANCE


class TestAnotherProcess:
    """A campaign is usually restarted in a new process: the file is written here and loaded
    by a Python that was started afterwards, with another hash seed and none of the state of
    this one (beyond the card, which a single process satisfies)."""

    @PLACES
    def test_a_new_process_continues_as_the_uninterrupted_study_does(
        self, place: str, tmp_path: Path
    ) -> None:
        lag = 1  # the study that is saved has a pending trial, which the new process tells
        saved_after, _ = savePlaces(lag)[place]

        run = continuedInAnotherProcess(
            uninterrupted(lag), saved_after, tmp_path / "s.json", "7"
        )

        assert deviation(uninterrupted(lag), run, saved_after) <= TOLERANCE


class TestWhatTheSuggestionsDoNotDependOn:
    """Two things that the comparisons above leave to chance, set on purpose: the state of the
    global random generators, which no component reads (specification 3.7), and the medium
    that the study is saved to (specification 5.11).
    """

    @LAGS
    def test_the_global_random_state_changes_no_suggestion(
        self, lag: int, tmp_path: Path
    ) -> None:
        saved_after, _ = savePlaces(lag)["inside the design phase"]

        with globalRandomState(REFERENCE_STATE):
            reference = Run.start(lag).runTo(ASKS)
        with globalRandomState(REPLAY_STATE):
            run = resumed(lag, saved_after, tmp_path / "study.json")

        # From the first ask: the part before the save was made from another state too.
        assert deviation(reference, run, 0) <= TOLERANCE

    @LAGS
    def test_a_save_to_memory_asks_what_the_uninterrupted_run_asks(self, lag: int) -> None:
        saved_after, _ = savePlaces(lag)["inside the design phase"]
        first = Run.start(lag).runTo(saved_after)
        repository = MemoryRepository(MemoryRepositoryConfig())

        first.study.save(repository)
        second = Run(
            Study.load(repository), lag, list(first.asks), copy.deepcopy(first.waiting)
        ).runTo(ASKS)

        assert deviation(uninterrupted(lag), second, saved_after) <= TOLERANCE


class TestTheTestCanFail:
    """The card: the test fails when the ask counter is not restored.

    The loaded study here gets a document whose `ask_count` is 0, which is what a load that
    left the counter alone would give. The same comparison then finds a difference of more
    than `DETECTABLE` in each of the places where the study can be saved, with each lag.
    """

    @LAGS
    @PLACES
    def test_a_lost_ask_counter_changes_the_suggestions(
        self, lag: int, place: str, tmp_path: Path
    ) -> None:
        saved_after, _ = savePlaces(lag)[place]

        lost = resumed(lag, saved_after, tmp_path / "study.json", keep_counter=False)

        assert lost.study.ask_count == ASKS - saved_after  # it counted from 0 again
        assert deviation(uninterrupted(lag), lost, saved_after) > DETECTABLE

    @LAGS
    def test_the_design_phase_alone_shows_it(self, lag: int, tmp_path: Path) -> None:
        saved_after, _ = savePlaces(lag)["inside the design phase"]
        first_model = firstModelAsk(lag)

        lost = resumed(lag, saved_after, tmp_path / "study.json", keep_counter=False)

        # The design asks that follow the load are drawn from the streams of ask 0, 1, ...
        # instead of those of ask 2, 3, ...
        deviations = [
            deviation(uninterrupted(lag), lost, index, index + 1)
            for index in range(saved_after, first_model)
        ]
        assert all(value > DETECTABLE for value in deviations), deviations

    @LAGS
    def test_the_model_phase_alone_shows_it(self, lag: int, tmp_path: Path) -> None:
        saved_after, _ = savePlaces(lag)["inside the model phase"]

        lost = resumed(lag, saved_after, tmp_path / "study.json", keep_counter=False)

        assert deviation(uninterrupted(lag), lost, saved_after) > DETECTABLE

    def test_the_counter_is_the_one_field_that_the_control_changes(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "study.json"
        Run.start(0).runTo(3).study.save({"type": "json_v1", "path": str(path)})

        before = readDocument(path)
        loseAskCounter(path)
        after = readDocument(path)

        assert before["ask_count"] == 3
        assert after["ask_count"] == 0
        assert {k: v for k, v in before.items() if k != "ask_count"} == {
            k: v for k, v in after.items() if k != "ask_count"
        }


if __name__ == "__main__":
    main(sys.argv[1:])
