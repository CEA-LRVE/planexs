"""UC-10: warm start from existing data, then save, reload and continue (roadmap task P9-10;
specification 7, FR3, FR11, FR12; deterministic replay, 5.11, 10.11 and 3.7).

The scenario is a study as a caller gives it: a configuration (two real parameters, one
continuous outcome, an optimize goal that maximizes it, a seed) and nothing else, so it takes
the default recipe of its goal. Before the first ask, a table of prior observations (points
that were evaluated elsewhere, and what they measured) is attached to it, row by row, with
`Study.attach` (FR3). The study is then driven through the loop of specification 5.2 (ask,
evaluate, tell) on a deterministic fake evaluation. No component class is imported: everything
is selected by name and built from configuration, so the test also stands for the rule that a
use case runs from configuration plus registered components (specification 7.2).

What is checked, in the order of the card:

- **Attaching the table.** Each row is a completed trial, in the order of the table, with the
  values of the table and no phase tag; attaching uses no ask (the ask counter stays at 0, so
  the random streams of the first ask are the ones a cold study would use) and the ids of the
  suggestions continue after the table.
- **The design phase is shortened.** The default recipe designs `N` points (5 for two
  parameters) and switches to its model once `model_phase_start` trials are completed, which
  is `N`. With `k` rows attached the study asks `max(0, N - k)` design points and then the
  model: for no row, some rows, as many rows as the design and more rows than the design. The
  points of the shortened design are the first points of the full one (same seed, same ask
  indices), so it is the same design, cut short, and not another one. A failed row gives the
  model no observation and does not count. `model_phase_start` is the switching rule of the
  composed policy, and a study that writes a larger one keeps its design phase longer by the
  difference. **One part of the card does not hold, and is stated as an expected failure**
  (`TestTheOptionOfTheDesign`): the design has an option, `count_existing_observations`,
  that says whether existing observations count toward its size, and with `false` the design
  "always needs `n_points` points, whatever data exists". A study ignores it: the policy
  switches on `model_phase_start` alone, which counts the completed trials in any case. This
  is a defect of an earlier phase (P4-06 and P6-03/P6-04 each say the right thing and the two
  do not meet), reported in the roadmap note of P9-10 and not patched here (Phase 9 adds no
  library feature).
- **Save, reload, continue.** The study with its table is saved to one JSON file after `k`
  asks, loaded into a new study and continued; every later suggestion is compared with an
  uninterrupted run of the same study with the same table and seed. This reuses the replay
  test of roadmap task P8-08 (`tests/integration/test_replay_determinism.py`): that module is
  loaded by its path and its `Run` (the schedule of asks and tells, the save and the load, the
  comparison and its tolerances) drives a study that has been warm-started, instead of a cold
  one. Nothing of it is copied. The save places are the ones that matter to a warm start: right
  after the table is attached (nothing asked yet), inside the shortened design phase, just
  before the first model ask (so the loaded study fits its first model on the table and the
  design points, from an empty cache) and inside the model phase. Each is run with every trial
  told before the next ask (`lag` 0) and with a trial still pending at the save (`lag` 1).
- **The document.** It is one file; it holds the whole table (as trials, first, in order), the
  asked trials with their phases, the ask counter (which does not count the table), the seed,
  the versions of the libraries and the resolved configuration (FR11, FR12); a new Python
  process loads it and continues as the uninterrupted study does (`TestAnotherProcess`).

**Tolerances.** Those of the replay test, which are read from it and not repeated: everything
that is not the value of a parameter (the phase and components of each trial, the ids, the
size of each ask, the number of pending trials an ask saw, the state of every trial at the
end, the ask counter, the history version, the resolved configuration) is compared with no
tolerance, and the value of a parameter to `replay.TOLERANCE`, an absolute 1e-9 on parameters
that live in the unit interval. The deviation measured while writing this module is 0.0 in
every case, on Python 3.13 and on Python 3.11 (see the measurements below).

**Evidence that the test can fail.** `TestTheTestCanFail` runs the same scenarios with one
field of the saved document changed, and the suggestions must then differ from the reference's
by more than `replay.DETECTABLE`. Two fields: the ask counter put back to 0 (the control of
P8-08, which does nothing at the first place, where the counter is 0 anyway), and the observed
values of the table negated (what a load that read the table wrongly would give). The roadmap
note of P9-10 also records the deliberate bugs that were put into the library while this module
was written, and which test caught each.

What is not checked here: the replay of a constrained goal (it does not reproduce from its
seed, P9-03 finding (a)), and the goals other than optimize (nothing in save and load depends
on the goal; P8-08 finding (b)).
"""

from __future__ import annotations

import copy
import functools
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from planexs.domain.ParameterizationError import ParameterizationError
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.study.Study import Study

REPLAY_TEST = Path(__file__).parents[1] / "integration" / "test_replay_determinism.py"
EXAMPLE = Path(__file__).parents[2] / "examples" / "uc10_warm_start.py"


def loadReplay() -> ModuleType:
    """Loads the replay determinism test (P8-08) as a module, by its path, so that its schedule
    of asks and tells, its save and load and its comparison can be driven on another study.

    The module is registered in `sys.modules` while it runs, because a dataclass looks up the
    module it is defined in, and it stays there: it is loaded once, here, under a name of its
    own, so it is not the module that pytest collects.
    """
    name = "replay_determinism_of_p8_08"
    spec = importlib.util.spec_from_file_location(name, REPLAY_TEST)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


replay = loadReplay()

# ---------------------------------------------------------------------------------------------
# The scenario, and how its numbers were chosen.
#
# What the replay test fixes, and this module takes from it (so that it is one scenario and not
# two that look alike): the problem (two real parameters in [0, 1], one continuous outcome `y`
# to maximize, the default recipe), the study seed (3, the first one tried), the deterministic
# fake evaluation `replay.evaluate`, the schedule `replay.SIZES` (9 asks, one of them a batch
# of two, in the model phase), the lags, the tolerance `replay.TOLERANCE` (1e-9) and the
# control threshold `replay.DETECTABLE` (1e-4). Their reasons are in that module.
#
# What this module adds, and why:
#
# - The table has 8 rows, and a study is given the first `ROWS` of them. They are hand-written
#   points that cover the unit square with no two near each other, so that a model fitted to
#   the rows alone has something to learn from, and no row is near enough to a design point
#   to be mistaken for a duplicate. Each row's `y` is the replay evaluation of its point, so
#   the table is what earlier experiments of the same process would have measured (noise-free,
#   like the replay scenario: the comparison with an uninterrupted run needs no noise stream).
# - ROWS = 3. The default recipe designs N = 5 points (2 per parameter, not fewer than 5), so
#   three rows leave a design phase of 2 points: shorter than the full one and not empty, so
#   that "shortened by the number of rows" cannot be confused with "skipped" or "not touched".
#   The size of the design is not a choice of this test: it is read from the resolved
#   configuration, and a test checks that it is 5.
# - ROWS_FOR_THE_PHASES = 0, 2, 3, 5, 8: none (the cold control), some, the rows of the card,
#   exactly as many as the design, and more than the design (3 more). Every one of the four
#   regimes of `max(0, N - k)` is there.
# - The save places are 0 asks (just after the table is attached), 1 ask (inside the shortened
#   design), the first model ask (the last design ask is done), and two asks after it. With
#   ROWS = 3 the first model ask is ask 2 with lag 0 and ask 3 with lag 1, so each place leaves
#   at least two asks to compare in the phase that it names (`TestTheScenario` checks it).
#
# Measured on 2026-12-20 with the functions of this module (CPU, float64, locked versions:
# torch 2.14.0, botorch 0.18.1, gpytorch 1.15.2), with ROWS = 3, both lags and the four places.
# The suggestions of the model phase are not the same numbers on the two interpreters, which is
# why the figures of the controls are ranges; the replay is exact on both.
#
#                                                          Python 3.13.18    Python 3.11.18
#   after a save, from the uninterrupted run (1e-9)        0.0               0.0
#   with the ask counter lost (threshold 1e-4)             1.4e-3 to 1.0     4.4e-3 to 0.81
#   with the table negated in the document (same)          0.66 to 1.0       0.54 to 0.95
#
# The smallest value of the control with the counter lost is more than ten times the
# threshold on both interpreters, and that of the control with the table is thousands of times
# larger, so neither depends on a margin of the machine.
# ---------------------------------------------------------------------------------------------

#: The schedule, the number of asks, the seed, the tolerance and the control threshold of the
#: replay test.
SIZES: Sequence[int] = replay.SIZES
ASKS: int = replay.ASKS
STUDY_SEED: int = replay.STUDY_SEED
TOLERANCE: float = replay.TOLERANCE
DETECTABLE: float = replay.DETECTABLE

#: The points of the table of prior observations, hand-written: where earlier experiments were
#: run. A study is given the first `ROWS` of them.
PRIOR_POINTS: tuple[tuple[float, float], ...] = (
    (0.15, 0.20),
    (0.50, 0.80),
    (0.85, 0.45),
    (0.30, 0.60),
    (0.70, 0.10),
    (0.10, 0.90),
    (0.90, 0.85),
    (0.45, 0.35),
)

#: The table: one row for each prior point, with what it measured, as a lab would hand it over.
PRIOR_TABLE: tuple[dict[str, float], ...] = tuple(
    {"x1": x1, "x2": x2, **replay.evaluate({"x1": x1, "x2": x2})} for x1, x2 in PRIOR_POINTS
)

#: The rows that the studies of the save and reload tests are given: fewer than the design
#: has points, so the design phase is shortened and not skipped.
ROWS = 3

#: The numbers of rows of the study of the phases: none, some, `ROWS`, as many as the design
#: and more than the design.
ROWS_FOR_THE_PHASES = (0, 2, ROWS, 5, 8)

#: The size of the full design that the default recipe resolves to, for two parameters.
DESIGN_SIZE = 5

#: The rows of a table that failed (the experiment gave no measurement), as points: they are
#: attached with a reason and never count towards the model.
FAILED_POINTS: tuple[tuple[float, float], ...] = ((0.60, 0.30), (0.25, 0.75))

LAGS = pytest.mark.parametrize("lag", [0, 1], ids=["told-at-once", "told-one-ask-late"])

#: The places where a study is saved, by the number of asks made before the save.
PLACES = (
    "before the first ask",
    "inside the design phase",
    "just before the first model ask",
    "inside the model phase",
)
AT_PLACE = pytest.mark.parametrize("place", PLACES, ids=lambda name: name.replace(" ", "-"))

#: The places where a lost ask counter makes a difference: not the first, where it is 0.
PLACES_AFTER_AN_ASK = PLACES[1:]

#: The places before the first model ask, where some of the design phase is still to come.
PLACES_WITH_A_DESIGN_ASK_LEFT = PLACES[:2]


def attachRows(study: Study, rows: Sequence[Mapping[str, float]]) -> Study:
    """Attaches the rows of a table to a study, in order, as completed trials."""
    for row in rows:
        study.attach({"x1": row["x1"], "x2": row["x2"]}, {"y": row["y"]})
    return study


def studyConfig(policy: dict[str, Any] | None = None) -> dict[str, Any]:
    """The configuration of the scenario (that of the replay test), with a policy if given."""
    config: dict[str, Any] = copy.deepcopy(replay.CONFIG)
    if policy is not None:
        config["policy"] = copy.deepcopy(policy)
    return config


def warmStudy(rows: int, policy: dict[str, Any] | None = None) -> Study:
    """A study of the scenario with the first `rows` rows of the table attached to it."""
    return attachRows(Study.fromConfig(studyConfig(policy)), PRIOR_TABLE[:rows])


def newRun(rows: int, lag: int) -> Any:
    """The schedule of the replay test, on a study that has `rows` rows attached."""
    return replay.Run(warmStudy(rows), lag, [], [])


def firstModelAsk(rows: int, lag: int) -> int:
    """The index of the first ask of the model phase, worked out from the rules and not read
    from the library: the first ask that finds `DESIGN_SIZE` completed trials.

    The table counts from the start. Each earlier ask of the schedule completes one trial at
    once, or one ask late with a lag of one: then the trial of the previous ask is still
    pending.
    """
    if rows >= DESIGN_SIZE:
        return 0
    return DESIGN_SIZE - rows + lag


def savedAfter(place: str, lag: int) -> int:
    """How many asks are made before the save, at a place."""
    first_model = firstModelAsk(ROWS, lag)
    return {
        "before the first ask": 0,
        "inside the design phase": 1,
        "just before the first model ask": first_model,
        "inside the model phase": first_model + 2,
    }[place]


def trialRecord(trial: Trial) -> tuple[Any, ...]:
    """What a trial is, as plain data that two trials can be compared in."""
    values = dict(trial.observation.values) if trial.observation else None
    return (
        trial.id,
        trial.state,
        dict(trial.parameters),
        values,
        dict(trial.metadata),
        trial.reason,
    )


def askOneAtATime(study: Study, asks: int) -> list[str]:
    """Asks one point at a time, evaluates it and tells it at once, and returns the phase that
    made each suggestion."""
    phases = []
    for _ in range(asks):
        (trial,) = study.ask(1)
        phases.append(str(trial.metadata["phase"]))
        study.tell(trial.id, replay.evaluate(trial.parameters))
    return phases


def designPointsOf(study: Study) -> list[tuple[float, float]]:
    """The points that the design phase suggested, in order, as pairs."""
    return [
        (float(t.parameters["x1"]), float(t.parameters["x2"]))
        for t in study.trials()
        if t.metadata.get("phase") == "design"
    ]


@functools.cache
def phasesAfterTable(rows: int) -> tuple[str, ...]:
    """The phases of the asks of a study with `rows` rows attached: the design asks that are
    left and two model asks after them."""
    study = warmStudy(rows)
    return tuple(askOneAtATime(study, max(0, DESIGN_SIZE - rows) + 2))


@functools.cache
def uninterrupted(lag: int) -> Any:
    """The reference: the whole schedule on one warm study that is never saved. Cached, because
    a model-phase ask takes a moment; nothing may change it."""
    return newRun(ROWS, lag).runTo(ASKS)


def negateTable(document: dict[str, Any]) -> None:
    """Negates the observed value of every attached trial in a saved document: the one change
    that the control of the table makes."""
    for trial in document["trials"][:ROWS]:
        trial["observation"]["values"]["y"] = -trial["observation"]["values"]["y"]


def savedEditedAndLoaded(run: Any, path: Path, edit: Callable[[dict[str, Any]], None]) -> Any:
    """Saves the study of a run, changes the document with `edit`, loads it into a new study
    and hands the schedule over to that study, as `Run.savedAndLoaded` does."""
    repository = {"type": "json_v1", "path": str(path)}
    run.study.save(repository)
    document = replay.readDocument(path)
    edit(document)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return replay.Run(
        Study.load(repository), run.lag, list(run.asks), copy.deepcopy(run.waiting)
    )


@functools.cache
def resumed(lag: int, saved_after: int, control: str = "none") -> Any:
    """The run that is saved after `saved_after` asks, loaded, and continued to the end.

    Args:
        lag: How many asks late a trial is told.
        saved_after: How many asks are made before the save.
        control: `"none"` for the plain run, `"lost counter"` for a document whose ask counter
            is 0 and `"altered table"` for one whose table has its values negated.

    Returns:
        The run, whose study is the loaded one. Cached: nothing may change it.
    """
    first_part = newRun(ROWS, lag).runTo(saved_after)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "study.json"
        if control == "none":
            loaded = first_part.savedAndLoaded(path)
        elif control == "lost counter":
            loaded = first_part.savedAndLoaded(path, keep_counter=False)
        elif control == "altered table":
            loaded = savedEditedAndLoaded(first_part, path, negateTable)
        else:
            raise AssertionError(control)
    return loaded.runTo(ASKS)


def deviation(other: Any, lag: int, first: int, last: int = ASKS) -> float:
    """How far the asks of `other` from `first` up to `last` (excluded) are from those of the
    uninterrupted run with the same lag: the replay test's own comparison."""
    return float(replay.deviation(uninterrupted(lag), other, first, last))


def continuedInAnotherProcess(lag: int, saved_after: int, path: Path, hash_seed: str) -> Any:
    """Saves a warm study after `saved_after` asks, here, and lets a new Python process load
    the file and make the rest of the asks, as a campaign that is restarted would.

    The other process is the replay test run as a script (its `main`): it loads the document
    at `path`, makes the asks that remain and prints them as JSON.

    Args:
        lag: How many asks late a trial is told.
        saved_after: How many asks are made before the save.
        path: The file.
        hash_seed: `PYTHONHASHSEED` of the other process, which is never this one's.

    Returns:
        A run with the asks made here before the save and those the other process made after
        it, to be compared with `deviation`.
    """
    first_part = newRun(ROWS, lag).runTo(saved_after)
    first_part.study.save({"type": "json_v1", "path": str(path)})
    done = subprocess.run(
        [sys.executable, "-I", str(REPLAY_TEST), str(path), str(lag), str(saved_after)],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONHASHSEED": hash_seed},
    )
    assert done.returncode == 0, done.stderr
    later = [
        replay.Ask(
            ids=tuple(item["ids"]),
            phases=tuple(item["phases"]),
            metadata=tuple(item["metadata"]),
            points=tuple((a, b) for a, b in item["points"]),
            pending_seen=item["pending_seen"],
        )
        for item in json.loads(done.stdout)
    ]
    return replay.Run(first_part.study, lag, first_part.asks + later, [])


class TestTheScenario:
    """The scenario is what the module says it is, so that the comparisons below mean it."""

    def test_the_replay_test_is_the_one_that_is_reused(self) -> None:
        assert Path(replay.__file__).resolve() == REPLAY_TEST.resolve()
        assert len(SIZES) == ASKS

    def test_the_schedule_asks_one_point_at_a_time_until_the_model_phase_of_a_cold_study(
        self,
    ) -> None:
        # `firstModelAsk` counts one completed trial for each earlier ask, which holds only if
        # the first asks of the schedule are single points. If the replay test changes its
        # schedule so that this fails, the places and the expected phases are to be redone.
        assert all(size == 1 for size in SIZES[: DESIGN_SIZE + 1])

    def test_the_table_has_distinct_points_inside_the_space_and_its_values(self) -> None:
        assert len(PRIOR_TABLE) == len(set(PRIOR_POINTS)) == 8
        for row in PRIOR_TABLE:
            assert 0.0 <= row["x1"] <= 1.0 and 0.0 <= row["x2"] <= 1.0
            assert row["y"] == replay.evaluate({"x1": row["x1"], "x2": row["x2"]})["y"]
        assert len({row["y"] for row in PRIOR_TABLE}) == len(PRIOR_TABLE)

    def test_no_row_is_close_to_another(self) -> None:
        closest = min(
            ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
            for index, a in enumerate(PRIOR_POINTS)
            for b in PRIOR_POINTS[index + 1 :]
        )
        assert closest > 0.2

    def test_the_default_recipe_designs_five_points_and_switches_after_five_trials(
        self,
    ) -> None:
        policy = Study.fromConfig(studyConfig()).resolvedPolicyConfig()

        assert policy["design"]["type"] == "sobol_v1"
        assert policy["design"]["n_points"] == DESIGN_SIZE
        assert policy["model_phase_start"] == DESIGN_SIZE
        assert policy["design"]["count_existing_observations"] is True

    def test_the_table_of_the_card_is_fewer_than_the_design_and_more_than_none(self) -> None:
        assert 0 < ROWS < DESIGN_SIZE
        assert ROWS in ROWS_FOR_THE_PHASES
        assert [r for r in ROWS_FOR_THE_PHASES if r < DESIGN_SIZE] == [0, 2, ROWS]
        assert [r for r in ROWS_FOR_THE_PHASES if r >= DESIGN_SIZE] == [5, 8]

    def test_the_study_takes_the_default_recipe_since_it_is_given_no_policy(self) -> None:
        study = warmStudy(ROWS)

        assert "policy" not in replay.CONFIG
        assert study.describe()["policy"]["origin"] == "recipe"

    @LAGS
    def test_the_schedule_goes_from_the_design_to_the_model_as_the_rules_say(
        self, lag: int
    ) -> None:
        phases = [set(ask.phases) for ask in uninterrupted(lag).asks]
        first = firstModelAsk(ROWS, lag)

        assert phases == [{"design"}] * first + [{"model"}] * (ASKS - first)

    @LAGS
    @pytest.mark.parametrize("place", PLACES, ids=lambda name: name.replace(" ", "-"))
    def test_the_save_places_are_where_they_say(self, lag: int, place: str) -> None:
        saved_after = savedAfter(place, lag)
        first = firstModelAsk(ROWS, lag)
        later = {
            phase for ask in uninterrupted(lag).asks[saved_after:] for phase in ask.phases
        }

        expected = {
            "before the first ask": {"design", "model"},
            "inside the design phase": {"design", "model"},
            "just before the first model ask": {"model"},
            "inside the model phase": {"model"},
        }[place]
        assert later == expected
        assert ASKS - max(saved_after, first) >= 2  # more than one model ask is compared
        if place == "inside the design phase":
            assert 0 < saved_after < first


class TestAttachingTheTable:
    """FR3: known data goes in without being asked for."""

    def test_each_row_is_a_completed_trial_in_the_order_of_the_table(self) -> None:
        study = warmStudy(ROWS)

        trials = study.trials()

        assert [t.id for t in trials] == list(range(ROWS))
        assert [t.state for t in trials] == [TrialState.completed] * ROWS
        for trial, row in zip(trials, PRIOR_TABLE[:ROWS], strict=True):
            assert dict(trial.parameters) == {"x1": row["x1"], "x2": row["x2"]}
            assert trial.observation is not None
            assert dict(trial.observation.values) == {"y": row["y"]}

    def test_an_attached_trial_has_no_phase_because_no_policy_suggested_it(self) -> None:
        study = warmStudy(ROWS)

        assert [dict(t.metadata) for t in study.trials()] == [{}] * ROWS

    def test_attaching_uses_no_ask(self) -> None:
        study = warmStudy(ROWS)

        assert study.ask_count == 0
        assert study.history_version == ROWS

    def test_the_suggestions_take_the_ids_after_the_table(self) -> None:
        study = warmStudy(ROWS)

        trials = study.ask(2)

        assert [t.id for t in trials] == [ROWS, ROWS + 1]
        assert study.ask_count == 1

    def test_attaching_a_row_with_a_value_that_does_not_fit_is_refused_and_changes_nothing(
        self,
    ) -> None:
        study = warmStudy(ROWS)
        before = [trialRecord(t) for t in study.trials()]

        with pytest.raises(ParameterizationError, match="x1"):
            study.attach({"x1": 1.5, "x2": 0.5}, {"y": 0.0})

        assert [trialRecord(t) for t in study.trials()] == before
        assert study.history_version == ROWS


class TestTheDesignPhaseIsShortened:
    """The card: attach a table of prior observations, and check that the design phase is
    shortened. The design phase of the cold study is N asks; each completed row takes one
    away, down to none."""

    @pytest.mark.parametrize("rows", ROWS_FOR_THE_PHASES)
    def test_the_design_phase_is_the_design_size_less_the_rows_and_then_the_model(
        self, rows: int
    ) -> None:
        phases = phasesAfterTable(rows)

        design_asks = max(0, DESIGN_SIZE - rows)
        assert phases == ("design",) * design_asks + ("model",) * 2

    def test_a_cold_study_designs_the_whole_size_and_a_warm_one_less(self) -> None:
        assert phasesAfterTable(0).count("design") == DESIGN_SIZE
        assert phasesAfterTable(ROWS).count("design") == DESIGN_SIZE - ROWS
        assert phasesAfterTable(ROWS) != phasesAfterTable(0)

    def test_with_as_many_rows_as_the_design_there_is_no_design_phase(self) -> None:
        assert "design" not in phasesAfterTable(DESIGN_SIZE)
        assert "design" not in phasesAfterTable(8)

    def test_the_shortened_design_is_the_start_of_the_full_one(self) -> None:
        # The streams of a study are keyed by its seed and the index of the ask, and the table
        # uses no ask, so the points that the warm study draws are the first points that the
        # cold study draws: the design is cut short, not replaced by another.
        cold = Study.fromConfig(studyConfig())
        warm = warmStudy(ROWS)
        askOneAtATime(cold, DESIGN_SIZE)
        askOneAtATime(warm, DESIGN_SIZE - ROWS)

        full = designPointsOf(cold)
        shortened = designPointsOf(warm)

        assert len(full) == DESIGN_SIZE and len(shortened) == DESIGN_SIZE - ROWS
        assert shortened == full[: DESIGN_SIZE - ROWS]

    def test_a_row_that_failed_gives_the_model_nothing_and_does_not_count(self) -> None:
        study = warmStudy(ROWS)
        for x1, x2 in FAILED_POINTS:
            study.attach({"x1": x1, "x2": x2}, reason="the sample was lost")

        phases = askOneAtATime(study, DESIGN_SIZE - ROWS + 1)

        assert [t.state for t in study.trials()[:ROWS]] == [TrialState.completed] * ROWS
        assert [t.state for t in study.trials()[ROWS : ROWS + 2]] == [TrialState.failed] * 2
        assert phases == ["design"] * (DESIGN_SIZE - ROWS) + ["model"]

    def test_a_failed_row_is_not_suggested_again(self) -> None:
        study = warmStudy(ROWS)
        for x1, x2 in FAILED_POINTS:
            study.attach({"x1": x1, "x2": x2}, reason="the sample was lost")

        askOneAtATime(study, DESIGN_SIZE - ROWS + 1)

        asked = {
            (float(t.parameters["x1"]), float(t.parameters["x2"]))
            for t in study.trials()
            if "phase" in t.metadata
        }
        assert asked.isdisjoint(FAILED_POINTS)
        assert asked.isdisjoint(PRIOR_POINTS)

    def test_the_switching_rule_is_configuration_and_the_table_counts_towards_it(self) -> None:
        # `model_phase_start` is the number of completed trials from which the model phase
        # begins. Written larger than the design, it keeps the design phase longer by the
        # difference, and the rows still count: 3 rows, a start of 7, so 4 design asks.
        start = DESIGN_SIZE + 2
        policy = Study.fromConfig(studyConfig()).resolvedPolicyConfig()
        policy["model_phase_start"] = start
        study = warmStudy(ROWS, policy)

        phases = askOneAtATime(study, start - ROWS + 1)

        assert study.resolvedPolicyConfig()["model_phase_start"] == start
        assert phases == ["design"] * (start - ROWS) + ["model"]


class TestTheOptionOfTheDesign:
    """The design says that its option `count_existing_observations` decides whether the
    observations that exist count toward its size: with `false` it "always needs `n_points`
    points, whatever data exists". The design honours it when it is asked for its own size,
    which P4-06 tests. A study does not: the composed policy always asks for as many points as
    it is asked for and switches on `model_phase_start`, which counts the completed trials
    whatever the design says. So the option has no effect on a study that uses it (finding (a)
    of P9-10)."""

    def test_by_default_the_design_counts_the_rows(self) -> None:
        policy = Study.fromConfig(studyConfig()).resolvedPolicyConfig()

        assert policy["design"]["count_existing_observations"] is True
        assert phasesAfterTable(ROWS).count("design") == DESIGN_SIZE - ROWS

    @pytest.mark.xfail(
        strict=False,
        reason=(
            "finding (a) of P9-10: the composed policy switches on `model_phase_start`, which "
            "counts completed trials, and never reads the design's "
            "`count_existing_observations`; with false the design phase is still shortened by "
            "the table. It passes by itself once the study honours the option."
        ),
    )
    def test_a_design_that_does_not_count_the_rows_keeps_its_whole_size(self) -> None:
        policy = Study.fromConfig(studyConfig()).resolvedPolicyConfig()
        policy["design"]["count_existing_observations"] = False
        study = warmStudy(ROWS, policy)

        phases = askOneAtATime(study, DESIGN_SIZE + 1)

        assert study.resolvedPolicyConfig()["design"]["count_existing_observations"] is False
        assert phases == ["design"] * DESIGN_SIZE + ["model"]


class TestTheDocument:
    """FR11 and FR12: one file holds the study, the table included, and what is needed to
    reproduce it."""

    ASKED = 3

    @pytest.fixture
    def saved(self, tmp_path: Path) -> tuple[Study, Path, dict[str, Any]]:
        run = newRun(ROWS, 0).runTo(self.ASKED)
        path = tmp_path / "study.json"
        run.study.save({"type": "json_v1", "path": str(path)})
        return run.study, path, replay.readDocument(path)

    def test_the_study_is_saved_to_a_single_file(
        self, saved: tuple[Study, Path, dict[str, Any]], tmp_path: Path
    ) -> None:
        _, path, _ = saved

        assert [p.name for p in tmp_path.iterdir()] == [path.name]
        assert path.stat().st_size > 0

    def test_the_table_is_the_start_of_the_history_in_the_order_it_was_attached(
        self, saved: tuple[Study, Path, dict[str, Any]]
    ) -> None:
        _, _, document = saved

        trials = document["trials"]

        assert [t["id"] for t in trials] == list(range(ROWS + self.ASKED))
        for stored, row in zip(trials[:ROWS], PRIOR_TABLE[:ROWS], strict=True):
            assert stored["state"] == "completed"
            assert stored["parameters"] == {"x1": row["x1"], "x2": row["x2"]}
            assert stored["observation"]["values"] == {"y": row["y"]}
            assert stored["metadata"] == {}
        assert [t["metadata"]["phase"] for t in trials[ROWS:]] == ["design", "design", "model"]

    def test_the_ask_counter_counts_the_asks_and_not_the_table(
        self, saved: tuple[Study, Path, dict[str, Any]]
    ) -> None:
        study, _, document = saved

        assert document["ask_count"] == self.ASKED == study.ask_count
        assert document["history_version"] == study.history_version

    def test_the_seed_the_versions_and_the_resolved_configuration_are_stored(
        self, saved: tuple[Study, Path, dict[str, Any]]
    ) -> None:
        study, _, document = saved

        record = document["reproducibility"]
        assert record["seed_entropy"] == STUDY_SEED
        assert record["random_seed"] == STUDY_SEED
        assert {"planexs", "torch", "botorch", "gpytorch"} <= set(record["library_versions"])
        assert document["policy"] == study.resolvedPolicyConfig()
        assert document["policy"]["design"]["n_points"] == DESIGN_SIZE
        assert document["policy"]["model_phase_start"] == DESIGN_SIZE
        assert document["recipe_position"] == study.recipe_position

    def test_the_loaded_study_holds_the_table_and_the_asks_as_they_were(
        self, saved: tuple[Study, Path, dict[str, Any]]
    ) -> None:
        study, path, _ = saved

        loaded = Study.load({"type": "json_v1", "path": str(path)})

        assert [trialRecord(t) for t in loaded.trials()] == [
            trialRecord(t) for t in study.trials()
        ]
        assert [trialRecord(t) for t in loaded.trials()[:ROWS]] == [
            (
                index,
                TrialState.completed,
                {"x1": r["x1"], "x2": r["x2"]},
                {"y": r["y"]},
                {},
                None,
            )
            for index, r in enumerate(PRIOR_TABLE[:ROWS])
        ]
        assert loaded.ask_count == study.ask_count == self.ASKED
        assert loaded.history_version == study.history_version
        assert loaded.toConfig() == study.toConfig()
        assert loaded.seed == study.seed == STUDY_SEED

    def test_a_study_saved_before_its_first_ask_asks_what_a_new_warm_study_asks(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "study.json"
        warmStudy(ROWS).save({"type": "json_v1", "path": str(path)})

        loaded = Study.load({"type": "json_v1", "path": str(path)})
        fresh = warmStudy(ROWS)

        assert (loaded.ask_count, loaded.history_version) == (0, ROWS)
        assert [trialRecord(t) for t in loaded.ask(2)] == [
            trialRecord(t) for t in fresh.ask(2)
        ]


class TestSaveReloadAndContinue:
    """The card: save and reload mid-run, and compare with an uninterrupted run."""

    @LAGS
    @AT_PLACE
    def test_the_later_suggestions_are_those_of_the_uninterrupted_run(
        self, lag: int, place: str
    ) -> None:
        saved_after = savedAfter(place, lag)

        run = resumed(lag, saved_after)

        assert deviation(run, lag, saved_after) <= TOLERANCE

    @LAGS
    @AT_PLACE
    def test_the_whole_run_agrees_from_the_first_ask(self, lag: int, place: str) -> None:
        run = resumed(lag, savedAfter(place, lag))

        assert deviation(run, lag, 0) <= TOLERANCE

    @LAGS
    @pytest.mark.parametrize(
        "place", PLACES_WITH_A_DESIGN_ASK_LEFT, ids=lambda name: name.replace(" ", "-")
    )
    def test_the_design_asks_after_the_save_are_the_same_design_points(
        self, lag: int, place: str
    ) -> None:
        saved_after = savedAfter(place, lag)
        first_model = firstModelAsk(ROWS, lag)
        assert saved_after < first_model  # a design ask is left after this save

        run = resumed(lag, saved_after)

        assert {p for ask in run.asks[saved_after:first_model] for p in ask.phases} == {
            "design"
        }
        assert deviation(run, lag, saved_after, first_model) <= TOLERANCE

    @LAGS
    @AT_PLACE
    def test_the_model_asks_after_the_save_are_the_same_points(
        self, lag: int, place: str
    ) -> None:
        saved_after = savedAfter(place, lag)
        compared = max(saved_after, firstModelAsk(ROWS, lag))

        run = resumed(lag, saved_after)

        assert {p for ask in run.asks[compared:] for p in ask.phases} == {"model"}
        assert deviation(run, lag, compared) <= TOLERANCE

    @LAGS
    @AT_PLACE
    def test_the_loaded_study_ends_in_the_state_of_the_uninterrupted_one(
        self, lag: int, place: str
    ) -> None:
        reference = uninterrupted(lag).study

        study = resumed(lag, savedAfter(place, lag)).study

        assert study.ask_count == reference.ask_count == ASKS
        assert study.history_version == reference.history_version
        assert [t.id for t in study.trials()] == list(range(ROWS + sum(SIZES)))
        assert [t.state for t in study.trials()] == [t.state for t in reference.trials()]
        assert [dict(t.metadata) for t in study.trials()] == [
            dict(t.metadata) for t in reference.trials()
        ]
        assert study.toConfig() == reference.toConfig()
        assert study.seed == reference.seed == STUDY_SEED

    @LAGS
    @AT_PLACE
    def test_the_table_and_the_observations_are_the_same(self, lag: int, place: str) -> None:
        reference = uninterrupted(lag).study

        study = resumed(lag, savedAfter(place, lag)).study

        got = [t.observation.values["y"] for t in study.trials() if t.observation]
        want = [t.observation.values["y"] for t in reference.trials() if t.observation]
        assert len(got) == len(want) > ROWS  # with a lag, the last ask is still pending
        assert got[:ROWS] == [row["y"] for row in PRIOR_TABLE[:ROWS]]
        for a, b in zip(got, want, strict=True):
            assert abs(a - b) <= TOLERANCE

    @LAGS
    def test_a_study_that_is_loaded_at_every_step_asks_what_the_uninterrupted_one_asks(
        self, lag: int, tmp_path: Path
    ) -> None:
        # Save and load between every two asks, the first of them before any ask: the table,
        # the counter and the version come through a document ASKS + 1 times, and the surrogate
        # is fitted from an empty cache at every model ask.
        run = newRun(ROWS, lag).savedAndLoaded(tmp_path / "study.json")
        for step in range(ASKS):
            run = run.runTo(step + 1).savedAndLoaded(tmp_path / "study.json")

        assert deviation(run, lag, 0) <= TOLERANCE

    def test_a_study_that_is_saved_at_every_step_asks_what_an_unsaved_one_asks(
        self, tmp_path: Path
    ) -> None:
        # Saving must not move the study: a warm run that is saved after every ask asks what
        # one that is never saved asks.
        run = newRun(ROWS, 0)
        run.study.save({"type": "json_v1", "path": str(tmp_path / "start.json")})
        for step in range(ASKS):
            run.step()
            run.study.save({"type": "json_v1", "path": str(tmp_path / f"{step}.json")})

        assert deviation(run, 0, 0) <= TOLERANCE

    @LAGS
    def test_a_table_that_arrives_after_the_reload_is_attached_as_to_an_unsaved_study(
        self, lag: int, tmp_path: Path
    ) -> None:
        # Beyond the card: a table arrives after the study was saved and loaded. It is attached
        # to the loaded study as to one that was never saved, and the asks agree.
        def twoAsksThenTheTable(saved: bool) -> Any:
            run = replay.Run(Study.fromConfig(studyConfig()), lag, [], []).runTo(2)
            if saved:
                run = run.savedAndLoaded(tmp_path / "study.json")
            attachRows(run.study, PRIOR_TABLE[:ROWS])
            return run.runTo(ASKS)

        straight = twoAsksThenTheTable(saved=False)
        loaded = twoAsksThenTheTable(saved=True)

        assert replay.deviation(straight, loaded, 0) <= TOLERANCE
        assert loaded.study.history_version == straight.study.history_version
        assert [t.id for t in loaded.study.trials()] == [t.id for t in straight.study.trials()]


class TestAnotherProcess:
    """A campaign is usually restarted in a new process: the file is written here and loaded
    by a Python that was started afterwards, with another hash seed and none of the state of
    this one (beyond the card, which a single process satisfies)."""

    @pytest.mark.parametrize(
        "place", [PLACES[0], PLACES[3]], ids=["table-only", "model-phase"]
    )
    def test_a_new_process_continues_as_the_uninterrupted_study_does(
        self, place: str, tmp_path: Path
    ) -> None:
        lag = 1  # the study that is saved has a pending trial, which the new process tells
        saved_after = savedAfter(place, lag)

        run = continuedInAnotherProcess(lag, saved_after, tmp_path / "s.json", "7")

        assert deviation(run, lag, saved_after) <= TOLERANCE


class TestTheTestCanFail:
    """Evidence that the comparison sees what it is meant to see: one field of the document
    is changed, and the suggestions must differ from the reference's by more than
    `DETECTABLE`."""

    @LAGS
    @pytest.mark.parametrize(
        "place", PLACES_AFTER_AN_ASK, ids=lambda name: name.replace(" ", "-")
    )
    def test_a_lost_ask_counter_changes_the_suggestions(self, lag: int, place: str) -> None:
        saved_after = savedAfter(place, lag)

        lost = resumed(lag, saved_after, "lost counter")

        assert lost.study.ask_count == ASKS - saved_after  # it counted from 0 again
        assert deviation(lost, lag, saved_after) > DETECTABLE

    @LAGS
    @AT_PLACE
    def test_a_table_that_is_read_wrongly_changes_the_model_suggestions(
        self, lag: int, place: str
    ) -> None:
        saved_after = savedAfter(place, lag)
        compared = max(saved_after, firstModelAsk(ROWS, lag))

        altered = resumed(lag, saved_after, "altered table")

        assert deviation(altered, lag, compared) > DETECTABLE

    @LAGS
    def test_the_design_phase_does_not_depend_on_the_values_of_the_table(
        self, lag: int
    ) -> None:
        # The design is model-free, so a table with other values changes nothing before the
        # first model ask: the control above is about the model, and says so.
        altered = resumed(lag, savedAfter("before the first ask", lag), "altered table")

        assert deviation(altered, lag, 0, firstModelAsk(ROWS, lag)) <= TOLERANCE

    def test_the_table_is_the_one_thing_that_the_control_changes(self, tmp_path: Path) -> None:
        path = tmp_path / "study.json"
        newRun(ROWS, 0).runTo(2).study.save({"type": "json_v1", "path": str(path)})

        before = replay.readDocument(path)
        after = copy.deepcopy(before)
        negateTable(after)

        assert [t["observation"]["values"]["y"] for t in after["trials"][:ROWS]] == [
            -row["y"] for row in PRIOR_TABLE[:ROWS]
        ]
        assert after["trials"][ROWS:] == before["trials"][ROWS:]
        assert {k: v for k, v in before.items() if k != "trials"} == {
            k: v for k, v in after.items() if k != "trials"
        }

    def test_a_cold_study_is_not_a_warm_one(self) -> None:
        # The comparison cannot be satisfied by ignoring the table: the same schedule on a
        # study with no table has the whole design phase, and its model asks are other points.
        cold = newRun(0, 0).runTo(ASKS)
        warm = uninterrupted(0)

        assert [p for ask in cold.asks for p in ask.phases].count("design") == DESIGN_SIZE
        assert [p for ask in warm.asks for p in ask.phases].count(
            "design"
        ) == DESIGN_SIZE - ROWS
        first_model = firstModelAsk(ROWS, 0)
        assert cold.asks[first_model].phases == ("design",)
        assert warm.asks[first_model].phases == ("model",)
        assert cold.asks[ASKS - 1].points != warm.asks[ASKS - 1].points


class TestTheExample:
    def test_the_example_runs_from_configuration_and_prints_its_report(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        spec = importlib.util.spec_from_file_location("uc10_warm_start", EXAMPLE)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        module.main(budget=5, saved_after=2)

        report = capsys.readouterr().out
        for expected in (
            "UC-10",
            "Prior table",
            "Cold start",
            "Warm start",
            "Saved",
            "identical",
        ):
            assert expected in report
        assert "DIFFERENT" not in report
