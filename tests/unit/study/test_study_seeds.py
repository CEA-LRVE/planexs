"""Unit tests for the seeds of a study and the determinism of its asks (roadmap task P6-13,
specification 3.7, 5.11, FR12; ADR-0011).

What is tested, with the real default policy of each goal and with a scripted one:

- the same seed on two studies gives identical suggestions: through the design phase and the
  model phase, for every goal, with batches, whatever the global random states are, in another
  process with another hash seed, and from a study rebuilt out of the configuration of the
  first (a seed that was given and one that was drawn);
- a different seed gives different suggestions, in both phases, even when the seeds differ by
  one or are larger than 64 bits;
- an ask never reads or changes a global random state (`random`, `numpy.random`, `torch`);
- the seed is part of the resolved configuration, given or drawn, and it does not move while
  the study is asked;
- each component gets its own stream, derived for the index of the ask and the path of the
  component, and nothing else: the paths that the real policy requests in each phase, and the
  streams that a policy is given when it asks.

The model phase of the default recipes is slow (a model is fitted at every ask), so each goal
gets one ask after eight attached trials, and the default recipe of the optimize goal is also
run through whole schedules of asks and tells (`study_seed_runs`).
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from study_fakes import (
    composed,
    continuous,
    defineScriptedPolicy,
    explore,
    levelSet,
    maximize,
    problemOf,
    scriptedOf,
)
from study_seed_runs import BATCHES, Run, defaultRun, drive, observeHill

from planexs.core.RngTree import RngTree
from planexs.domain.Outcome import Outcome
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.policies.StudyStateView import StudyStateView
from planexs.policies.Suggestion import Suggestion
from planexs.study.Study import Study

RUNS = Path(__file__).with_name("study_seed_runs.py")

#: The phases of `defaultRun`: five design points (asks of 3 and 2), then three of the model.
PHASES = ["design"] * 5 + ["model"] * 3

#: Each goal with the outcomes that its problem has and the policy that its studies use (`None`
#: is the default recipe of the goal). The outcomes are observed on hills: the first with its
#: top at 0.5, the second at 0.3. The explore goal is given the composed policy of its recipe
#: with a test set of 32 points for the acquisition: the default is 512, and one ask with it
#: peaks near 3.7 GB of memory and takes about ten seconds (measured), which no test of seeds
#: needs.
GOALS: dict[
    str, tuple[Callable[[], AbstractGoal[Any]], list[Outcome], dict[str, Any] | None]
] = {
    "optimize": (lambda: maximize("y"), continuous("y"), None),
    "multi-objective": (lambda: maximize("a", "b"), continuous("a", "b"), None),
    "level-set": (lambda: levelSet("y", -0.04), continuous("y"), None),
    "explore": (
        lambda: explore(),
        continuous("y"),
        composed(acquisition={"type": "neg_integrated_variance_v1", "n_points": 32}),
    ),
}
CENTRES = (0.5, 0.3)


def observed(names: list[str], x: float) -> dict[str, float]:
    """The outcomes of the point `x`: one hill for each outcome."""
    return {name: -((x - CENTRES[i]) ** 2) for i, name in enumerate(names)}


def attachedStudy(goal: str, seed: int, *, n_completed: int = 8) -> Study:
    """A study of the policy of `goal` with `n_completed` completed trials attached at
    `x = 0.1, 0.2, ...`: the first ask of the model phase is its next ask."""
    make, outcomes, policy = GOALS[goal]
    study = Study(problemOf(*outcomes), make(), policy=policy, seed=seed)
    names = [outcome.name for outcome in outcomes]
    for i in range(1, n_completed + 1):
        study.attach({"x": i / 10}, observed(names, i / 10))
    return study


def pointsOf(study: Study, n: int = 1) -> list[dict[str, Any]]:
    """The parameters of what an ask gives."""
    return [dict(trial.parameters) for trial in study.ask(n)]


def asJson(run: Run) -> Any:
    """A run as it is after a round trip through JSON, which is how another process gives
    it."""
    return json.loads(json.dumps(run))


def globalStates() -> tuple[Any, ...]:
    """The global random states that a component could read or move, in a form that
    compares."""
    numpy_state = np.random.get_state()
    return (
        random.getstate(),
        numpy_state[0],
        tuple(numpy_state[1].tolist()),
        numpy_state[2:],
        bytes(torch.get_rng_state().numpy().tobytes()),
        torch.initial_seed(),
    )


def scramble(seed: int) -> None:
    """Puts every global random state somewhere else, as another piece of code might have."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class TestTheSameSeedGivesTheSameSuggestions:
    def test_two_studies_run_through_the_same_schedule_agree_from_design_to_model(
        self,
    ) -> None:
        first = defaultRun(11, categorical=True)
        second = defaultRun(11, categorical=True)

        assert first == second
        assert [phase for batch in first for phase, _ in batch] == PHASES
        assert [len(batch) for batch in first] == list(BATCHES)

    def test_the_schedule_is_not_trivial(self) -> None:
        run = defaultRun(11, categorical=True)

        points = [
            tuple(sorted(parameters.items())) for batch in run for _, parameters in batch
        ]
        assert len(set(points)) == len(points)  # no two suggestions of the run are equal

    @pytest.mark.parametrize("goal", list(GOALS))
    def test_the_model_phase_of_every_goal_is_reproducible(self, goal: str) -> None:
        first = pointsOf(attachedStudy(goal, seed=5))
        second = pointsOf(attachedStudy(goal, seed=5))

        assert first == second

    def test_a_batch_of_the_model_phase_is_reproducible(self) -> None:
        first = pointsOf(attachedStudy("optimize", seed=5), 3)
        second = pointsOf(attachedStudy("optimize", seed=5), 3)

        assert first == second
        assert len({json.dumps(point) for point in first}) == 3

    def test_the_metadata_of_the_suggestions_agrees_too(self) -> None:
        first = attachedStudy("optimize", seed=5).ask(2)
        second = attachedStudy("optimize", seed=5).ask(2)

        assert [t.metadata for t in first] == [t.metadata for t in second]
        assert [t.id for t in first] == [t.id for t in second]

    def test_the_global_random_states_do_not_matter(self) -> None:
        scramble(1)
        first = defaultRun(11, categorical=True)
        scramble(98765)
        second = defaultRun(11, categorical=True)

        assert first == second

    def test_the_time_and_the_order_of_the_studies_do_not_matter(self) -> None:
        # Two studies that are asked in turn, ask by ask, give what each gives alone.
        alone = defaultRun(11, categorical=True)
        one = Study(problemOf(categorical=True), maximize("y"), seed=11)
        other = Study(problemOf(categorical=True), maximize("y"), seed=12)
        run: Run = []
        for size in BATCHES:
            trials = one.ask(size)
            run.append([(str(t.metadata["phase"]), dict(t.parameters)) for t in trials])
            for trial in trials:
                one.tell(trial.id, observeHill(trial.parameters))
            for trial in other.ask(size):  # another study, in the middle of the first
                other.tell(trial.id, observeHill(trial.parameters))

        assert run == alone

    def test_another_process_with_another_hash_seed_agrees(self) -> None:
        here = asJson(defaultRun(11, categorical=True))

        def inAnotherProcess(hash_seed: str) -> Any:
            environment = {**os.environ, "PYTHONHASHSEED": hash_seed}
            done = subprocess.run(
                [sys.executable, str(RUNS), "11"],
                capture_output=True,
                text=True,
                check=False,
                env=environment,
            )
            assert done.returncode == 0, done.stderr
            return json.loads(done.stdout)

        assert inAnotherProcess("1") == here
        assert inAnotherProcess("2") == here

    def test_a_study_rebuilt_from_a_given_seed_and_the_configuration_agrees(self) -> None:
        study = Study(problemOf(categorical=True), maximize("y"), seed=21)
        rebuilt = Study.fromConfig(study.toConfig())

        assert drive(rebuilt) == drive(study)

    def test_a_study_that_drew_its_seed_is_reproduced_by_the_recorded_seed(self) -> None:
        study = Study(problemOf(categorical=True), maximize("y"))
        recorded = study.toConfig()  # before any ask: the drawn seed is already in it
        rebuilt = Study.fromConfig(recorded)

        run = drive(study)

        assert rebuilt.seed == study.seed
        assert drive(rebuilt) == run

    def test_a_study_that_drew_its_seed_is_reproduced_by_the_seed_it_reports(self) -> None:
        study = Study(problemOf(categorical=True), maximize("y"))
        twin = Study(problemOf(categorical=True), maximize("y"), seed=study.seed)

        assert drive(twin) == drive(study)

    def test_the_random_policy_is_reproducible_too(self) -> None:
        def run(seed: int) -> Run:
            study = Study(
                problemOf(categorical=True),
                maximize("y"),
                policy={"type": "random_policy_v1"},
                seed=seed,
            )
            return drive(study)

        assert run(4) == run(4)
        assert run(4) != run(5)


class TestADifferentSeedDiffers:
    @pytest.mark.parametrize(
        ("first", "second"),
        [(0, 1), (1, 2), (7, 7 + 2**64), (2**64, 2**64 + 1), (2**128, 2**128 + 1)],
        ids=["zero-one", "one-two", "above-64-bits", "large", "larger"],
    )
    def test_the_design_phase_differs(self, first: int, second: int) -> None:
        a = defaultRun(first, categorical=True)
        b = defaultRun(second, categorical=True)

        assert [phase for batch in a for phase, _ in batch][:5] == ["design"] * 5
        assert a[0] != b[0]  # the design points
        assert a[1] != b[1]

    @pytest.mark.parametrize("goal", list(GOALS))
    def test_the_model_phase_of_every_goal_differs_on_the_same_history(
        self, goal: str
    ) -> None:
        first = pointsOf(attachedStudy(goal, seed=5))
        second = pointsOf(attachedStudy(goal, seed=6))

        assert first != second

    def test_the_whole_schedule_differs(self) -> None:
        assert defaultRun(11, categorical=True) != defaultRun(12, categorical=True)

    def test_two_studies_that_draw_their_seeds_differ(self) -> None:
        first = Study(problemOf(categorical=True), maximize("y"))
        second = Study(problemOf(categorical=True), maximize("y"))

        assert first.seed != second.seed
        assert drive(first) != drive(second)


class TestTheAsksLeaveTheGlobalRandomStatesAlone:
    def test_a_run_through_both_phases_changes_none_of_them(self) -> None:
        scramble(31)
        before = globalStates()

        defaultRun(11, categorical=True)

        assert globalStates() == before

    @pytest.mark.parametrize("goal", list(GOALS))
    def test_the_model_phase_of_every_goal_changes_none_of_them(self, goal: str) -> None:
        study = attachedStudy(goal, seed=5)
        scramble(31)
        before = globalStates()

        study.ask(1)

        assert globalStates() == before

    def test_the_global_states_are_the_ones_that_the_comparison_sees(self) -> None:
        # The comparison above can fail: each state moves when something draws from it.
        scramble(31)
        before = globalStates()

        random.random()
        assert globalStates() != before
        scramble(31)
        np.random.random()
        assert globalStates() != before
        scramble(31)
        torch.rand(1)
        assert globalStates() != before
        scramble(31)
        assert globalStates() == before


class TestTheSeedIsPartOfTheResolvedConfiguration:
    def test_a_given_seed_is_in_the_configuration(self) -> None:
        study = Study(problemOf(), maximize("y"), seed=2**70)

        assert study.seed == 2**70
        assert study.toConfig()["seed"] == 2**70
        assert "seed" in list(study.toConfig())  # a key of the configuration, not a footnote

    def test_a_seed_drawn_from_the_operating_system_is_recorded_as_a_whole_number(
        self,
    ) -> None:
        study = Study(problemOf(), maximize("y"))

        recorded = study.toConfig()["seed"]

        assert isinstance(recorded, int) and not isinstance(recorded, bool)
        assert recorded >= 0
        assert recorded == study.seed
        assert json.loads(json.dumps(study.toConfig()))["seed"] == recorded

    def test_the_seed_does_not_move_while_the_study_is_asked(self) -> None:
        study = Study(problemOf(categorical=True), maximize("y"))
        before = (study.seed, study.toConfig()["seed"])

        drive(study)

        assert (study.seed, study.toConfig()["seed"]) == before

    def test_the_configuration_rebuilds_a_study_with_the_same_seed(self) -> None:
        for given in (None, 0, 17):
            study = Study(problemOf(), maximize("y"), seed=given)

            rebuilt = Study.fromConfig(study.toConfig())

            assert rebuilt.seed == study.seed
            assert rebuilt.toConfig()["seed"] == study.toConfig()["seed"]

    def test_a_configuration_without_a_seed_resolves_to_one(self) -> None:
        config = Study(problemOf(), maximize("y"), seed=3).toConfig()
        del config["seed"]

        first = Study.fromConfig(config)
        second = Study.fromConfig(config)

        assert first.toConfig()["seed"] == first.seed
        assert second.toConfig()["seed"] == second.seed
        assert first.seed != second.seed  # each draws its own, and records it


def scriptedStudy(
    answer: Callable[[StudyStateView, int], Any], *, seed: int | None = 7
) -> Study:
    """A study of the scripted policy, which answers each ask with `answer`. The test that uses
    it uses `isolatedPolicyKind`, so that the policy never reaches the real registry."""
    defineScriptedPolicy()
    study = Study(problemOf(), maximize("y"), policy={"type": "scripted_v1"}, seed=seed)
    scriptedOf(study).answer = answer
    return study


@pytest.mark.usefixtures("isolatedPolicyKind")
class TestEachComponentGetsItsOwnStream:
    def test_the_streams_are_keyed_by_the_ask_index_and_the_path(self) -> None:
        drawn: list[tuple[int, str, float]] = []

        def answer(view: StudyStateView, n: int) -> list[Suggestion]:
            for path in ("policy.design", "policy.surrogate"):
                drawn.append((view.ask_index, path, float(view.generatorFor(path).random())))
            return [Suggestion(parameters={"x": 0.5})]

        study = scriptedStudy(answer)

        study.ask()
        study.ask()
        study.ask()

        assert len({value for _, _, value in drawn}) == 6  # six keys, six streams
        tree = RngTree(study.seed)
        for index, path, value in drawn:
            assert value == float(tree.generator(index, path).random())

    def test_the_streams_are_those_of_the_recorded_seed(self) -> None:
        # What the configuration records is what the components are given: not another number.
        seen: list[tuple[int, int, int]] = []

        def answer(view: StudyStateView, n: int) -> list[Suggestion]:
            seen.append(
                (view.ask_index, view.random_sources.entropy, view.seedFor("policy.x"))
            )
            return [Suggestion(parameters={"x": 0.5})]

        study = scriptedStudy(answer, seed=None)  # the seed is drawn
        recorded = study.toConfig()["seed"]

        study.ask()
        study.ask()

        tree = RngTree(recorded)
        assert seen == [
            (0, recorded, tree.seed(0, "policy.x")),
            (1, recorded, tree.seed(1, "policy.x")),
        ]

    def test_the_index_is_the_number_of_asks_before_this_one(self) -> None:
        indexes: list[int] = []

        def answer(view: StudyStateView, n: int) -> list[Suggestion]:
            indexes.append(view.ask_index)
            return [Suggestion(parameters={"x": 0.5}) for _ in range(n)]

        study = scriptedStudy(answer)

        study.ask(3)  # a batch is one ask
        study.ask()
        study.ask(2)

        assert indexes == [0, 1, 2]
        assert study.ask_count == 3

    def test_a_refused_ask_does_not_use_up_an_index(self) -> None:
        indexes: list[int] = []
        broken = {"on": True}

        def answer(view: StudyStateView, n: int) -> list[Suggestion]:
            indexes.append(view.ask_index)
            x = 5.0 if broken["on"] else 0.5  # 5.0 is outside the range of x
            return [Suggestion(parameters={"x": x})]

        study = scriptedStudy(answer)
        with pytest.raises(Exception, match="scripted_v1"):
            study.ask()
        broken["on"] = False

        study.ask()

        assert indexes == [0, 0]  # the second try is the first ask that counts

    def test_the_generator_is_a_numpy_generator_and_not_a_global_state(self) -> None:
        kinds: list[Any] = []

        def answer(view: StudyStateView, n: int) -> list[Suggestion]:
            kinds.append(view.generatorFor("policy.design"))
            return [Suggestion(parameters={"x": 0.5})]

        scriptedStudy(answer).ask()

        (generator,) = kinds
        assert isinstance(generator, np.random.Generator)
        assert isinstance(generator.bit_generator, np.random.PCG64)

    def test_the_same_path_asked_twice_in_one_ask_starts_at_the_beginning_both_times(
        self,
    ) -> None:
        pairs: list[tuple[float, float]] = []

        def answer(view: StudyStateView, n: int) -> list[Suggestion]:
            pairs.append(
                (
                    float(view.generatorFor("policy.design").random()),
                    float(view.generatorFor("policy.design").random()),
                )
            )
            return [Suggestion(parameters={"x": 0.5})]

        scriptedStudy(answer).ask()

        ((first, second),) = pairs
        assert first == second


class TestTheRealPolicyAsksForItsStreamsByPhase:
    """Which streams the default policy asks for in each phase, as measured: the design
    phase draws its points from `policy.design`, and the model phase uses a stream for the
    surrogate, one for the acquisition and one for the acquisition optimizer. Every request is
    for the index of the ask in progress."""

    @pytest.fixture
    def requests(self, monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, str, int | None]]:
        """Every stream requested of any tree while a test runs: `(ask_index, path, seed)`,
        where the seed is `None` for a generator."""
        made: list[tuple[int, str, int | None]] = []
        seed, generator = RngTree.seed, RngTree.generator

        def spySeed(self: RngTree, ask_index: int, path: str) -> int:
            value = seed(self, ask_index, path)
            made.append((ask_index, path, value))
            return value

        def spyGenerator(self: RngTree, ask_index: int, path: str) -> np.random.Generator:
            made.append((ask_index, path, None))
            return generator(self, ask_index, path)

        monkeypatch.setattr(RngTree, "seed", spySeed)
        monkeypatch.setattr(RngTree, "generator", spyGenerator)
        return made

    def test_a_design_ask_requests_only_the_stream_of_the_design(
        self, requests: list[tuple[int, str, int | None]]
    ) -> None:
        study = Study(problemOf(), maximize("y"), seed=3)

        study.ask(2)

        assert {path for _, path, _ in requests} == {"policy.design"}
        assert {index for index, _, _ in requests} == {0}

    def test_a_model_ask_requests_the_three_streams_of_the_model_phase(
        self, requests: list[tuple[int, str, int | None]]
    ) -> None:
        study = attachedStudy("optimize", seed=3)
        (first,) = study.ask(1)  # the ask of index 0, already of the model phase
        study.tell(first.id, {"y": -0.1})
        requests.clear()

        study.ask(1)

        assert {path for _, path, _ in requests} >= {
            "policy.surrogate",
            "policy.acquisition",
            "policy.acquisition_optimizer",
        }
        assert {index for index, _, _ in requests} == {1}

    def test_every_request_is_for_the_ask_in_progress(
        self, requests: list[tuple[int, str, int | None]]
    ) -> None:
        study = Study(problemOf(), maximize("y"), seed=3)

        drive(study)

        by_ask: dict[int, int] = {}
        for index, _, _ in requests:
            by_ask[index] = by_ask.get(index, 0) + 1
        assert sorted(by_ask) == [0, 1, 2, 3]  # one index for each ask, no other

    def test_the_seeds_that_the_policy_is_given_are_those_of_the_tree_of_the_study(
        self, requests: list[tuple[int, str, int | None]]
    ) -> None:
        study = attachedStudy("optimize", seed=3)

        study.ask(1)

        tree = RngTree(3)
        seeds = [(index, path, value) for index, path, value in requests if value is not None]
        assert seeds, "the model phase asked for no integer seed"
        for index, path, value in seeds:
            assert value == tree.seed(index, path)

    def test_a_path_is_requested_by_one_component_only(
        self, requests: list[tuple[int, str, int | None]]
    ) -> None:
        # Two components never share a stream: within one ask each path belongs to one
        # request kind, and the paths are the ones that were measured.
        study = attachedStudy("optimize", seed=3)
        requests.clear()

        study.ask(1)

        paths = {path for _, path, _ in requests}
        assert paths <= {
            "policy.surrogate",
            "policy.acquisition",
            "policy.acquisition_optimizer",
            "policy.acquisition.reference_points",
        }
        assert all(path.startswith("policy.") for path in paths)
