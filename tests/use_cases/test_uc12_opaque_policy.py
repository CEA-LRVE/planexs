"""UC-12: opaque policies drive the same study (specification section 7, FR27).

One study is described once (four ranges, one outcome to minimize) and driven by three
policies, each chosen by configuration: the default composed policy (the configuration names
none), the built-in `random_policy_v1`, and an opaque policy written by a user, which is
defined below, registered under its own name and selected like any other. The user's policy is
a random local search around the best point, with a step that grows after a success and
shrinks after a failure. The step depends on the order in which the results arrive, which the
history does not record, so it is state that the study has to save and give back.

The same protocol is followed for the three policies: a few evaluations one at a time; then a
batch, a worker that asks while the batch is still out, one result, one failure, one
abandonment, one result attached from outside and one more ask; the study is saved with two
trials still pending, loaded, and both the original and the copy are continued.

The acceptance numbers, and how they were chosen:

- `WARM_UP = 8` evaluations before the batch: the default recipe of this problem designs 8
  points before it fits a model, so the batch, the failure, the save and everything after them
  happen in the model phase of the composed policy, not only in its design.
- `AFTER_LOAD = 4` asks after the pending trials are told: enough for a model (or a step size)
  that was not restored to have shown in the suggestions, and no more.
- `CROWD = 8` and `SEPARATION = 0.5`: two batches of 8 pending points that must each be half
  a step away from all the others. Independent draws come that close for about one pair in
  27, so 120 pairs do not all pass by chance, and 16 such points still leave room to draw.
- `REPLAY_TOLERANCE = 1e-9`, in the units of the parameters (the unit interval): the same as
  the other use cases. A reload on the same machine gives the same numbers, and a lost state
  moves a point by hundredths.
- `LOST_STATE_DIFFERENCE = 0.05`, a twentieth of the range of a parameter: far above
  rounding. Over the study seeds 1 to 40, the next point of a study loaded without the state
  of the user's policy was at least 0.15 away.
- The comparison with random search: `BUDGET = 40` evaluations for each of the `SEEDS`, 20
  seeds, the minimum of the function being 0. On these seeds the median best is 0.006 for
  the user's policy and 0.055 for random search, and the user's policy is better on all 20.
  On the seeds 201 to 220, 301 to 320 and 401 to 500, which the test does not use, the
  medians were 0.008 to 0.009 against 0.044 to 0.068, with 18 of 20, 18 of 20 and 94 of 100
  seeds won. The bars are set from these measurements: the user's policy must reach a median
  of at most `SEARCH_MEDIAN_AT_MOST`, random search must stay at or above
  `RANDOM_MEDIAN_AT_LEAST`, and the user's policy must be the better of the two on at least
  `WINS_AT_LEAST` seeds. It is a comparison of this policy on this function, not a claim
  about local search in general. The default composed policy is compared with random search
  by UC-1, and not again here.
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pytest
from pydantic import Field, JsonValue

from planexs.analyses.BestPointResult import BestPointResult
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.configFiles import parseConfig
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.policies.AbstractPolicy import AbstractPolicy
from planexs.policies.registerPolicy import registerPolicy
from planexs.policies.StudyStateView import StudyStateView
from planexs.policies.Suggestion import Suggestion
from planexs.study.Study import Study

#: The name under which the user's policy is registered and chosen.
SEARCH = "uc12_local_search_v1"
RANDOM = "random_policy_v1"
COMPOSED = "composed_v1"

#: The number of times the user's policy draws again for a point that keeps its distance from
#: the points that are being evaluated, before it gives up.
MAX_DRAWS = 100

# The protocol.
STUDY_SEED = 5
WARM_UP = 8
BATCH = 3
AFTER_LOAD = 4
CROWD = 8
SEPARATION = 0.5
REPLAY_TOLERANCE = 1e-9
LOST_STATE_DIFFERENCE = 0.05

# The comparison with random search.
BUDGET = 40
SEEDS = tuple(range(101, 121))
SEARCH_MEDIAN_AT_MOST = 0.02
RANDOM_MEDIAN_AT_LEAST = 0.04
WINS_AT_LEAST = 17

#: The minimum of the function of the scenario, which is 0 there.
TARGET = (0.2, 0.8, 0.4, 0.6)
NAMES = ("x1", "x2", "x3", "x4")

#: A result that somebody else measured: a good point, better than what eight evaluations of
#: any of the three policies find with the seed of the protocol, so that a policy that listens
#: to what is attached moves to it.
ATTACHED = {"x1": 0.22, "x2": 0.78, "x3": 0.41, "x4": 0.61}

#: The reason that the failed trial of the protocol reports.
REASON = "the instrument stopped"

#: The study, as a user would write it. Only the last line differs from one policy to another,
#: and the default policy has no line at all.
PROBLEM_YAML = """
problem:
  search_space:
    parameters:
      - {type: range, name: x1, bounds: [0.0, 1.0]}
      - {type: range, name: x2, bounds: [0.0, 1.0]}
      - {type: range, name: x3, bounds: [0.0, 1.0]}
      - {type: range, name: x4, bounds: [0.0, 1.0]}
  outcomes:
    - {name: y, type: continuous}
goal:
  type: optimize_v1
  outcomes: {y: minimize}
"""
POLICY_YAML = {
    COMPOSED: "",
    RANDOM: f"policy: {{type: {RANDOM}}}\n",
    SEARCH: f"policy: {{type: {SEARCH}, n_initial: 5}}\n",
}

EXAMPLE = Path(__file__).parents[2] / "examples" / "uc12_opaque_policy.py"


# --------------------------------------------------------------------------------------------
# The user's policy. Nothing of it is in planexs: it honours the contract of a policy.
# --------------------------------------------------------------------------------------------


class LocalSearchConfig(ComponentConfig):
    """The settings of the user's policy, as a configuration file writes them."""

    type: Literal["uc12_local_search_v1"] = "uc12_local_search_v1"
    n_initial: int = Field(default=5, ge=1, description="Uniform points before the search.")
    initial_radius: float = Field(
        default=0.25, gt=0.0, le=1.0, description="First step, as a part of each range."
    )
    min_radius: float = Field(default=0.01, gt=0.0, description="The step never goes below.")
    max_radius: float = Field(default=1.0, gt=0.0, description="The step never goes above.")
    grow: float = Field(default=1.5, ge=1.0, description="The step after a success.")
    shrink: float = Field(default=0.85, gt=0.0, le=1.0, description="After a failure.")
    separation: float = Field(
        default=0.25,
        ge=0.0,
        lt=1.0,
        description="Least distance to a point being evaluated, as a part of the step.",
    )


class LocalSearchPolicy(AbstractPolicy[LocalSearchConfig]):
    """A random local search around the best completed trial, for continuous ranges.

    It learns from `trialChanged`, and not from the view alone: the step grows when a point it
    proposed improves on the best one and shrinks when it does not, so it depends on the order
    in which the results arrive, and `exportState` gives it to persistence.
    """

    def __init__(
        self,
        config: LocalSearchConfig,
        *,
        bounds: Mapping[str, tuple[float, float]],
        outcome: str,
        sign: float,
    ) -> None:
        """Keeps the ranges, the outcome to read and its direction (`sign`: 1 to minimize)."""
        super().__init__(config)
        self._bounds = dict(bounds)
        self._outcome = outcome
        self._sign = sign
        self._radius = config.initial_radius
        self._best: dict[str, Any] | None = None

    @classmethod
    def fromConfig(
        cls,
        config: LocalSearchConfig,
        *,
        problem: Problem,
        goal: AbstractGoal[Any],
        runtime: RuntimeConfig,
    ) -> LocalSearchPolicy:
        """Builds the policy for a problem of ranges and a goal with one outcome."""
        del runtime
        ((outcome, direction),) = goal.config.outcomes.items()
        return cls(
            config,
            bounds={p.name: p.bounds for p in problem.search_space.parameters},
            outcome=outcome,
            sign=1.0 if direction == "minimize" else -1.0,
        )

    def suggest(self, view: StudyStateView, n: int) -> list[Suggestion]:
        """Proposes `n` points: uniform ones first, then steps from the best point."""
        random = view.generatorFor("policy")
        pending = [trial.parameters for trial in view.trialsIn(TrialState.pending)]
        started = len(view.trialsIn(TrialState.completed)) + len(pending)
        taken: list[Mapping[str, Any]] = list(pending)
        suggestions = []
        for index in range(n):
            local = self._best is not None and started + index >= self.config.n_initial
            point = self._draw(random, local=local, taken=taken)
            taken.append(point)
            metadata = {
                "phase": "local" if local else "initial",
                "n_pending": len(pending),
                "radius": self._radius,
            }
            suggestions.append(Suggestion(parameters=point, metadata=metadata))
        return suggestions

    def trialChanged(self, trial: Trial, previous_state: TrialState | None) -> None:
        """Moves to a better point, and widens or narrows the step for a point of its own."""
        del previous_state  # a trial is completed once, whether it was asked or attached
        if trial.state is not TrialState.completed:
            return
        assert trial.observation is not None
        score = self._sign * trial.observation.values[self._outcome]
        improved = self._best is None or score < self._best["score"]
        if improved:
            self._best = {"score": score, "parameters": dict(trial.parameters)}
        if trial.metadata.get("phase") == "local":
            factor = self.config.grow if improved else self.config.shrink
            radius = min(self.config.max_radius, self._radius * factor)
            self._radius = max(self.config.min_radius, radius)

    def exportState(self) -> dict[str, JsonValue]:
        """The step and the best point: what the history alone does not give back."""
        best = self._best
        return {
            "radius": self._radius,
            "best": None
            if best is None
            else {"score": best["score"], "parameters": dict(best["parameters"])},
        }

    def importState(self, state: Mapping[str, JsonValue]) -> None:
        """Takes back what `exportState` gave."""
        if set(state) != {"radius", "best"}:
            raise ConfigError(
                f"The {self.label} cannot read a state with the keys {sorted(state)!r}.",
                component=self.label,
                field_path="state",
                suggestion="import only a state that the same policy exported",
            )
        best: Any = state["best"]
        self._radius = float(state["radius"])  # type: ignore[arg-type]
        self._best = (
            None
            if best is None
            else {"score": float(best["score"]), "parameters": dict(best["parameters"])}
        )

    def _draw(
        self,
        random: np.random.Generator,
        *,
        local: bool,
        taken: Sequence[Mapping[str, Any]],
    ) -> dict[str, float]:
        """A point, away from the ones being evaluated and from the rest of the batch."""
        for _ in range(MAX_DRAWS):
            point = {}
            for name, (low, high) in self._bounds.items():
                if local:
                    assert self._best is not None
                    step = self._radius * (high - low) * random.uniform(-1.0, 1.0)
                    value = min(high, max(low, self._best["parameters"][name] + step))
                else:
                    value = random.uniform(low, high)
                point[name] = float(value)
            least = self.config.separation * self._radius
            if all(self._distance(point, other) > least for other in taken):
                return point
        raise RuntimeError(
            f"The {self.label} found no point away from the {len(taken)} points being "
            f"evaluated in {MAX_DRAWS} draws: wait for results or lower 'separation'."
        )

    def _distance(self, left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
        """The largest difference between two points, each range taken as its length."""
        return max(
            abs(left[name] - right[name]) / (high - low)
            for name, (low, high) in self._bounds.items()
        )


# --------------------------------------------------------------------------------------------
# Registration: in a copy of the table of components, because a registered name is permanent.
# --------------------------------------------------------------------------------------------

#: The process-wide table, as it is when this module is imported.
REAL_TABLE = KindTable.default()


def copyOfTable(source: KindTable) -> KindTable:
    """A new table that holds the same components as `source`, and shares no state with it."""
    copy = KindTable(source.vocabulary)
    for kind in source.kinds():
        registry = copy.define(kind)
        for name in source.registry(kind).names():
            registry.register(source.registry(kind).lookup(name))
    return copy


def registerSearchPolicy() -> None:
    """What a user's module does when it is imported: one decorator, here called."""
    registerPolicy(
        SEARCH,
        config=LocalSearchConfig,
        description="Random local search around the best point, with an adaptive step.",
        supports=frozenset({"outcome_kind:continuous"}),
    )(LocalSearchPolicy)


@pytest.fixture(scope="module", autouse=True)
def registeredPolicy() -> Iterator[None]:
    """Registers the user's policy in a copy of the table of components for this module, and
    checks at the end that the real table never saw it."""
    patch = pytest.MonkeyPatch()
    patch.setattr("planexs.core.KindTable._DEFAULT_TABLE", copyOfTable(REAL_TABLE))
    registerSearchPolicy()
    yield
    patch.undo()
    assert SEARCH not in REAL_TABLE.registry("policy")


# --------------------------------------------------------------------------------------------
# The study and the protocol.
# --------------------------------------------------------------------------------------------


def evaluate(parameters: Mapping[str, Any]) -> dict[str, float]:
    """The experiment: the squared distance to `TARGET`, the same for the same arguments."""
    return {
        "y": math.fsum(
            (float(parameters[n]) - t) ** 2 for n, t in zip(NAMES, TARGET, strict=True)
        )
    }


def newStudy(policy: str, *, seed: int = STUDY_SEED) -> Study:
    """The study of the scenario, driven by the policy of that name."""
    text = f"{PROBLEM_YAML}seed: {seed}\n{POLICY_YAML[policy]}"
    return Study.fromConfig(parseConfig(text, "yaml"))


def tell(study: Study, trial: Trial) -> Trial:
    """Evaluates a trial and tells the study."""
    return study.tell(trial.id, evaluate(trial.parameters))


def askAndTell(study: Study, asks: int) -> None:
    """The loop of specification 5.2: one point at a time, evaluated and told at once."""
    for _ in range(asks):
        (trial,) = study.ask(1)
        tell(study, trial)


@dataclass(frozen=True)
class Interrupted:
    """The trials of the middle of the protocol, as they were when each was made."""

    batch: list[Trial]
    extra: Trial
    late: Trial


def interrupt(study: Study) -> Interrupted:
    """A batch, an ask while it is out, a result, a failure, an abandonment, a result from
    outside and one more ask. It leaves `extra` and `late` pending."""
    batch = study.ask(BATCH)
    (extra,) = study.ask(1)
    tell(study, batch[1])
    study.fail(batch[2].id, REASON)
    study.abandon(batch[0].id)
    study.attach(ATTACHED, evaluate(ATTACHED))
    (late,) = study.ask(1)
    return Interrupted(batch, extra, late)


def finish(study: Study, interrupted: Interrupted) -> None:
    """Tells the two pending trials, the younger first, and runs a few more asks."""
    tell(study, interrupted.late)
    tell(study, interrupted.extra)
    askAndTell(study, AFTER_LOAD)


def repository(path: Path) -> dict[str, str]:
    """The repository configuration of a snapshot file (specification 5.11)."""
    return {"type": "json_v1", "path": str(path)}


@dataclass(frozen=True)
class Picture:
    """Everything a study says about itself at one moment."""

    trials: tuple[Trial, ...]
    ask_count: int
    history_version: int
    description: dict[str, Any]
    resolved_policy: dict[str, Any]
    config: dict[str, Any]
    states: dict[str, JsonValue]


def pictureOf(study: Study) -> Picture:
    """Takes a picture of a study."""
    return Picture(
        trials=study.trials(),
        ask_count=study.ask_count,
        history_version=study.history_version,
        description=study.describe(),
        resolved_policy=study.resolvedPolicyConfig(),
        config=study.toConfig(),
        states=study.componentStates(),
    )


def points(trials: Sequence[Trial]) -> list[tuple[float, ...]]:
    """The points of some trials."""
    return [tuple(float(trial.parameters[name]) for name in NAMES) for trial in trials]


def largestDifference(left: Sequence[Trial], right: Sequence[Trial]) -> float:
    """The largest difference between the points of two sequences of trials."""
    assert len(left) == len(right)
    return max(
        abs(a - b)
        for p, q in zip(points(left), points(right), strict=True)
        for a, b in zip(p, q, strict=True)
    )


@dataclass(frozen=True)
class Campaign:
    """What the protocol produced for one policy."""

    policy: str
    interrupted: Interrupted
    saved: Picture
    loaded: Picture
    document: dict[str, Any]
    original: Study
    resumed: Study


@pytest.fixture(scope="module", params=[COMPOSED, RANDOM, SEARCH])
def campaign(
    request: pytest.FixtureRequest,
    registeredPolicy: None,
    tmp_path_factory: pytest.TempPathFactory,
) -> Campaign:
    """The protocol for one policy: run, save in the middle, load, continue both."""
    policy: str = request.param
    path = tmp_path_factory.mktemp(policy) / "study.json"
    original = newStudy(policy)
    askAndTell(original, WARM_UP)
    interrupted = interrupt(original)
    saved = pictureOf(original)
    original.save(repository(path))
    resumed = Study.load(repository(path))
    loaded = pictureOf(resumed)
    document = json.loads(path.read_text(encoding="utf-8"))
    finish(original, interrupted)
    finish(resumed, interrupted)
    return Campaign(policy, interrupted, saved, loaded, document, original, resumed)


# --------------------------------------------------------------------------------------------
# The policy is chosen by configuration.
# --------------------------------------------------------------------------------------------


class TestThePolicyIsChosenByConfiguration:
    def test_the_user_policy_is_an_ordinary_registered_component(self) -> None:
        study = newStudy(SEARCH)

        assert isinstance(study.policy, LocalSearchPolicy)
        assert isinstance(study.policy, AbstractPolicy)
        assert study.resolvedPolicyConfig()["type"] == SEARCH
        assert study.resolvedPolicyConfig()["n_initial"] == 5
        assert study.describe()["policy"]["origin"] == "given"

    def test_the_default_policy_of_the_same_study_is_composed(self) -> None:
        study = newStudy(COMPOSED)

        assert study.resolvedPolicyConfig()["type"] == COMPOSED
        assert study.resolvedPolicyConfig()["model_phase_start"] == WARM_UP
        assert study.describe()["policy"]["origin"] == "recipe"

    def test_the_study_checks_what_the_user_policy_says_it_supports(self) -> None:
        text = PROBLEM_YAML.replace(
            "{type: range, name: x4, bounds: [0.0, 1.0]}",
            "{type: choice, name: x4, values: [a, b, c], parameter_type: str}",
        )

        with pytest.raises(CompatibilityError, match="space:categorical"):
            Study.fromConfig(parseConfig(f"{text}{POLICY_YAML[SEARCH]}", "yaml"))


# --------------------------------------------------------------------------------------------
# The study treats the three policies alike.
# --------------------------------------------------------------------------------------------


class TestPendingTrialsAndHistory:
    def test_every_trial_is_in_the_state_the_protocol_left_it(
        self, campaign: Campaign
    ) -> None:
        trials = campaign.saved.trials
        states = [trial.state for trial in trials]

        assert [trial.id for trial in trials] == list(range(14))
        assert states[:8] == [TrialState.completed] * WARM_UP
        assert states[8:] == [
            TrialState.abandoned,
            TrialState.completed,
            TrialState.failed,
            TrialState.pending,  # the worker that asked while the batch was out
            TrialState.completed,  # attached from outside
            TrialState.pending,
        ]
        assert trials[10].reason == REASON
        assert dict(trials[12].parameters) == ATTACHED
        assert dict(trials[12].metadata) == {}

    def test_the_counters_count_the_same_things(self, campaign: Campaign) -> None:
        # Eight asks, the batch, the worker and the last one; and one version for each
        # change of state: 13 suggestions, 1 attached, 8 + 1 results, 1 failure, 1
        # abandonment.
        assert campaign.saved.ask_count == WARM_UP + 3
        assert campaign.saved.history_version == 13 + 1 + 9 + 1 + 1

    def test_a_pending_point_is_never_suggested_again(self, campaign: Campaign) -> None:
        suggested = [
            *campaign.interrupted.batch,
            campaign.interrupted.extra,
            campaign.interrupted.late,
        ]

        assert all(trial.state is TrialState.pending for trial in suggested)
        assert len(set(points(suggested))) == len(suggested)
        if campaign.policy == COMPOSED:
            # The warm-up is over: the batch and the asks after it come from the model.
            assert {trial.metadata["phase"] for trial in suggested} == {"model"}

    def test_a_pending_trial_is_found_again_by_its_parameters(
        self, campaign: Campaign
    ) -> None:
        study = newStudy(campaign.policy)
        first, second = study.ask(2)

        assert study.findPending(dict(second.parameters)) == second
        study.tell(second.id, evaluate(second.parameters))
        assert study.findPending(dict(second.parameters)) is None
        assert study.findPending(dict(first.parameters)) == first

    def test_the_default_analysis_answers_from_the_history(self, campaign: Campaign) -> None:
        (best,) = campaign.original.analyze()

        assert isinstance(best, BestPointResult)
        completed = [t for t in campaign.original.trials() if t.state is TrialState.completed]
        assert best.n_completed == len(completed)
        assert (
            best.trial_id == min(completed, key=lambda trial: trial.observation.values["y"]).id
        )


class TestSaveAndLoad:
    def test_saving_changes_nothing_and_loading_gives_the_same_study(
        self, campaign: Campaign
    ) -> None:
        assert campaign.loaded == campaign.saved

    def test_the_snapshot_names_the_policy_and_holds_its_state_if_it_has_one(
        self, campaign: Campaign
    ) -> None:
        document = campaign.document
        (entry,) = [e for e in document["manifest"] if e["kind"] == "policy"]

        assert document["policy"]["type"] == campaign.policy
        assert entry["name"] == campaign.policy
        if campaign.policy == SEARCH:
            # A component outside planexs, from no installed distribution.
            assert entry["plugin"] == {"distribution": None, "version": None}
            assert document["component_states"] == {"policy": campaign.saved.states["policy"]}
        else:
            assert entry["plugin"] is None
            assert document["component_states"] == {}

    def test_the_loaded_study_makes_the_suggestions_of_the_one_never_saved(
        self, campaign: Campaign
    ) -> None:
        original = campaign.original.trials()
        resumed = campaign.resumed.trials()

        assert len(original) == 14 + AFTER_LOAD
        assert largestDifference(original, resumed) <= REPLAY_TOLERANCE
        assert [t.id for t in resumed] == [t.id for t in original]
        assert [t.state for t in resumed] == [t.state for t in original]
        assert [t.metadata.get("phase") for t in resumed] == [
            t.metadata.get("phase") for t in original
        ]
        assert campaign.resumed.ask_count == campaign.original.ask_count
        assert campaign.resumed.history_version == campaign.original.history_version


# --------------------------------------------------------------------------------------------
# What is particular to the user's policy: what it saw, and the state that it keeps.
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def searched(registeredPolicy: None) -> tuple[Study, Interrupted]:
    """The protocol, up to the save, driven by the user's policy."""
    study = newStudy(SEARCH)
    askAndTell(study, WARM_UP)
    return study, interrupt(study)


class TestWhatTheUserPolicyWasGiven:
    def test_each_ask_saw_the_trials_that_were_pending(
        self, searched: tuple[Study, Interrupted]
    ) -> None:
        _, interrupted = searched

        assert [t.metadata["n_pending"] for t in interrupted.batch] == [0, 0, 0]
        assert interrupted.extra.metadata["n_pending"] == BATCH
        assert interrupted.late.metadata["n_pending"] == 1  # only `extra` was still out

    def test_it_kept_its_distance_from_them(self) -> None:
        # A distance of half a step between 16 points: independent draws of the same step
        # would break it for some pair, within the first batch or across the two.
        policy = f"policy: {{type: {SEARCH}, separation: {SEPARATION}}}"
        text = f"{PROBLEM_YAML}seed: {STUDY_SEED}\n{policy}\n"
        study = Study.fromConfig(parseConfig(text, "yaml"))
        askAndTell(study, WARM_UP)

        pending = [*study.ask(CROWD), *study.ask(CROWD)]

        assert {trial.metadata["phase"] for trial in pending} == {"local"}
        least = SEPARATION * pending[0].metadata["radius"]
        for index, trial in enumerate(pending):
            for other in pending[:index]:
                assert largestDifference([trial], [other]) > least

    def test_it_was_told_of_the_result_that_was_attached(
        self, searched: tuple[Study, Interrupted]
    ) -> None:
        study, _ = searched
        state = study.componentStates()["policy"]

        assert state["best"]["parameters"] == ATTACHED
        assert state["best"]["score"] == evaluate(ATTACHED)["y"]


class TestTheStateOfTheUserPolicy:
    def test_a_study_loaded_without_it_suggests_something_else(
        self, searched: tuple[Study, Interrupted], tmp_path: Path
    ) -> None:
        study, _ = searched
        path = tmp_path / "study.json"
        study.save(repository(path))
        document = json.loads(path.read_text(encoding="utf-8"))
        del document["component_states"]["policy"]
        stripped = tmp_path / "stripped.json"
        stripped.write_text(json.dumps(document), encoding="utf-8")

        with_state = Study.load(repository(path)).ask(1)
        without_state = Study.load(repository(stripped)).ask(1)

        assert largestDifference(with_state, without_state) > LOST_STATE_DIFFERENCE

    def test_the_policy_refuses_a_state_that_is_not_its_own(self) -> None:
        study = newStudy(SEARCH)

        with pytest.raises(ConfigError, match="cannot read a state"):
            study.restoreComponentStates({"policy": {"queue": []}})

    def test_a_study_cannot_be_loaded_where_the_policy_is_not_registered(
        self, searched: tuple[Study, Interrupted], tmp_path: Path
    ) -> None:
        study, _ = searched
        path = tmp_path / "study.json"
        study.save(repository(path))

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr("planexs.core.KindTable._DEFAULT_TABLE", copyOfTable(REAL_TABLE))
            with pytest.raises(RegistryError) as raised:
                Study.load(repository(path))

        assert f"policy {SEARCH!r}" in str(raised.value)
        assert "could not be identified" in str(raised.value)


# --------------------------------------------------------------------------------------------
# The comparison with random search.
# --------------------------------------------------------------------------------------------


@cache
def bestOf(policy: str, seed: int) -> float:
    """The best value that a policy finds in `BUDGET` evaluations with a study seed."""
    study = newStudy(policy, seed=seed)
    askAndTell(study, BUDGET)
    return min(trial.observation.values["y"] for trial in study.trials())


class TestAgainstRandomSearch:
    def test_the_user_policy_does_better_than_random_search(self) -> None:
        search = [bestOf(SEARCH, seed) for seed in SEEDS]
        random = [bestOf(RANDOM, seed) for seed in SEEDS]

        assert statistics.median(search) <= SEARCH_MEDIAN_AT_MOST
        assert statistics.median(random) >= RANDOM_MEDIAN_AT_LEAST
        assert sum(s < r for s, r in zip(search, random, strict=True)) >= WINS_AT_LEAST

    @pytest.mark.parametrize("policy", [RANDOM, SEARCH])
    def test_the_same_seed_gives_the_same_points(self, policy: str) -> None:
        first, second = newStudy(policy), newStudy(policy)
        askAndTell(first, WARM_UP)
        askAndTell(second, WARM_UP)

        assert largestDifference(first.trials(), second.trials()) == 0.0


# --------------------------------------------------------------------------------------------
# The example.
# --------------------------------------------------------------------------------------------


def test_the_example_runs_in_a_new_interpreter() -> None:
    """The example registers a component when it is run, so it runs in a process of its own."""
    done = subprocess.run(
        [sys.executable, str(EXAMPLE), "--budget", "10"],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    for expected in ("UC-12", COMPOSED, RANDOM, "local_search", "identical"):
        assert expected in done.stdout
    assert "DIFFERENT" not in done.stdout
