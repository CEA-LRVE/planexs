"""UC-12: opaque policies drive the same study.

This is the twelfth reference use case of the specification (section 7): the part of a study
that decides what to evaluate next can be something that planexs does not implement (FR27). A
policy that is made of a design, a surrogate, an acquisition and an optimizer is *composed*.
Any other object that honours the contract of a policy is *opaque*: random search, an adapter
to another engine, or your own code. A study treats both forms alike.

The study is one description (four parameters, one outcome to minimize) and it is run three
times, changing only the policy:

- the default, `composed_v1`, which the goal proposes when the configuration names none;
- the built-in `random_policy_v1`;
- `local_search_v1`, written below: a random step around the best point, longer after a
  success and shorter after a failure.

Each run follows the same protocol: some evaluations one at a time, then a batch of three of
which one is told, one fails and one is still being measured when the study is saved to a
JSON file. The file is loaded into a new study, and both are continued to the end. The
example checks and reports that they make the same suggestions, and what state of the policy
the file holds: the step of the local search depends on the order in which the results arrive,
which the history does not record, so the policy hands it to persistence.

Writing a policy is the four methods below and one decorator. Loading a study that used it
needs the module that registers it to have been imported first: the file is data, and loading
it never runs code from it.

The acceptance test of the same use case is `tests/use_cases/test_uc12_opaque_policy.py`,
which drives the three policies through a stricter protocol and states how the user's policy
of the test compares with random search.

Run with:
    uv run python examples/uc12_opaque_policy.py [--budget 30]
"""

from __future__ import annotations

import argparse
import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, JsonValue

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.configFiles import parseConfig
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

#: The number of evaluations of each run, and the fewest that leave room for the protocol.
BUDGET = 30
SMALLEST_BUDGET = 6

#: The most that a suggestion after the load may differ from the one of the study that was
#: never saved, in the units of the parameters (which live in the unit interval).
TOLERANCE = 1e-9

#: The point that the experiment is looking for, where the outcome is 0.
TARGET = (0.2, 0.8, 0.4, 0.6)

#: The study, as a user writes it. Each run adds its own policy line, or none.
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
seed: 5
"""

RUNS = (
    ("composed_v1 (the default: the goal proposes it)", ""),
    ("random_policy_v1", "policy: {type: random_policy_v1}"),
    ("local_search_v1 (written in this file)", "policy: {type: local_search_v1}"),
)


# --------------------------------------------------------------------------------------------
# A user's own policy: a configuration, the contract and one decorator.
# --------------------------------------------------------------------------------------------


class LocalSearchConfig(ComponentConfig):
    """The settings of the policy, as a configuration file writes them."""

    type: Literal["local_search_v1"] = "local_search_v1"
    n_initial: int = Field(default=5, ge=1, description="Uniform points before the search.")
    initial_step: float = Field(
        default=0.25, gt=0.0, le=1.0, description="First step, as a part of each range."
    )
    grow: float = Field(default=1.5, ge=1.0, description="The step after a success.")
    shrink: float = Field(default=0.85, gt=0.0, le=1.0, description="After a failure.")


@registerPolicy(
    "local_search_v1",
    config=LocalSearchConfig,
    description="Random local search around the best point, with an adaptive step.",
    supports=frozenset({"outcome_kind:continuous"}),
)
class LocalSearchPolicy(AbstractPolicy[LocalSearchConfig]):
    """A random step around the best completed trial, for continuous ranges and one outcome.

    Continuous draws never repeat a point that is being evaluated. A policy for a finite
    space (choices, grids) has to check the pending trials of the view itself.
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
        self._step = config.initial_step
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
        """Builds the policy for the problem and the goal of a study."""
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
        random = view.generatorFor("policy")  # never a global random state
        started = len(view.trialsIn(TrialState.completed, TrialState.pending))
        suggestions = []
        for index in range(n):
            local = self._best is not None and started + index >= self.config.n_initial
            point = {}
            for name, (low, high) in self._bounds.items():
                if local:
                    assert self._best is not None
                    move = self._step * (high - low) * random.uniform(-1.0, 1.0)
                    value = min(high, max(low, self._best["parameters"][name] + move))
                else:
                    value = random.uniform(low, high)
                point[name] = float(value)
            phase = "local" if local else "initial"
            suggestions.append(Suggestion(parameters=point, metadata={"phase": phase}))
        return suggestions

    def trialChanged(self, trial: Trial, previous_state: TrialState | None) -> None:
        """Moves to a better point, and widens or narrows the step for a point of its own."""
        del previous_state
        if trial.state is not TrialState.completed:
            return
        assert trial.observation is not None
        score = self._sign * trial.observation.values[self._outcome]
        improved = self._best is None or score < self._best["score"]
        if improved:
            self._best = {"score": score, "parameters": dict(trial.parameters)}
        if trial.metadata.get("phase") == "local":
            factor = self.config.grow if improved else self.config.shrink
            self._step = min(1.0, self._step * factor)

    def exportState(self) -> dict[str, JsonValue]:
        """What the history alone does not give back, as plain JSON data."""
        best = self._best
        return {
            "step": self._step,
            "best": None
            if best is None
            else {"score": best["score"], "parameters": dict(best["parameters"])},
        }

    def importState(self, state: Mapping[str, JsonValue]) -> None:
        """Takes back what `exportState` gave, on a policy just built."""
        best: Any = state["best"]
        self._step = float(state["step"])  # type: ignore[arg-type]
        self._best = (
            None
            if best is None
            else {"score": float(best["score"]), "parameters": dict(best["parameters"])}
        )


# --------------------------------------------------------------------------------------------
# The study, run three times.
# --------------------------------------------------------------------------------------------


def evaluate(parameters: Mapping[str, Any]) -> dict[str, float]:
    """The experiment: the squared distance to `TARGET`."""
    return {
        "y": math.fsum(
            (float(parameters[f"x{index}"]) - target) ** 2
            for index, target in enumerate(TARGET, start=1)
        )
    }


def askAndTell(study: Study, asks: int) -> None:
    """The loop of specification 5.2: one point at a time, evaluated and told at once."""
    for _ in range(asks):
        (trial,) = study.ask(1)
        study.tell(trial.id, evaluate(trial.parameters))


def largestDifference(left: Sequence[Trial], right: Sequence[Trial]) -> float:
    """The largest difference between the points of two sequences of trials."""
    return max(
        abs(float(p.parameters[name]) - float(q.parameters[name]))
        for p, q in zip(left, right, strict=True)
        for name in p.parameters
    )


def run(policy: str, budget: int, path: Path) -> list[str]:
    """Runs the protocol for one policy line, and returns the lines of its report."""
    study = Study.fromConfig(parseConfig(f"{PROBLEM_YAML}{policy}\n", "yaml"))
    warm_up = budget // 2
    askAndTell(study, warm_up)

    # A batch for three instruments: one answers, one breaks, one is still measuring.
    first, second, third = study.ask(3)
    study.tell(first.id, evaluate(first.parameters))
    study.fail(second.id, "the instrument stopped")

    repository = {"type": "json_v1", "path": str(path)}
    study.save(repository)
    pending = len([t for t in study.trials() if t.state is TrialState.pending])
    states = study.componentStates()
    resumed = Study.load(repository)

    for running in (study, resumed):
        running.tell(third.id, evaluate(third.parameters))
        # `first` and `third` were told above; the rest of the budget is one at a time.
        askAndTell(running, budget - warm_up - 2)

    difference = largestDifference(study.trials(), resumed.trials())
    verdict = "identical" if difference <= TOLERANCE else "DIFFERENT"
    (best,) = study.analyze()
    completed = [t for t in study.trials() if t.state is TrialState.completed]
    saved = ", ".join(sorted(states["policy"])) if "policy" in states else "none"

    return [
        f"  history : {len(study.trials())} trials, {len(completed)} completed, 1 failed",
        f"  saved   : {pending} pending trial, policy state: {saved}",
        f"  reloaded: {verdict} suggestions",
        f"  best    : {best.values['y']:.4f} after {len(completed)} evaluations",
    ]


def main(budget: int = BUDGET) -> None:
    """Runs the three policies on the same study and prints a short report.

    Args:
        budget: The number of evaluations of each run.
    """
    print(f"UC-12: one study, three policies ({budget} evaluations each)")
    with tempfile.TemporaryDirectory() as directory:
        for number, (name, policy) in enumerate(RUNS):
            print(f"\n{name}")
            print("\n".join(run(policy, budget, Path(directory) / f"study{number}.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--budget", type=int, default=BUDGET, help="evaluations of each run (default: 30)"
    )
    arguments = parser.parse_args()
    if arguments.budget < SMALLEST_BUDGET:
        parser.error(f"--budget must be at least {SMALLEST_BUDGET}")
    main(arguments.budget)
