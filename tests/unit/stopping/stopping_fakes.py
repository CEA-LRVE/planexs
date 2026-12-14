"""Fakes shared by the tests of `planexs.stopping`: states, trials and criteria.

A fake criterion stands for a real one that is not under test, so that the contract of the kind
(registration, tags, a state that is read-only, a decision with a reason) is tested on its own.
Kept in a module of its own and not in `conftest.py`, so that the test files can import what is
not a fixture.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from pydantic import Field, create_model

from planexs import Real, SearchSpace
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.KindTable import KindTable
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RngTree import RngTree
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Observation import Observation
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.stopping.AbstractStoppingCriterion import AbstractStoppingCriterion
from planexs.stopping.registerStopping import registerStopping
from planexs.stopping.StopDecision import StopDecision
from planexs.stopping.stoppingRegistry import stoppingRegistry

#: The parameters of `makeProblem`, in order.
PARAMETERS = ("x0", "x1")


def makeProblem() -> Problem:
    """A problem with two real parameters in `[0, 1]` and one continuous outcome."""
    return Problem(
        search_space=SearchSpace([Real(name, 0.0, 1.0) for name in PARAMETERS]),
        outcomes=[Outcome(name="yield", type="continuous")],
    )


def makeGoal() -> AbstractGoal[Any]:
    """The explore goal, which names every outcome of the problem."""
    return ExploreGoal.fromConfig(ExploreGoalConfig())


def makeTrial(trial_id: int, state: TrialState = TrialState.pending) -> Trial:
    """A trial in the given state, with what that state needs: an observation or a reason."""
    parameters = {name: 0.1 * (trial_id + 1) for name in PARAMETERS}
    if state is TrialState.completed:
        observation = Observation(values={"yield": float(trial_id)})
        return Trial(id=trial_id, parameters=parameters, state=state, observation=observation)
    if state is TrialState.failed:
        return Trial(id=trial_id, parameters=parameters, state=state, reason="it broke")
    return Trial(id=trial_id, parameters=parameters, state=state)


def makeTrials(**counts: int) -> list[Trial]:
    """Trials with the given number in each state, for example `makeTrials(completed=3)`.

    Args:
        **counts: The number of trials per state name (`pending`, `completed`, `failed`,
            `abandoned`). A state that is not given has none.

    Returns:
        The trials, with consecutive ids, in the order of the states as given.
    """
    trials: list[Trial] = []
    for name, number in counts.items():
        for _ in range(number):
            trials.append(makeTrial(len(trials), TrialState(name)))
    return trials


def makeState(
    trials: Sequence[Trial] | None = None, *, history_version: int = 0, ask_index: int = 0
) -> AnalysisState:
    """A state over `makeProblem` and the explore goal.

    Args:
        trials: The history. `None` means none.
        history_version: The version of the history.
        ask_index: The number of asks so far.
    """
    return AnalysisState(
        problem=makeProblem(),
        goal=makeGoal(),
        trials=[] if trials is None else trials,
        history_version=history_version,
        ask_index=ask_index,
        random_sources=RngTree(7),
    )


def fakeConfig(name: str) -> type[ComponentConfig]:
    """A configuration schema as real criteria will write theirs: every field described, the
    `type` field pinned to `name`.

    Args:
        name: The registered name the schema is for.
    """
    schema: type[ComponentConfig] = create_model(
        f"{name.title().replace('_', '')}Config",
        __base__=ComponentConfig,
        type=(Literal[name], Field(default=name, description=f"The registered name, {name}.")),  # type: ignore[valid-type]
        failures=(
            int,
            Field(default=1, ge=1, description="How many failed trials make it stop."),
        ),
    )
    return schema


class FakeBehaviour(AbstractStoppingCriterion[Any]):
    """What the fake criteria share: stop when enough trials have failed."""

    def evaluate(
        self, state: AnalysisState, provider: SurrogateProvider | None = None
    ) -> StopDecision:
        """Stops when the number of failed trials is `failures` or more, and says the count."""
        failed = len(state.trialsIn(TrialState.failed))
        return StopDecision(
            criterion=self.config.type,
            history_version=state.history_version,
            stop=failed >= self.config.failures,
            reason=f"{failed} trials failed, and the limit is {self.config.failures}.",
        )


def defineFake(
    name: str = "fake_stopping_v1",
    *,
    needs: frozenset[str] = frozenset(),
    supports: frozenset[str] = frozenset(),
    description: str = "A fake stopping criterion for tests.",
) -> type[AbstractStoppingCriterion[Any]]:
    """Registers a fake criterion in the (swapped) registry and returns its class.

    Args:
        name: The registered name.
        needs: The tags the entry declares as needed.
        supports: The tags the entry declares as supported.
        description: The one-line description of the entry.

    Returns:
        The registered class.
    """

    @registerStopping(
        name,
        config=fakeConfig(name),
        description=description,
        needs=needs,
        supports=supports,
    )
    class FakeStopping(FakeBehaviour):
        """A fake criterion."""

    return FakeStopping


def defineRefining(name: str = "refining_v1") -> type[AbstractStoppingCriterion[Any]]:
    """Registers a fake criterion whose tags depend on its configuration; returns its class.

    The entry declares the union of what any configuration can state: it needs `toy:level_set`
    and supports `toy:budget`. An instance needs `toy:level_set` only if its limit is above
    one, and supports `toy:budget` only if it is not. The test registers the tags in its own
    vocabulary first, with `registerToyTags`.

    Args:
        name: The registered name.

    Returns:
        The registered class.
    """

    @registerStopping(
        name,
        config=fakeConfig(name),
        description="A fake criterion whose tags depend on its configuration.",
        needs=frozenset({"toy:level_set"}),
        supports=frozenset({"toy:budget"}),
    )
    class RefiningStopping(FakeBehaviour):
        """A criterion that narrows the tags of its entry to its own configuration."""

        @property
        def needs(self) -> frozenset[str]:
            """`toy:level_set` if the limit is above one, nothing otherwise."""
            return frozenset({"toy:level_set"}) if self.config.failures > 1 else frozenset()

        @property
        def supports(self) -> frozenset[str]:
            """`toy:budget` if the limit is one."""
            return frozenset() if self.config.failures > 1 else frozenset({"toy:budget"})

    return RefiningStopping


def registerToyTags(table: KindTable) -> None:
    """Registers the capability tags of the fakes in the vocabulary of a swapped table.

    Args:
        table: The table that the `isolatedStoppingKind` fixture returned, whose vocabulary is
            a copy: a tag is permanent, and must not reach the real one.
    """
    table.vocabulary.register("toy:level_set", "The goal of the study is a level set.")
    table.vocabulary.register("toy:budget", "The criterion counts a budget.")


def buildFake(name: str = "fake_stopping_v1", **fields: Any) -> AbstractStoppingCriterion[Any]:
    """Builds a registered fake criterion the way a study does: resolve, then call the builder.

    Args:
        name: The registered name.
        **fields: The fields of its configuration besides `type`.
    """
    resolved = resolveComponent(stoppingRegistry(), {"type": name, **fields})
    return resolved.entry.builder(
        resolved.config, problem=makeProblem(), goal=makeGoal(), runtime=RuntimeConfig()
    )
