"""The provider that `evaluate` may be given (roadmap task P7-10, specification 5.10, 5.13).

The contract of a stopping criterion gained an optional second parameter, a
`SurrogateProvider`, for the criterion that reads the model. What is tested: that every
registered criterion takes it, as an optional parameter named the same; that the criteria that
read only the trials ignore it and never ask for a model; and that leaving it out still works
for them, so that a caller that has no study (and every existing call) is unchanged.
"""

from __future__ import annotations

import inspect
from typing import Any, ClassVar

import pytest
from level_set_resolved_fakes import StandInProvider, makeOptimizeGoal, makeProblem, makeState

from planexs.core.KindTable import KindTable
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.stopping.AbstractStoppingCriterion import AbstractStoppingCriterion
from planexs.stopping.stoppingRegistry import stoppingRegistry


def names() -> list[str]:
    """The registered criteria, read from the real registry."""
    return list(stoppingRegistry().names())


class TestTheSignature:
    @pytest.mark.parametrize("name", names())
    def test_every_registered_criterion_takes_an_optional_provider(self, name: str) -> None:
        entry = stoppingRegistry().lookup(name)

        # The builder of an entry is the bound `fromConfig`, whose `__self__` is the class.
        criterion_class = entry.builder.__self__  # type: ignore[attr-defined]
        parameters = inspect.signature(criterion_class.evaluate).parameters

        assert list(parameters) == ["self", "state", "provider"]
        assert parameters["provider"].default is None

    def test_the_contract_says_the_same(self) -> None:
        parameters = inspect.signature(AbstractStoppingCriterion.evaluate).parameters

        assert list(parameters) == ["self", "state", "provider"]
        assert parameters["provider"].default is None


class TestACriterionThatReadsOnlyTheTrials:
    SETTINGS: ClassVar[dict[str, dict[str, Any]]] = {
        "max_trials_v1": {"n_trials": 3},
        "no_improvement_v1": {"window": 2},
    }

    def build(self, name: str) -> AbstractStoppingCriterion[Any]:
        """The criterion `name`, built the way a study builds it, for an optimize goal."""
        resolved = resolveComponent(stoppingRegistry(), {"type": name, **self.SETTINGS[name]})
        return resolved.entry.builder(  # type: ignore[no-any-return]
            resolved.config,
            problem=makeProblem(),
            goal=makeOptimizeGoal(),
            runtime=RuntimeConfig(),
        )

    @pytest.mark.parametrize("name", sorted(SETTINGS))
    def test_it_gives_the_same_decision_with_or_without_a_provider(self, name: str) -> None:
        criterion = self.build(name)
        state = makeState(goal=makeOptimizeGoal(), history_version=4)

        assert criterion.evaluate(state) == criterion.evaluate(state, StandInProvider())

    @pytest.mark.parametrize("name", sorted(SETTINGS))
    def test_it_never_asks_for_the_model(self, name: str) -> None:
        provider = StandInProvider()

        self.build(name).evaluate(makeState(goal=makeOptimizeGoal()), provider)

        assert provider.calls == 0


def test_the_kind_table_is_the_real_one_here(kindsWithStandIns: KindTable) -> None:
    # A guard on the fixture used elsewhere in this directory: the copy keeps every real entry.
    assert "level_set_resolved_v1" in kindsWithStandIns.registry("stopping").names()
