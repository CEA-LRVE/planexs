"""What `max_trials_v1` needs (roadmap task P7-08, specification 5.12, 10.6).

It reads the trials and nothing else: no model and no goal. So it needs no tag and supports
none, and the compatibility check, run with the real registry entries, passes with every
registered surrogate and with none at all.
"""

from __future__ import annotations

import pytest
from stopping_fakes import makeGoal

import planexs.goals
import planexs.stopping
import planexs.surrogates  # noqa: F401
from planexs.core.checkCompatibility import checkCompatibility
from planexs.core.DeclaredParticipant import DeclaredParticipant
from planexs.stopping.stoppingRegistry import stoppingRegistry
from planexs.surrogates.surrogateRegistry import surrogateRegistry

NAME = "max_trials_v1"


def participant() -> DeclaredParticipant:
    """The participant for the registered criterion."""
    return DeclaredParticipant.fromEntry("stopping", stoppingRegistry().lookup(NAME))


class TestItDeclaresNothing:
    def test_it_needs_no_tag_and_supports_none(self) -> None:
        entry = stoppingRegistry().lookup(NAME)

        assert entry.needs == frozenset()
        assert entry.supports == frozenset()


class TestItIsCompatibleWithEverything:
    def test_with_no_other_participant(self) -> None:
        checkCompatibility([participant()])

    def test_with_a_goal(self) -> None:
        checkCompatibility([makeGoal(), participant()])

    @pytest.mark.parametrize("name", surrogateRegistry().names())
    def test_with_each_registered_surrogate(self, name: str) -> None:
        surrogate = DeclaredParticipant.fromEntry(
            "surrogate", surrogateRegistry().lookup(name)
        )

        checkCompatibility([participant(), surrogate])
