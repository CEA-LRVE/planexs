"""Fixtures shared by the tests of `planexs.study`."""

from __future__ import annotations

import pytest

from planexs.core.CapabilityVocabulary import CapabilityVocabulary
from planexs.core.KindTable import KindTable


@pytest.fixture
def isolatedPolicyKind(monkeypatch: pytest.MonkeyPatch) -> KindTable:
    """The process-wide kind table, swapped for a copy of it, for one test.

    A registered name is permanent, so a policy that a test registers must never reach the real
    registry: the contract test of the kind counts what is in it. The copy holds every kind of
    the real table with the very same entries, so the real components, the real goals and the
    real outcome kinds are all there, and the `policy` kind is the one that starts empty. A
    test that needs the real policies either does not use this fixture or registers them
    again. `monkeypatch` swaps the real table back afterwards. The same fixture exists for the
    tests of `planexs.policies`, which a test directory cannot import from another.
    """
    real = KindTable.default()
    source = real.vocabulary
    vocabulary = CapabilityVocabulary()
    for tag in source.tags():
        vocabulary.register(tag, source.describe(tag))
    table = KindTable(vocabulary)
    for kind in real.kinds():
        copy = table.define(kind)
        if kind == "policy":
            continue
        original = real.registry(kind)
        for name in original.names():
            copy.register(original.lookup(name))
    monkeypatch.setattr("planexs.core.KindTable._DEFAULT_TABLE", table)
    return table


@pytest.fixture
def componentKinds(monkeypatch: pytest.MonkeyPatch) -> KindTable:
    """The process-wide kind table, swapped for a copy that keeps every entry, for one test.

    A registered name is permanent, so a probe that a test registers must never reach the real
    registries: the contract tests of the `analysis` and `stopping` kinds count what is in
    them.
    Unlike `isolatedPolicyKind`, no kind starts empty here: the real analyses, criteria, goals
    and policies are all in the copy, so a study can be built with a real component next to a
    probe. The vocabulary is a copy too, and `monkeypatch` swaps the real table back.
    """
    real = KindTable.default()
    source = real.vocabulary
    vocabulary = CapabilityVocabulary()
    for tag in source.tags():
        vocabulary.register(tag, source.describe(tag))
    table = KindTable(vocabulary)
    for kind in real.kinds():
        copy = table.define(kind)
        original = real.registry(kind)
        for name in original.names():
            copy.register(original.lookup(name))
    monkeypatch.setattr("planexs.core.KindTable._DEFAULT_TABLE", table)
    return table
