"""Fixtures shared by the tests of `planexs.encoding.constraint_encodings`."""

from __future__ import annotations

import pytest

from planexs.core.CapabilityVocabulary import CapabilityVocabulary
from planexs.core.KindTable import KindTable


@pytest.fixture
def isolatedConstraintEncodingKind(monkeypatch: pytest.MonkeyPatch) -> KindTable:
    """The process-wide kind table, swapped for a copy of it, for one test.

    A registered name is permanent, so a fake constraint type or rule must never reach the
    real registry. The copy holds every kind of the real table with the same entries, and
    checks tags against a copy of the vocabulary. `monkeypatch` puts the real table back
    after the test.
    """
    real = KindTable.default()
    vocabulary = CapabilityVocabulary()
    for tag in real.vocabulary.tags():
        vocabulary.register(tag, real.vocabulary.describe(tag))
    table = KindTable(vocabulary)
    for kind in real.kinds():
        copy = table.define(kind)
        for name in real.registry(kind).names():
            copy.register(real.registry(kind).lookup(name))
    monkeypatch.setattr("planexs.core.KindTable._DEFAULT_TABLE", table)
    return table
