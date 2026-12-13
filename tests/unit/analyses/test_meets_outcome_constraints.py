"""Whether a point meets the outcome constraints of a goal (roadmap task P7-03, spec 5.7)."""

from __future__ import annotations

from planexs.analyses.meetsOutcomeConstraints import meetsOutcomeConstraints
from planexs.goals.OutcomeConstraint import OutcomeConstraint


def limit(outcome: str, comparator: str, bound: float) -> OutcomeConstraint:
    """An outcome constraint."""
    return OutcomeConstraint(outcome=outcome, comparator=comparator, bound=bound)  # type: ignore[arg-type]


class TestMeetsOutcomeConstraints:
    """Each comparator, the bound itself, and several constraints at once."""

    def test_no_constraint_is_always_met(self) -> None:
        assert meetsOutcomeConstraints((), {"q": -1e300})

    def test_at_most(self) -> None:
        constraints = [limit("q", "<=", 5.0)]
        assert meetsOutcomeConstraints(constraints, {"q": 4.9})
        assert not meetsOutcomeConstraints(constraints, {"q": 5.1})

    def test_at_least(self) -> None:
        constraints = [limit("q", ">=", 5.0)]
        assert meetsOutcomeConstraints(constraints, {"q": 5.1})
        assert not meetsOutcomeConstraints(constraints, {"q": 4.9})

    def test_the_bound_itself_is_met_in_both_directions(self) -> None:
        assert meetsOutcomeConstraints([limit("q", "<=", 5.0)], {"q": 5.0})
        assert meetsOutcomeConstraints([limit("q", ">=", 5.0)], {"q": 5.0})

    def test_a_bound_that_is_missed_by_one_ulp_is_missed(self) -> None:
        assert not meetsOutcomeConstraints([limit("q", ">=", 5.0)], {"q": 4.999999999999999})

    def test_every_constraint_must_hold(self) -> None:
        constraints = [limit("q", ">=", 5.0), limit("lag", "<=", 2.0)]
        assert meetsOutcomeConstraints(constraints, {"q": 6.0, "lag": 1.0})
        assert not meetsOutcomeConstraints(constraints, {"q": 6.0, "lag": 3.0})
        assert not meetsOutcomeConstraints(constraints, {"q": 4.0, "lag": 1.0})

    def test_values_of_other_outcomes_are_ignored(self) -> None:
        assert meetsOutcomeConstraints([limit("q", "<=", 5.0)], {"q": 1.0, "other": 1e9})
