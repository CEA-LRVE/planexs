"""Which points nothing beats (roadmap task P7-03, spec 5.10, FR2)."""

from __future__ import annotations

import random

import pytest

from planexs.analyses.nonDominatedMask import nonDominatedMask


def bruteForce(rows: list[list[float]]) -> tuple[bool, ...]:
    """The definition, written out: no other row is at least as good everywhere and better
    somewhere. It shares no code with the function under test.
    """
    flags = []
    for i, row in enumerate(rows):
        dominated = any(
            all(other[k] >= row[k] for k in range(len(row)))
            and any(other[k] > row[k] for k in range(len(row)))
            for j, other in enumerate(rows)
            if j != i
        )
        flags.append(not dominated)
    return tuple(flags)


class TestAKnownFront:
    """Fronts that are worked out by hand."""

    def test_the_trade_off_points_are_kept_and_the_beaten_ones_are_not(self) -> None:
        rows = [(1, 5), (2, 4), (3, 3), (2, 2), (0, 0), (3, 1)]
        # (2, 2) is beaten by (2, 4) and (3, 3); (0, 0) by all; (3, 1) by (3, 3).
        assert nonDominatedMask(rows) == (True, True, True, False, False, False)

    def test_one_point_that_beats_all_the_others_is_the_front(self) -> None:
        assert nonDominatedMask([(1, 1), (5, 5), (2, 3), (4, 4)]) == (
            False,
            True,
            False,
            False,
        )

    def test_a_single_point_is_on_its_own_front(self) -> None:
        assert nonDominatedMask([(3.0, -1.0)]) == (True,)

    def test_no_point_gives_an_empty_answer(self) -> None:
        assert nonDominatedMask([]) == ()

    def test_the_answer_follows_the_order_of_the_points(self) -> None:
        rows = [(0, 0), (3, 1), (1, 3)]
        assert nonDominatedMask(rows) == (False, True, True)
        assert nonDominatedMask(rows[::-1]) == (True, True, False)

    def test_the_answer_is_a_tuple_of_plain_booleans(self) -> None:
        answer = nonDominatedMask([(1, 2), (2, 1)])
        assert isinstance(answer, tuple)
        assert all(type(flag) is bool for flag in answer)

    def test_negative_numbers_are_compared_as_numbers(self) -> None:
        assert nonDominatedMask([(-1, -5), (-2, -4), (-3, -9)]) == (True, True, False)

    def test_three_objectives(self) -> None:
        rows = [(1, 1, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2), (0, 0, 0), (1, 1, 0)]
        # (0, 0, 0) and (1, 1, 0) are beaten by (1, 1, 1).
        assert nonDominatedMask(rows) == (True, True, True, True, False, False)

    def test_one_objective_keeps_the_highest_value(self) -> None:
        assert nonDominatedMask([(1,), (3,), (2,)]) == (False, True, False)

    def test_the_input_is_not_changed(self) -> None:
        rows = [[1.0, 5.0], [2.0, 4.0], [0.0, 0.0]]
        nonDominatedMask(rows)
        assert rows == [[1.0, 5.0], [2.0, 4.0], [0.0, 0.0]]


class TestDominationNeedsOneStrictlyBetterObjective:
    """At least as good everywhere is not enough: one objective must be strictly better."""

    def test_a_point_that_ties_on_one_objective_and_wins_on_the_other_dominates(self) -> None:
        assert nonDominatedMask([(1, 2), (1, 3)]) == (False, True)

    def test_a_point_that_wins_on_one_objective_and_loses_on_the_other_does_not(self) -> None:
        assert nonDominatedMask([(1, 3), (2, 2)]) == (True, True)


class TestTies:
    """Equal points are all kept: nothing is merged and nothing is hidden."""

    def test_two_identical_points_on_the_front_are_both_kept(self) -> None:
        # BoTorch's own default keeps only the first of the two: this is the pin on
        # `deduplicate=False`.
        assert nonDominatedMask([(1, 3), (1, 3), (3, 1)]) == (True, True, True)

    def test_three_identical_points_are_all_kept(self) -> None:
        assert nonDominatedMask([(2, 2), (2, 2), (2, 2)]) == (True, True, True)

    def test_identical_points_that_are_beaten_are_all_dropped(self) -> None:
        assert nonDominatedMask([(1, 2), (1, 2), (1, 3)]) == (False, False, True)

    def test_a_tie_in_one_objective_only_keeps_both_when_the_other_trades_off(self) -> None:
        assert nonDominatedMask([(1, 5), (1, 5.5), (2, 1)]) == (False, True, True)

    def test_negative_zero_is_equal_to_zero(self) -> None:
        assert nonDominatedMask([(0.0, 1.0), (-0.0, 1.0)]) == (True, True)


class TestNoTolerance:
    """The comparison is exact: a difference of the last digit still decides."""

    def test_a_point_better_by_one_ulp_dominates(self) -> None:
        better = 1.0000000000000002
        assert better > 1.0
        assert nonDominatedMask([(1.0, 2.0), (better, 2.0)]) == (False, True)

    def test_numbers_that_a_single_precision_comparison_would_merge_are_told_apart(
        self,
    ) -> None:
        assert nonDominatedMask([(1.0, 2.0), (1.0 + 1e-12, 2.0)]) == (False, True)


class TestAgainstTheDefinition:
    """Random sets, with many ties, against the definition written out in this file."""

    @pytest.mark.parametrize("n_objectives", [1, 2, 3, 4])
    def test_integer_values_with_many_ties(self, n_objectives: int) -> None:
        rng = random.Random(n_objectives)
        rows = [[float(rng.randint(0, 4)) for _ in range(n_objectives)] for _ in range(120)]
        assert nonDominatedMask(rows) == bruteForce(rows)

    @pytest.mark.parametrize("n_objectives", [2, 3, 5])
    def test_continuous_values(self, n_objectives: int) -> None:
        rng = random.Random(100 + n_objectives)
        rows = [[rng.gauss(0.0, 1.0) for _ in range(n_objectives)] for _ in range(150)]
        assert nonDominatedMask(rows) == bruteForce(rows)

    def test_the_front_of_a_set_is_not_empty(self) -> None:
        rng = random.Random(5)
        rows = [[float(rng.randint(0, 3)) for _ in range(2)] for _ in range(60)]
        assert any(nonDominatedMask(rows))
