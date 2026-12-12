"""Unit tests for `checkSuggestions` (roadmap task P6-10, specification 5.2, 5.9, 6; ADR-0013).

The function is what `Study.ask` checks a policy's answer with: it takes the policy (only for
its name), what the policy returned, the number that was asked for, the problem and the
tolerances, and returns the suggestions as a new list or raises a `PolicyError` that names the
policy. `test_study_ask.py` tests the same checks through a study, with its effects on the
history; here the function stands alone.
"""

from __future__ import annotations

from typing import Any

import pytest
from study_fakes import problemOf

from planexs import Real, SearchSpace
from planexs.domain.Outcome import Outcome
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.ParameterizationError import ParameterizationError
from planexs.domain.Problem import Problem
from planexs.policies.PolicyError import PolicyError
from planexs.policies.Suggestion import Suggestion
from planexs.study.checkSuggestions import checkSuggestions

LABEL = "policy 'checked_v1'"


class Named:
    """What the function needs of a policy: how to name it in an error."""

    label = LABEL


def check(
    suggestions: Any,
    n: int,
    *,
    problem: Problem | None = None,
    options: ParameterizationCheckConfig | None = None,
) -> list[Suggestion]:
    """Runs the function on a policy that has only a name."""
    return checkSuggestions(
        Named(),  # type: ignore[arg-type]
        suggestions,
        n=n,
        problem=problem or problemOf(),
        options=options or ParameterizationCheckConfig(),
    )


def points(*xs: float) -> list[Suggestion]:
    """Suggestions on the one real parameter `x` of the default problem."""
    return [Suggestion(parameters={"x": x}) for x in xs]


class TestALegalBatch:
    def test_it_is_returned_in_order(self) -> None:
        batch = points(0.3, 0.1, 0.2)

        assert check(batch, 3) == batch

    def test_it_is_a_new_list(self) -> None:
        batch = points(0.3)

        checked = check(batch, 1)

        assert checked is not batch
        assert checked[0] is batch[0]

    def test_a_tuple_is_accepted_and_comes_back_as_a_list(self) -> None:
        checked = check(tuple(points(0.3, 0.4)), 2)

        assert isinstance(checked, list)
        assert len(checked) == 2

    def test_repeats_are_not_a_fault(self) -> None:
        assert len(check(points(0.3, 0.3), 2)) == 2

    def test_a_batch_of_one(self) -> None:
        assert len(check(points(0.5), 1)) == 1


class TestTheResultAsAWhole:
    @pytest.mark.parametrize("bad", [None, {"x": 0.5}, "ab", 3, iter(points(0.5)), set()])
    def test_what_is_not_a_list_or_tuple_is_refused(self, bad: Any) -> None:
        with pytest.raises(PolicyError) as caught:
            check(bad, 1)

        error = caught.value
        assert (error.component, error.field_path) == (LABEL, "suggestions")
        assert LABEL in error.message
        assert f"a value of type {type(bad).__name__!r}" in error.message

    @pytest.mark.parametrize(("returned", "asked"), [(0, 1), (1, 2), (3, 2), (5, 1)])
    def test_a_wrong_count_is_refused_and_both_numbers_are_in_the_message(
        self, returned: int, asked: int
    ) -> None:
        batch = points(*[(i + 1) / 10 for i in range(returned)])

        with pytest.raises(PolicyError) as caught:
            check(batch, asked)

        assert f"{returned} suggestion(s) for an ask of {asked}" in caught.value.message
        assert f"exactly {asked}" in (caught.value.suggestion or "")
        assert caught.value.field_path == "suggestions"


class TestEachEntry:
    @pytest.mark.parametrize("entry", [{"x": 0.5}, None, ("x", 0.5), 0.5])
    def test_an_entry_that_is_not_a_suggestion_is_refused(self, entry: Any) -> None:
        with pytest.raises(PolicyError) as caught:
            check([*points(0.1), entry], 2)

        error = caught.value
        assert error.field_path == "suggestions[1]"
        assert "suggestion 1 of 2" in error.message
        assert LABEL in error.message

    def test_an_illegal_parameterization_is_refused_with_its_cause(self) -> None:
        with pytest.raises(PolicyError) as caught:
            check(points(0.1, 2.0), 2)

        error = caught.value
        assert error.field_path == "suggestions[1]"
        assert "{'x': 2.0}" in error.message
        assert "suggestion 1 of 2" in error.message
        assert isinstance(error.__cause__, ParameterizationError)
        assert error.__cause__.message in error.message

    def test_the_first_fault_stops_the_check(self) -> None:
        # Entry 0 is not a suggestion and entry 1 is illegal: the first is the one reported.
        with pytest.raises(PolicyError) as caught:
            check(["nope", *points(2.0)], 2)

        assert caught.value.field_path == "suggestions[0]"

    def test_the_count_is_judged_before_the_entries(self) -> None:
        with pytest.raises(PolicyError) as caught:
            check(points(2.0), 2)  # one entry, and an illegal one

        assert caught.value.field_path == "suggestions"

    def test_the_tolerances_of_the_study_are_the_ones_used(self) -> None:
        problem = Problem(
            search_space=SearchSpace([Real("x", 0.0, 1.0, step_size=0.1)]),
            outcomes=[Outcome(name="y", type="continuous")],
        )
        off_grid = points(0.3 + 3e-5)

        with pytest.raises(PolicyError):
            check(off_grid, 1, problem=problem)

        loose = ParameterizationCheckConfig(grid_tolerance=1e-3)
        assert check(off_grid, 1, problem=problem, options=loose) == off_grid
