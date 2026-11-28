"""Unit tests for `checkedPoints` (roadmap task P5-11, specification 3.6, 5.8).

It is the one check of the optimizers layer for a set of encoded points: the pending points of
a context and the points that an optimizer returns are both held to it.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from optimizer_fakes import N_COLUMNS, makeSpace, points

from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.optimizers.checkedPoints import checkedPoints
from planexs.optimizers.OptimizerError import OptimizerError

ENCODER = SearchSpaceEncoder(makeSpace(), RuntimeConfig())


def check(candidate: Any) -> Any:
    """Runs the check the way a caller does, for the field `candidate_points`."""
    return checkedPoints("candidate_points", candidate, ENCODER, component="a component")


class TestAWellFormedSet:
    def test_it_is_returned_as_it_is_not_copied(self) -> None:
        candidate = points([0.1, 0.2], [0.3, 0.4])

        assert check(candidate) is candidate

    def test_the_corners_of_the_unit_cube_are_inside_it(self) -> None:
        candidate = points([0.0, 0.0], [1.0, 1.0], [0.0, 1.0])

        assert check(candidate) is candidate

    def test_an_empty_set_is_well_formed(self) -> None:
        # Whether an empty set is acceptable is for the caller to say: a context reads it as
        # "no pending point" and `optimize` returns it for a count of zero.
        candidate = torch.empty(0, N_COLUMNS, dtype=ENCODER.dtype)

        assert check(candidate) is candidate


class TestAMalformedSetIsReported:
    @pytest.mark.parametrize(
        ("candidate", "message"),
        [
            ([[0.1, 0.2]], "must be a tensor; got list"),
            (None, "must be a tensor; got NoneType"),
            (torch.zeros(N_COLUMNS, dtype=torch.float64), r"shape \(n, 2\).*\(2,\)"),
            (torch.zeros(3, 3, dtype=torch.float64), r"shape \(n, 2\).*\(3, 3\)"),
            (torch.zeros(1, 2, 2, dtype=torch.float64), r"shape \(n, 2\)"),
            (torch.zeros(2, 2, dtype=torch.float32), "dtype torch.float32.*torch.float64"),
            (torch.tensor([[0.1, float("nan")]], dtype=torch.float64), "not finite"),
            (torch.tensor([[0.1, float("inf")]], dtype=torch.float64), "not finite"),
            (torch.tensor([[-0.1, 0.5]], dtype=torch.float64), r"outside \[0, 1\]"),
            (torch.tensor([[0.5, 1.1]], dtype=torch.float64), r"outside \[0, 1\]"),
        ],
        ids=[
            "list",
            "none",
            "one-dimensional",
            "wrong-columns",
            "three-dimensional",
            "wrong-dtype",
            "nan",
            "infinity",
            "below-zero",
            "above-one",
        ],
    )
    def test_each_fault_is_an_error_that_says_what_is_wrong(
        self, candidate: Any, message: str
    ) -> None:
        with pytest.raises(OptimizerError, match=message):
            check(candidate)

    def test_the_error_names_the_component_the_field_and_a_way_to_fix_it(self) -> None:
        with pytest.raises(OptimizerError) as caught:
            check(torch.zeros(3, 3, dtype=torch.float64))

        assert caught.value.component == "a component"
        assert caught.value.field_path == "candidate_points"
        assert caught.value.suggestion is not None
        assert "encodeParameters" in caught.value.suggestion

    def test_a_precision_fault_says_how_to_convert(self) -> None:
        with pytest.raises(OptimizerError) as caught:
            check(torch.zeros(1, 2, dtype=torch.float32))

        assert caught.value.suggestion is not None
        assert ".to(torch.float64)" in caught.value.suggestion

    def test_a_float32_encoder_wants_float32_points(self) -> None:
        single = RuntimeConfig(dtype="float32")
        encoder = SearchSpaceEncoder(makeSpace(), single)
        candidate = points([0.1, 0.2], runtime=single)

        assert checkedPoints("p", candidate, encoder, component="c") is candidate
        with pytest.raises(OptimizerError, match=r"torch\.float64.*torch\.float32"):
            checkedPoints("p", points([0.1, 0.2]), encoder, component="c")
