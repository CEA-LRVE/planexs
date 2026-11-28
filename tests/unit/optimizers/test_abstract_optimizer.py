"""Unit tests for `AbstractOptimizer` (roadmap task P5-11, specification 5.8, 6).

What is tested: that the class is a contract and not an optimizer, how `optimize` settles the
count, and that it holds every optimizer to what the contract promises (points of the right
shape and precision, finite, in the unit cube, satisfying the constraints). The optimizers used
here are fakes: the real ones come with the tasks that follow.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from optimizer_fakes import (
    FEASIBLE,
    INFEASIBLE,
    N_COLUMNS,
    defineFake,
    fakeConfig,
    makeContext,
    points,
)
from torch import Tensor

from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.optimizers.AbstractOptimizer import AbstractOptimizer
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.OptimizerError import OptimizerError
from planexs.optimizers.optimizerRegistry import optimizerRegistry

COMPONENT = "acquisition_optimizer 'scripted_v1'"


def scripted(result: Any) -> tuple[AbstractOptimizer[Any], list[tuple[OptimizerContext, int]]]:
    """An optimizer whose search returns `result`, or what `result(context, n)` returns.

    Args:
        result: A value to return, or a function of the context and the count.

    Returns:
        The optimizer, and the list that records every `(context, n)` its search received.
    """
    calls: list[tuple[OptimizerContext, int]] = []

    class Scripted(AbstractOptimizer[Any]):
        def maximize(self, context: OptimizerContext, n: int) -> Tensor:
            calls.append((context, n))
            return result(context, n) if callable(result) else result  # type: ignore[no-any-return]

    return Scripted(fakeConfig("scripted_v1")()), calls


class TestItIsAContract:
    def test_it_cannot_be_instantiated(self) -> None:
        with pytest.raises(TypeError, match="abstract"):
            AbstractOptimizer(fakeConfig("scripted_v1")())  # type: ignore[abstract]

    def test_a_subclass_that_does_not_say_how_to_search_cannot_be_instantiated(self) -> None:
        class Lazy(AbstractOptimizer[Any]):
            pass

        with pytest.raises(TypeError, match="maximize"):
            Lazy(fakeConfig("scripted_v1")())  # type: ignore[abstract]

    def test_the_search_is_the_one_thing_a_subclass_provides(self) -> None:
        assert AbstractOptimizer.__abstractmethods__ == frozenset({"maximize"})

    def test_the_optimizer_keeps_the_configuration_it_was_made_with(self) -> None:
        config = fakeConfig("scripted_v1")(n_candidates=5)

        class Plain(AbstractOptimizer[Any]):
            def maximize(self, context: OptimizerContext, n: int) -> Tensor:
                raise AssertionError("not called")

        optimizer = Plain(config)

        assert optimizer.config is config

    def test_the_configuration_is_read_only(self) -> None:
        optimizer, _ = scripted(points(FEASIBLE))

        with pytest.raises(AttributeError):
            optimizer.config = fakeConfig("scripted_v1")()  # type: ignore[misc]

    def test_from_config_makes_an_instance_of_the_class_it_is_called_on(self) -> None:
        class Plain(AbstractOptimizer[Any]):
            def maximize(self, context: OptimizerContext, n: int) -> Tensor:
                raise AssertionError("not called")

        config = fakeConfig("scripted_v1")()
        optimizer = Plain.fromConfig(config)

        assert type(optimizer) is Plain
        assert optimizer.config is config

    def test_the_search_receives_the_context_and_the_count_it_was_asked_for(self) -> None:
        context = makeContext()
        optimizer, calls = scripted(points(FEASIBLE, [0.4, 0.4]))

        optimizer.optimize(context, 2)

        assert len(calls) == 1
        received, n = calls[0]
        assert received is context
        assert n == 2


class TestTheCount:
    def test_a_count_of_zero_gives_no_point_and_no_search(self) -> None:
        context = makeContext()
        optimizer, calls = scripted(points(FEASIBLE))

        result = optimizer.optimize(context, 0)

        assert result.shape == (0, N_COLUMNS)
        assert result.dtype == context.encoder.dtype
        assert calls == []

    def test_an_empty_result_has_the_precision_of_the_encoder(self) -> None:
        single = RuntimeConfig(dtype="float32")
        optimizer, _ = scripted(points(FEASIBLE, runtime=single))

        result = optimizer.optimize(makeContext(single), 0)

        assert result.dtype == torch.float32

    @pytest.mark.parametrize("count", [-1, True, False, 2.0, "3", None])
    def test_a_count_that_is_not_a_whole_number_of_zero_or_more_is_refused(
        self, count: Any
    ) -> None:
        optimizer, calls = scripted(points(FEASIBLE))

        with pytest.raises(ConfigError, match="whole number of zero or more") as caught:
            optimizer.optimize(makeContext(), count)

        assert caught.value.component == COMPONENT
        assert caught.value.field_path == "count"
        assert caught.value.suggestion is not None
        assert calls == []  # refused before any search

    def test_the_message_says_what_was_given(self) -> None:
        optimizer, _ = scripted(points(FEASIBLE))

        with pytest.raises(ConfigError, match=r"got -3\."):
            optimizer.optimize(makeContext(), -3)


class TestAResultThatHonoursTheContractIsReturned:
    def test_the_points_come_back_as_they_are_not_copied(self) -> None:
        result = points(FEASIBLE, [0.4, 0.4])
        optimizer, _ = scripted(result)

        assert optimizer.optimize(makeContext(), 2) is result

    def test_a_single_point_is_a_batch_of_one(self) -> None:
        optimizer, _ = scripted(points(FEASIBLE))

        assert optimizer.optimize(makeContext(), 1).shape == (1, N_COLUMNS)

    def test_a_point_on_the_boundary_of_the_cube_is_accepted_when_it_is_feasible(self) -> None:
        optimizer, _ = scripted(points([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]))

        assert optimizer.optimize(makeContext(), 3).shape == (3, N_COLUMNS)

    def test_a_float32_result_is_accepted_by_a_float32_encoder(self) -> None:
        single = RuntimeConfig(dtype="float32")
        optimizer, _ = scripted(points(FEASIBLE, runtime=single))

        assert optimizer.optimize(makeContext(single), 1).dtype == torch.float32


class TestAResultThatBreaksTheContractIsReported:
    @pytest.mark.parametrize(
        ("result", "message"),
        [
            ([[0.2, 0.3]], "must be a tensor; got list"),
            (None, "must be a tensor; got NoneType"),
            (torch.zeros(3, 3, dtype=torch.float64), "must have shape"),
            (torch.zeros(1, 2, dtype=torch.float32), "BoTorch does not mix precisions"),
            (torch.tensor([[0.2, float("nan")]], dtype=torch.float64), "not finite"),
            (torch.tensor([[0.2, float("inf")]], dtype=torch.float64), "not finite"),
            (torch.tensor([[-0.1, 0.3]], dtype=torch.float64), r"outside \[0, 1\]"),
            (torch.tensor([[0.2, 1.1]], dtype=torch.float64), r"outside \[0, 1\]"),
        ],
        ids=[
            "list",
            "none",
            "wrong-columns",
            "wrong-dtype",
            "nan",
            "infinity",
            "below-zero",
            "above-one",
        ],
    )
    def test_each_malformed_result_is_an_error_naming_the_optimizer_and_the_field(
        self, result: Any, message: str
    ) -> None:
        optimizer, _ = scripted(result)

        with pytest.raises(OptimizerError, match=message) as caught:
            optimizer.optimize(makeContext(), 1)

        assert caught.value.component == COMPONENT
        assert caught.value.field_path == "points"

    @pytest.mark.parametrize(("returned", "asked"), [(2, 3), (4, 3), (0, 1)])
    def test_a_result_of_the_wrong_size_is_refused(self, returned: int, asked: int) -> None:
        rows = [[0.1 * (i + 1), 0.1] for i in range(returned)]
        optimizer, _ = scripted(
            points(*rows) if rows else torch.empty(0, N_COLUMNS, dtype=torch.float64)
        )

        with pytest.raises(
            OptimizerError, match=f"returned {returned} points, and {asked} were asked for"
        ) as caught:
            optimizer.optimize(makeContext(), asked)

        assert caught.value.component == COMPONENT
        assert caught.value.field_path == "points"

    def test_a_point_that_breaks_a_constraint_is_refused(self) -> None:
        # `x + y <= 12` on `[0, 10]` is `u_x + u_y <= 1.2` on the unit columns, and the far
        # corner of the cube has `u_x + u_y = 2`.
        optimizer, _ = scripted(points(INFEASIBLE))

        with pytest.raises(OptimizerError, match="breaks a constraint") as caught:
            optimizer.optimize(makeContext(), 1)

        assert caught.value.component == COMPONENT
        assert caught.value.field_path == "points"
        assert caught.value.suggestion is not None
        assert "feasible" in caught.value.suggestion

    def test_the_error_says_which_point_is_infeasible(self) -> None:
        optimizer, _ = scripted(points(FEASIBLE, [0.4, 0.4], INFEASIBLE, [1.0, 0.9]))

        with pytest.raises(OptimizerError, match=r"point 2 of 4 is infeasible"):
            optimizer.optimize(makeContext(), 4)

    def test_one_infeasible_point_in_a_batch_refuses_the_batch(self) -> None:
        optimizer, _ = scripted(points(FEASIBLE, INFEASIBLE))

        with pytest.raises(OptimizerError, match="point 1 of 2"):
            optimizer.optimize(makeContext(), 2)

    def test_a_malformed_result_is_reported_before_the_constraints_are_looked_at(self) -> None:
        # A point outside the cube is a fault of its own, and is reported as one, not as an
        # infeasible point.
        optimizer, _ = scripted(torch.tensor([[5.0, 5.0]], dtype=torch.float64))

        with pytest.raises(OptimizerError, match=r"outside \[0, 1\]"):
            optimizer.optimize(makeContext(), 1)


class TestAFakeThatSearchesForReal:
    """The fake of the other test files draws feasible candidates and keeps the best ones by
    the acquisition, so the whole path (context, search, check) is exercised once.
    """

    def test_it_returns_feasible_points_that_it_scored_with_the_acquisition(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        defineFake("searching_v1")
        entry = optimizerRegistry().lookup("searching_v1")
        optimizer = entry.builder(entry.config_schema())
        context = makeContext()

        result = optimizer.optimize(context, 3)

        assert result.shape == (3, N_COLUMNS)
        assert bool(context.constraints.isFeasible(result).all())
        assert context.acquisition.calls > 0  # type: ignore[attr-defined]

    def test_the_same_generator_gives_the_same_points(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        defineFake("searching_v1")
        entry = optimizerRegistry().lookup("searching_v1")
        optimizer = entry.builder(entry.config_schema())

        first = optimizer.optimize(makeContext(), 3)
        second = optimizer.optimize(makeContext(), 3)

        assert torch.equal(first, second)

    def test_a_search_that_draws_from_the_generator_advances_it(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        defineFake("searching_v1")
        entry = optimizerRegistry().lookup("searching_v1")
        optimizer = entry.builder(entry.config_schema())
        context = makeContext()

        first = optimizer.optimize(context, 3)
        second = optimizer.optimize(context, 3)  # the same context, the generator moved on

        assert not torch.equal(first, second)

    def test_it_does_not_modify_the_pending_points_of_the_context(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        defineFake("searching_v1")
        entry = optimizerRegistry().lookup("searching_v1")
        optimizer = entry.builder(entry.config_schema())
        pending = points(FEASIBLE, [0.4, 0.4])
        before = pending.clone()

        optimizer.optimize(makeContext(pending_points=pending), 2)

        assert torch.equal(pending, before)
