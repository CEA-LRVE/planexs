"""Unit tests for `addPendingPoints` (roadmap task P5-14, specification FR10).

The function moved out of `AbstractRelaxedOptimizer` when a second optimizer, the one that
scores random candidates, needed the same step between two points of a batch. What is tested:
what the acquisition is told, that the pending points of the context stay, that the tensors
of the context are not modified, and the error for an acquisition that refuses them.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from botorch.acquisition.analytic import UpperConfidenceBound
from botorch.exceptions.errors import UnsupportedError
from optimizer_fakes import makeAcquisition, makeContext
from relaxed_fixtures import spyOn

from planexs.optimizers.addPendingPoints import addPendingPoints
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.OptimizerError import OptimizerError

COMPONENT = "acquisition_optimizer 'some_optimizer_v1'"


def points(*rows: list[float]) -> list[torch.Tensor]:
    """The points of a batch chosen so far, each of shape `(d,)`."""
    return [torch.tensor(row, dtype=torch.float64) for row in rows]


class TestWhatTheAcquisitionIsTold:
    def test_it_gets_the_points_chosen_so_far_as_one_tensor(self) -> None:
        context = makeContext()
        record: list[Any] = []
        spyOn(context.acquisition, "set_X_pending", record)

        addPendingPoints(context, points([0.1, 0.2], [0.3, 0.4]), component=COMPONENT)

        assert len(record) == 1
        assert record[0].tolist() == [[0.1, 0.2], [0.3, 0.4]]

    def test_the_pending_points_of_the_context_come_first_and_are_kept(self) -> None:
        pending = torch.tensor([[0.9, 0.8], [0.7, 0.6]], dtype=torch.float64)
        base = makeContext()
        context = OptimizerContext(
            acquisition=base.acquisition,
            encoder=base.encoder,
            constraints=base.constraints,
            generator=base.generator,
            pending_points=pending,
        )
        record: list[Any] = []
        spyOn(context.acquisition, "set_X_pending", record)

        addPendingPoints(context, points([0.1, 0.2]), component=COMPONENT)

        assert record[0].tolist() == [[0.9, 0.8], [0.7, 0.6], [0.1, 0.2]]

    def test_a_second_call_replaces_what_the_first_set_and_does_not_accumulate(self) -> None:
        context = makeContext()
        record: list[Any] = []
        spyOn(context.acquisition, "set_X_pending", record)
        chosen = points([0.1, 0.2])

        addPendingPoints(context, chosen, component=COMPONENT)
        chosen.append(torch.tensor([0.3, 0.4], dtype=torch.float64))
        addPendingPoints(context, chosen, component=COMPONENT)

        assert record[1].tolist() == [[0.1, 0.2], [0.3, 0.4]]

    def test_the_tensors_of_the_context_are_not_modified(self) -> None:
        pending = torch.tensor([[0.9, 0.8]], dtype=torch.float64)
        base = makeContext()
        context = OptimizerContext(
            acquisition=base.acquisition,
            encoder=base.encoder,
            constraints=base.constraints,
            generator=base.generator,
            pending_points=pending,
        )
        before = pending.clone()

        addPendingPoints(context, points([0.1, 0.2]), component=COMPONENT)

        assert torch.equal(pending, before)
        assert context.pending_points is pending


class TestAnAcquisitionThatRefusesPendingPoints:
    @staticmethod
    def analyticContext() -> OptimizerContext:
        return makeContext(acquisition=UpperConfidenceBound(makeAcquisition().model, beta=0.2))

    def test_it_is_an_error_that_names_the_component_the_field_and_a_way_out(self) -> None:
        with pytest.raises(OptimizerError, match="pending points") as caught:
            addPendingPoints(self.analyticContext(), points([0.1, 0.2]), component=COMPONENT)

        assert caught.value.component == COMPONENT
        assert caught.value.field_path == "acquisition"
        assert caught.value.suggestion is not None
        assert "one point at a time" in caught.value.suggestion

    def test_the_error_of_the_engine_is_kept_as_its_cause(self) -> None:
        with pytest.raises(OptimizerError) as caught:
            addPendingPoints(self.analyticContext(), points([0.1, 0.2]), component=COMPONENT)

        assert isinstance(caught.value.__cause__, UnsupportedError)
