"""Unit tests for `OptimizerContext` (roadmap task P5-11, specification 5.8, 6).

What is tested: what the context holds, that it is read-only, that its sets of points are
checked when it is built (and the acquisition with them), and that an empty set of pending
points is read as none.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest
import torch
from optimizer_fakes import (
    FEASIBLE,
    makeAcquisition,
    makeContext,
    makeSpace,
    points,
)

from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.encoding.EncodedConstraints import EncodedConstraints
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.encoding.torch_runtime import torchGenerator
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.OptimizerError import OptimizerError


class TestWhatTheContractHolds:
    def test_it_holds_what_the_contract_of_the_kind_names(self) -> None:
        # Specification 6: "Receives acquisition, encoder, constraints, a count, pending points
        # and a generator". The count is asked for in each call, as it is for a design.
        names = {field.name for field in dataclasses.fields(OptimizerContext)}

        assert names == {
            "acquisition",
            "encoder",
            "constraints",
            "generator",
            "pending_points",
        }

    def test_the_fields_are_what_it_was_built_with(self) -> None:
        acquisition = makeAcquisition()
        pending = points(FEASIBLE)
        generator = torchGenerator(3, RuntimeConfig())

        context = makeContext(
            acquisition=acquisition, pending_points=pending, generator=generator
        )

        assert context.acquisition is acquisition
        assert context.pending_points is pending  # shared with the caller, not copied
        assert context.generator is generator
        assert context.encoder.n_columns == 2
        assert isinstance(context.constraints, EncodedConstraints)

    def test_there_are_no_pending_points_unless_it_is_given_some(self) -> None:
        assert makeContext().pending_points is None

    def test_it_is_built_with_keywords(self) -> None:
        space = makeSpace()
        encoder = SearchSpaceEncoder(space, RuntimeConfig())

        with pytest.raises(TypeError):
            OptimizerContext(  # type: ignore[misc]
                makeAcquisition(),
                encoder,
                EncodedConstraints(space, encoder),
                torchGenerator(7, RuntimeConfig()),
            )

    def test_the_other_fields_are_required(self) -> None:
        with pytest.raises(TypeError):
            OptimizerContext(acquisition=makeAcquisition())  # type: ignore[call-arg]

    def test_contexts_are_compared_by_identity(self) -> None:
        first = makeContext()
        second = makeContext()

        assert first != second
        assert first == first


class TestItIsReadOnly:
    @pytest.mark.parametrize(
        "field", ["acquisition", "encoder", "constraints", "generator", "pending_points"]
    )
    def test_no_field_can_be_assigned(self, field: str) -> None:
        context = makeContext()

        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(context, field, None)

    def test_no_field_can_be_added(self) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            makeContext().extra = 1  # type: ignore[attr-defined]

    def test_no_field_can_be_deleted(self) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            del makeContext().acquisition


class TestTheAcquisitionIsChecked:
    @pytest.mark.parametrize(
        "acquisition",
        [None, lambda x: x.sum(dim=(-2, -1)), "log_ei_v1", torch.nn.Identity()],
        ids=["none", "function", "name", "module"],
    )
    def test_anything_but_a_native_acquisition_is_refused(self, acquisition: Any) -> None:
        with pytest.raises(OptimizerError, match="must be a BoTorch AcquisitionFunction") as c:
            makeContext(acquisition=acquisition)

        assert c.value.component == "optimizer context"
        assert c.value.field_path == "acquisition"
        assert c.value.suggestion is not None

    def test_the_error_names_what_was_given(self) -> None:
        with pytest.raises(OptimizerError, match="got NoneType"):
            makeContext(acquisition=None)


class TestThePendingPointsAreChecked:
    @pytest.mark.parametrize(
        ("pending", "message"),
        [
            ([[0.2, 0.3]], "must be a tensor"),
            (torch.zeros(3, dtype=torch.float64), "must have shape"),
            (torch.zeros(2, 3, dtype=torch.float64), "must have shape"),
            (torch.zeros(1, 2, dtype=torch.float32), "BoTorch does not mix precisions"),
            (torch.tensor([[0.2, float("nan")]], dtype=torch.float64), "not finite"),
            (torch.tensor([[0.2, 1.5]], dtype=torch.float64), r"outside \[0, 1\]"),
        ],
        ids=["list", "one-dimensional", "wrong-columns", "wrong-dtype", "nan", "outside"],
    )
    def test_a_malformed_set_is_refused_with_the_field_named(
        self, pending: Any, message: str
    ) -> None:
        with pytest.raises(OptimizerError, match=message) as caught:
            makeContext(pending_points=pending)

        assert caught.value.component == "optimizer context"
        assert caught.value.field_path == "pending_points"

    def test_an_empty_set_is_read_as_no_pending_point(self) -> None:
        context = makeContext(pending_points=torch.empty(0, 2, dtype=torch.float64))

        assert context.pending_points is None

    def test_a_set_of_several_points_is_kept(self) -> None:
        pending = points(FEASIBLE, [0.4, 0.4], [0.0, 1.0])

        context = makeContext(pending_points=pending)

        assert context.pending_points is pending

    def test_the_precision_of_the_encoder_is_the_one_asked_for(self) -> None:
        single = RuntimeConfig(dtype="float32")

        context = makeContext(single, pending_points=points(FEASIBLE, runtime=single))

        assert context.pending_points is not None
        assert context.pending_points.dtype == torch.float32
        with pytest.raises(OptimizerError, match="BoTorch does not mix precisions"):
            makeContext(single, pending_points=points(FEASIBLE))
