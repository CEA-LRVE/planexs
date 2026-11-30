"""Unit tests for `observedOutcomes` (roadmap task P5-02, specification 5.13, 8).

The helper reads the values that a native model was fitted on back, in their own units. It is
tested on real BoTorch models, whose layout is what it knows about, and on small fakes for the
models that have none of it. The points that the values were observed at are the business of
`baselinePoints`, which it is given.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from botorch.exceptions.warnings import InputDataWarning
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import ChainedOutcomeTransform, Log, Standardize
from objective_fakes import OBSERVED, TRAIN_X
from torch import Tensor

from planexs.acquisition.AcquisitionContextError import AcquisitionContextError
from planexs.acquisition.baselinePoints import baselinePoints
from planexs.acquisition.observedOutcomes import observedOutcomes

DOUBLE = torch.float64


def observed(*names: str) -> Tensor:
    """The observed values of the outcomes, `(6, len(names))`."""
    return torch.tensor([OBSERVED[name] for name in names], dtype=DOUBLE).transpose(0, 1)


def model(*names: str, **options: Any) -> SingleTaskGP:
    """A `SingleTaskGP` in evaluation mode on the observed outcomes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InputDataWarning)
        built = SingleTaskGP(torch.tensor(TRAIN_X, dtype=DOUBLE), observed(*names), **options)
    built.eval()
    return built


def read(*names: str, **options: Any) -> Tensor:
    """The outcomes read back from a real model on `names`."""
    built = model(*names, **options)
    return observedOutcomes(built, baselinePoints(built))


def fake(**attributes: Any) -> Any:
    """An object that has the attributes of a model that the helper reads, and no others."""
    attributes.setdefault("num_outputs", 1)
    return SimpleNamespace(**attributes)


#: The points of the fakes: six observations of two columns, as the real models have.
POINTS = torch.zeros(6, 2)


class TestTheLayoutOfARealModel:
    def test_one_output_gives_a_column_of_outcomes(self) -> None:
        assert read("y").shape == (6, 1)

    def test_one_output_is_brought_back_to_its_units(self) -> None:
        # The model standardized the outcome when it was fitted: its own targets are not these.
        built = model("y")
        assert not torch.allclose(built.train_targets.reshape(-1, 1), observed("y"))

        outcomes = observedOutcomes(built, baselinePoints(built))

        assert torch.allclose(outcomes, observed("y"))

    def test_several_outputs_keep_their_order_in_the_columns(self) -> None:
        outcomes = read("t", "y", "c")

        assert outcomes.shape == (6, 3)
        assert torch.allclose(outcomes, observed("t", "y", "c"))

    def test_the_rows_are_the_observed_points_in_the_order_of_the_inputs(self) -> None:
        built = model("y", "c")

        outcomes = observedOutcomes(built, baselinePoints(built))

        # Row i is the observation at input i: the fourth observation is the best y, 4.0.
        assert float(outcomes[3, 0]) == 4.0
        assert float(outcomes[3, 1]) == 1.0

    def test_a_model_with_no_outcome_transform_gives_its_targets_as_they_are(self) -> None:
        assert torch.allclose(read("y", "c", outcome_transform=None), observed("y", "c"))

    def test_a_logarithmic_outcome_transform_is_undone(self) -> None:
        assert torch.allclose(read("y", outcome_transform=Log()), observed("y"))

    def test_a_chain_of_outcome_transforms_is_undone(self) -> None:
        chain = ChainedOutcomeTransform(log=Log(), standardize=Standardize(m=2))

        assert torch.allclose(read("y", "t", outcome_transform=chain), observed("y", "t"))

    def test_what_is_read_is_detached_and_keeps_the_precision_of_the_model(self) -> None:
        outcomes = read("y", "c")

        assert not outcomes.requires_grad
        assert outcomes.dtype == DOUBLE

    def test_single_precision_is_kept(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InputDataWarning)
            built = SingleTaskGP(
                torch.tensor(TRAIN_X, dtype=torch.float32), observed("y").float()
            )
        built.eval()

        assert observedOutcomes(built, baselinePoints(built)).dtype == torch.float32

    def test_reading_does_not_change_the_model(self) -> None:
        built = model("y")
        before = built.train_targets.clone()

        observedOutcomes(built, baselinePoints(built))
        observedOutcomes(built, baselinePoints(built))

        assert torch.equal(built.train_targets, before)


class TestAModelThatHoldsNoUsableData:
    def test_a_model_with_no_train_targets_is_refused(self) -> None:
        with pytest.raises(
            AcquisitionContextError, match="keeps no training targets"
        ) as caught:
            observedOutcomes(fake(), POINTS)

        assert caught.value.field_path == "surrogate.model"
        assert caught.value.component == "acquisition build context"
        assert caught.value.suggestion

    def test_targets_that_are_not_a_tensor_are_refused(self) -> None:
        with pytest.raises(AcquisitionContextError, match="keeps no training targets"):
            observedOutcomes(fake(train_targets=[1.0, 2.0]), POINTS)

    def test_targets_that_do_not_fit_the_points_are_refused(self) -> None:
        held = fake(train_targets=torch.zeros(5))

        with pytest.raises(AcquisitionContextError, match="6 observation") as caught:
            observedOutcomes(held, POINTS)

        assert caught.value.field_path == "surrogate.model"

    def test_targets_that_do_not_fit_the_outputs_are_refused(self) -> None:
        held = fake(num_outputs=3, train_targets=torch.zeros(2, 6))

        with pytest.raises(AcquisitionContextError, match="3 output"):
            observedOutcomes(held, POINTS)

    def test_several_outputs_whose_targets_are_not_a_matrix_are_refused(self) -> None:
        # Several outputs are a batch of vectors, `(m, n)`: a deeper batch is not one set of
        # observations.
        held = fake(num_outputs=2, train_targets=torch.zeros(1, 2, 6))

        with pytest.raises(AcquisitionContextError, match=r"shape \(1, 2, 6\)"):
            observedOutcomes(held, POINTS)

    def test_an_outcome_transform_that_cannot_be_undone_is_refused(self) -> None:
        class Stubborn:
            def untransform(self, outcomes: Tensor) -> tuple[Tensor, None]:
                raise RuntimeError("the statistics were never learned")

        held = fake(train_targets=torch.zeros(6), outcome_transform=Stubborn())

        with pytest.raises(AcquisitionContextError, match="never learned") as caught:
            observedOutcomes(held, POINTS)

        assert isinstance(caught.value.__cause__, RuntimeError)
        assert "Stubborn" in caught.value.message

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_a_target_that_is_not_finite_is_refused(self, value: float) -> None:
        targets = torch.ones(6)
        targets[2] = value

        with pytest.raises(AcquisitionContextError, match="not finite") as caught:
            observedOutcomes(fake(train_targets=targets), POINTS)

        assert caught.value.field_path == "surrogate.model"
