"""The outcomes that a fitted native model was trained on, in their own units."""

from __future__ import annotations

from typing import Any, cast

import torch
from botorch.models.model import Model
from torch import Tensor

from planexs.acquisition.AcquisitionContextError import AcquisitionContextError

#: Who the errors of this module are about.
_COMPONENT = "acquisition build context"
_FIELD = "surrogate.model"


def observedOutcomes(model: Model, baseline: Tensor) -> Tensor:
    """The values that were observed at the training points of a fitted model, as the caller
    reported them (specification 5.8, 5.13).

    An acquisition that measures a candidate against the best value reached so far (the
    expected improvement) needs the observed values, and the build context holds none: the
    native model is what the policy really uses, and it holds the data it was fitted on, as it
    holds the inputs (`baselinePoints`). A model does not keep its targets as they were
    reported: it standardizes them, or takes their logarithm, when it is fitted, and its
    `train_targets` are in that space. This reads them and undoes the outcome transform of the
    model, so that the values are in the units of the outcomes, which is what a goal's
    directions, weights and bounds are stated in.

    BoTorch lays the targets of one output out as a vector (`n`) and those of several outputs
    as a batch with the outputs first (`m x n`): this reads both. It needs what an exact GP of
    the engine has, `train_targets` and `num_outputs`, and an `outcome_transform` with an
    `untransform` if the model has one. A model without them (an approximate GP, a list of
    models) is refused, and the error says so, so that a limit is declared and not found by an
    attribute error.

    Args:
        model: A fitted native model, in evaluation mode.
        baseline: The training inputs of the model (`baselinePoints`), shape `(n, d)`. They
            say how many observations there are, which every output must have a target for.

    Returns:
        A tensor of shape `(n, m)`: one row for each observed point, one column for each
        output of the model, in its order. Detached from the model, with its precision, on its
        device.

    Raises:
        AcquisitionContextError: if the model keeps no targets of the layout of its outputs,
            the outcome transform cannot be undone, or a value is not finite (specification
            8). The message names what is at fault.
    """
    targets = getattr(cast(Any, model), "train_targets", None)
    n_outputs = model.num_outputs
    if not isinstance(targets, Tensor):
        raise _fault(
            f"The model of the surrogate, a {type(model).__name__}, keeps no training "
            "targets, so the values that were observed cannot be read from it.",
            "use a surrogate whose native model keeps its training data, as an exact GP of "
            "the engine does",
        )
    # One output has the targets of one vector, several have a batch with the outputs first.
    # Anything else is left as it is, for the shape check below to refuse.
    if n_outputs == 1:
        outcomes = targets.reshape(-1, 1)
    elif targets.ndim == 2:
        outcomes = targets.t()
    else:
        outcomes = targets
    if tuple(outcomes.shape) != (baseline.shape[0], n_outputs):
        raise _fault(
            f"The training targets of the model have the shape {tuple(targets.shape)}, which "
            f"is not that of {baseline.shape[0]} observation(s) of {n_outputs} output(s).",
            "use a surrogate whose native model is trained on one set of points",
        )
    outcomes = outcomes.detach()
    transform = getattr(cast(Any, model), "outcome_transform", None)
    if transform is not None:
        try:
            with torch.no_grad():
                outcomes, _ = transform.untransform(outcomes)
        except Exception as error:
            raise _fault(
                f"The outcome transform of the model, a {type(transform).__name__}, cannot "
                f"bring the training targets back to their units: {error}",
                "use a surrogate whose outcome transform can be undone",
            ) from error
    if not bool(torch.isfinite(outcomes).all()):
        raise _fault(
            "The training targets of the model hold a value that is not finite (nan or an "
            "infinity) once they are brought back to their units.",
            "refit the surrogate on finite observations",
        )
    return outcomes


def _fault(message: str, suggestion: str) -> AcquisitionContextError:
    """Builds the error for a native model whose observed values cannot be read.

    Args:
        message: What is wrong.
        suggestion: How to fix it.

    Returns:
        The error, naming the context, the model and the way to fix it.
    """
    return AcquisitionContextError(
        message, component=_COMPONENT, field_path=_FIELD, suggestion=suggestion
    )
