"""Checks a set of encoded points against the encoder they are encoded with."""

from __future__ import annotations

import torch
from torch import Tensor

from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.optimizers.OptimizerError import OptimizerError


def checkedPoints(
    field: str, points: object, encoder: SearchSpaceEncoder, *, component: str
) -> Tensor:
    """Checks that `points` is a well-formed set of encoded points.

    It is the one check of the optimizers layer for a set of points, and it is used twice: for
    the pending points that an `OptimizerContext` is built with, and for the points that an
    optimizer returns, so that both are held to the same rules and reported in the same words
    (specification 3.6). The rules are those of the acquisition layer for its own sets: a
    tensor of shape `(n, d)` with `d` the encoder's columns, in the precision of the encoder
    (BoTorch refuses to mix precisions), holding finite values in `[0, 1]` (specification 8:
    non-finite values never propagate silently).

    Args:
        field: The name of the field that holds the points, for the errors.
        points: The candidate set.
        encoder: The encoder that the points are encoded with.
        component: Who the errors are about, for example `optimizer context`.

    Returns:
        The points, unchanged (not copied).

    Raises:
        OptimizerError: if `points` is not a tensor of shape `(n, d)` in the precision of the
            encoder, holds a value that is not finite, or lies outside the unit cube. The
            message names the field and says how to fix it.
    """
    if not isinstance(points, Tensor):
        raise _fault(
            component,
            field,
            f"{field} must be a tensor; got {type(points).__name__}.",
            "encode the points with SearchSpaceEncoder.encodeParameters and stack the rows",
        )
    columns = encoder.n_columns
    if points.ndim != 2 or points.shape[1] != columns:
        raise _fault(
            component,
            field,
            f"{field} must have shape (n, {columns}), one column per encoded column of the "
            f"encoder; got {tuple(points.shape)}.",
            "encode each parameterization with SearchSpaceEncoder.encodeParameters and stack "
            "the rows",
        )
    if points.dtype != encoder.dtype:
        raise _fault(
            component,
            field,
            f"{field} has the dtype {points.dtype}, but the encoder works in {encoder.dtype}: "
            "BoTorch does not mix precisions.",
            f"convert it with .to({encoder.dtype})",
        )
    if not bool(torch.isfinite(points).all()):
        raise _fault(
            component,
            field,
            f"{field} holds a value that is not finite (nan or an infinity).",
            "check how the points were drawn, optimized or encoded",
        )
    if bool(((points < 0.0) | (points > 1.0)).any()):
        raise _fault(
            component,
            field,
            f"{field} holds a value outside [0, 1]: optimizers work on the encoding of the "
            "search space, in the unit cube, and not on natural values.",
            "keep the search inside SearchSpaceEncoder.unit_bounds, and snap the points with "
            "SearchSpaceEncoder.snapColumns",
        )
    return points


def _fault(component: str, field: str, message: str, suggestion: str) -> OptimizerError:
    """Builds the error for one malformed set of points.

    Args:
        component: Who the error is about.
        field: The name of the field that is at fault.
        message: What is wrong.
        suggestion: How to fix it.

    Returns:
        The error, naming the component, the field and the way to fix it.
    """
    return OptimizerError(
        message, component=component, field_path=field, suggestion=suggestion
    )
