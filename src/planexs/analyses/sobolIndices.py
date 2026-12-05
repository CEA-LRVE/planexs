"""The Sobol indices of a function, estimated from the values that a Saltelli scheme gives."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def sobolIndices(
    f_a: NDArray[np.float64], f_b: NDArray[np.float64], f_ab: NDArray[np.float64]
) -> tuple[float, NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """The variance of a function and the first-order and total-order Sobol indices of each of
    its inputs, from its values at the points of a Saltelli scheme (specification 5.10, FR6).

    The scheme takes two independent samples `A` and `B` of `N` points of the inputs, and, for
    each input `i`, the sample `AB_i` made of `A` with the column of input `i` taken from `B`.
    The caller evaluates the function at every point; this function turns the values into
    indices. With `f_A`, `f_B` and `f_AB_i` the values at the three samples:

    - `V` is the sample variance of `f_A` and `f_B` taken together (with `2N - 1` degrees of
      freedom);
    - the first-order index of input `i`, the share of `V` that input `i` explains on its own,
      is `S_i = mean(f_B * (f_AB_i - f_A)) / V` (Saltelli et al., 2010);
    - the total-order index, the share of `V` that remains if the other inputs were known,
      which counts the interactions of input `i` with the others, is
      `ST_i = mean((f_A - f_AB_i) ** 2) / (2 * V)` (Jansen, 1999).

    The indices are estimates, and they are not clipped: sampling error can put a first-order
    index slightly below 0 (typically for an input that does not matter) or an index slightly
    above 1, and hiding that would hide the size of the error. If the function is constant over
    the sample, `V` is 0 and the shares of a variance that does not exist are undefined: the
    indices are then `None`.

    Args:
        f_a: The values at `A`, shape `(N,)`.
        f_b: The values at `B`, shape `(N,)`.
        f_ab: The values at the `AB_i`, shape `(d, N)`, one row for each input.

    Returns:
        The variance `V`, the first-order indices (shape `(d,)`) and the total-order indices
        (shape `(d,)`), the last two `None` when `V` is 0.

    Raises:
        ValueError: if the shapes do not fit, there are fewer than 2 points, or a value is not
            finite.
    """
    if f_a.ndim != 1 or f_b.shape != f_a.shape:
        raise ValueError(
            f"f_a and f_b must be vectors of the same length, but their shapes are "
            f"{f_a.shape} and {f_b.shape}"
        )
    if f_ab.ndim != 2 or f_ab.shape[1] != f_a.shape[0]:
        raise ValueError(
            f"f_ab must have one row of {f_a.shape[0]} values for each input, but its shape "
            f"is {f_ab.shape}"
        )
    if f_a.shape[0] < 2:
        raise ValueError(
            f"At least 2 points are needed to estimate a variance, got {f_a.shape[0]}"
        )
    if not (np.isfinite(f_a).all() and np.isfinite(f_b).all() and np.isfinite(f_ab).all()):
        raise ValueError("The values of the function must all be finite")
    variance = float(np.var(np.concatenate([f_a, f_b]), ddof=1))
    if not variance > 0.0:
        return variance, None, None
    first = np.mean(f_b * (f_ab - f_a), axis=1) / variance
    total = np.mean((f_a - f_ab) ** 2, axis=1) / (2 * variance)
    return variance, first, total
