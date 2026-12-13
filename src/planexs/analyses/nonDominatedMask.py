"""Which of a list of points are not dominated by another."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from botorch.utils.multi_objective.pareto import is_non_dominated


def nonDominatedMask(values: Sequence[Sequence[float]]) -> tuple[bool, ...]:
    """Says, for each point, whether no other point dominates it (specification 5.10, FR2).

    Every objective is maximized: a point `p` dominates a point `q` when `p` is at least as
    good as `q` in every objective and strictly better in at least one. A minimized objective
    is the caller's to negate first (`FrontObjectives.signed`). The test is exact: it compares
    the numbers as they are, with no tolerance, so it never merges two points that differ.

    **Ties.** Two points with exactly the same values do not dominate each other, so they are
    either both on the front or both off it. BoTorch's `is_non_dominated` keeps only the first
    of a group of duplicates unless it is told not to (`deduplicate`), which would hide a
    trial that measured exactly what an earlier one did, so the duplicates are kept here: which
    of equals to prefer is the reader's choice and not a hidden rule (specification 3.4).

    The points are compared as `float64`, the type of a Python float, so that the comparison
    sees exactly the numbers the caller holds. This is not the precision of a fit (the runtime
    setting): nothing is computed here, and a coarser type would merge points that differ.

    Args:
        values: One row for each point, each with the same number of objectives, all finite.

    Returns:
        One flag for each point, in the same order: `True` if no other point dominates it.
        Empty for no point.
    """
    if not values:
        return ()
    matrix = torch.tensor(values, dtype=torch.double)
    mask = is_non_dominated(matrix, maximize=True, deduplicate=False)
    return tuple(bool(flag) for flag in mask.tolist())
