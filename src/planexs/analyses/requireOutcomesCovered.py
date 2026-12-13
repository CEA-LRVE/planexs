"""Checks that the outcomes an analysis reads exist where the values come from."""

from __future__ import annotations

from collections.abc import Collection

from planexs.core.ConfigError import ConfigError


def requireOutcomesCovered(
    needed: Collection[str],
    available: Collection[str],
    *,
    component: str,
    covered_by: str,
) -> None:
    """Checks that every outcome that a goal optimizes or constrains is among those available.

    The analyses that answer an optimize goal read the values of some outcomes, from the trials
    or from the surrogate. A goal that names an outcome that the source of the values does not
    hold is a mistake that is better named than met as a missing key.

    Args:
        needed: The outcomes the analysis reads.
        available: The outcomes that exist where the values come from.
        component: Who is asking, for the message, in the form
            `"analysis 'best_observed_v1'"`.
        covered_by: What the outcomes come from, for the message: `"the problem"` or
            `"the surrogate"`.

    Raises:
        ConfigError: if an outcome that is needed is missing. The message names the missing
            outcomes and lists those that exist.
    """
    missing = [name for name in needed if name not in available]
    if missing:
        raise ConfigError(
            f"The goal optimizes or constrains the outcomes {missing!r}, which "
            f"{covered_by} does not cover. It covers: "
            f"{', '.join(map(repr, available)) or 'none'}.",
            component=component,
            field_path="goal.outcomes",
            suggestion=f"use {covered_by} that covers every outcome of the goal, or "
            "change the goal",
        )
