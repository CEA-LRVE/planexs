"""The label that a posterior band gives a candidate against a level."""

from __future__ import annotations

from typing import Literal


def levelSetLabel(
    lower: float, upper: float, latent_level: float
) -> Literal["above", "below", "uncertain"]:
    """Says which side of a level a candidate is on, given its posterior band.

    The rule of the level-set estimate: a candidate is above the level when its whole band lies
    above it, below when its whole band lies below it, and uncertain when the band holds it.
    The comparisons are strict, so a band that ends exactly at the level holds it: a candidate
    is only called above or below when the model rules the level out. It is one function, and
    the analysis that labels the candidates and the result that checks the labels both read
    it, so that what is stored and what is checked cannot differ.

    Args:
        lower: The lower end of the band.
        upper: The upper end of the band.
        latent_level: The level on the same scale as the band.

    Returns:
        `"above"` if `lower` is above the level, `"below"` if `upper` is below it,
        `"uncertain"` otherwise.
    """
    if lower > latent_level:
        return "above"
    if upper < latent_level:
        return "below"
    return "uncertain"
