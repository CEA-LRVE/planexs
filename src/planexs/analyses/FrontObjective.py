"""One objective of a Pareto front: an outcome and the direction it is optimized in."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from planexs.goals.OptimizeGoalConfig import Direction


class FrontObjective(BaseModel):
    """An outcome that a Pareto front trades off, and which way it is wanted (specification
    5.10; FR2).

    A `ParetoFrontResult` lists its objectives, so that a reader of a stored front knows what
    it is a front of: the point `(yield 5, cost 3)` is on the front of a goal that maximizes
    the yield and minimizes the cost, and is dominated for a goal that maximizes both. It is a
    part of the result, so it is frozen like it: no field can be assigned.

    Attributes:
        outcome: The name of the outcome, as the problem names it.
        direction: `"minimize"` or `"maximize"`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: str = Field(min_length=1)
    direction: Direction
