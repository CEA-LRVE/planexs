"""The scalar objective of an optimize goal, and the limits a point must meet to answer it."""

from __future__ import annotations

import operator
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, Self

from planexs.core.ConfigError import ConfigError
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.goals.OutcomeConstraint import OutcomeConstraint

#: What each comparator of an outcome constraint says about a value and its bound.
_COMPARATORS = {"<=": operator.le, ">=": operator.ge}


@dataclass(frozen=True, slots=True)
class ScalarObjective:
    """How an optimize goal ranks points, and which points it admits (specification 4, 5.7).

    The objective is the weighted sum of the outcomes that the goal optimizes, each taken in
    its own direction: a minimized outcome gets a negative coefficient, so that a higher score
    always means a better point. The weights are the goal's own, keyed by outcome name, and
    one outcome with no weights counts once. It is the same objective that the acquisitions
    score (`objectiveWeights`), read here without the tensors, for the analyses that answer
    the goal from values: a best point has to be the point that the search was looking for.

    A point is admitted if it meets every outcome constraint of the goal that the objective
    was built with. Which values are judged, observed or predicted, is the caller's choice:
    the objective only compares numbers.

    It is built with `fromGoal`, and is frozen: nothing in it changes after it is made.

    Attributes:
        coefficients: The outcomes that the goal optimizes, each with its signed weight, in the
            order the goal names them.
        constraints: The outcome constraints that a point must meet, empty if there are none or
            if the objective was built without them.
    """

    coefficients: tuple[tuple[str, float], ...]
    constraints: tuple[OutcomeConstraint, ...] = ()

    @classmethod
    def fromGoal(
        cls,
        goal: AbstractGoal[Any],
        *,
        component: str,
        use_outcome_constraints: bool,
    ) -> Self:
        """Reads the objective, and the limits if asked, from an optimize goal.

        Args:
            goal: The goal of the study.
            component: Who is asking, for the messages, in the form
                `"analysis 'best_observed_v1'"`.
            use_outcome_constraints: Whether a point must also meet the outcome constraints of
                the goal. `False` leaves them out, and every point is admitted.

        Returns:
            The objective.

        Raises:
            ConfigError: if the goal is not an optimize goal, or it optimizes several outcomes
                with no weights, which is a Pareto problem with no single best point.
        """
        config = goal.config
        if not isinstance(config, OptimizeGoalConfig):
            raise ConfigError(
                f"The {component} ranks points by the value of one objective, and the "
                f"{goal.label} is not an optimize goal.",
                component=component,
                field_path="goal",
                suggestion="use an optimize goal, or an analysis that answers this goal",
            )
        if len(config.outcomes) > 1 and config.weights is None:
            raise ConfigError(
                f"The goal optimizes {len(config.outcomes)} outcomes "
                f"{list(config.outcomes)!r} with no weights: that is a Pareto problem, which "
                f"has no single best point, and the {component} ranks points by one scalar "
                "objective.",
                component=component,
                field_path="goal.weights",
                suggestion="give a weight to each outcome of the goal, or use an analysis "
                "that answers a Pareto problem",
            )
        coefficients: list[tuple[str, float]] = []
        for outcome, direction in config.outcomes.items():
            weight = 1.0 if config.weights is None else config.weights[outcome]
            coefficients.append((outcome, -weight if direction == "minimize" else weight))
        constraints = tuple(config.outcome_constraints) if use_outcome_constraints else ()
        return cls(coefficients=tuple(coefficients), constraints=constraints)

    def outcomesNeeded(self) -> tuple[str, ...]:
        """The outcomes whose values the objective reads: the optimized ones, then the
        constrained ones that are not optimized.

        Returns:
            The names, each once, in that order.
        """
        names = [name for name, _ in self.coefficients]
        names.extend(c.outcome for c in self.constraints)
        return tuple(dict.fromkeys(names))

    def requireCovered(
        self, available: Collection[str], *, component: str, covered_by: str
    ) -> None:
        """Checks that every outcome the objective reads is among those available.

        Args:
            available: The outcomes that exist where the values come from.
            component: Who is asking, for the message.
            covered_by: What the outcomes come from, for the message: `"the problem"` or
                `"the surrogate"`.

        Raises:
            ConfigError: if an outcome that the goal optimizes or constrains is missing. The
                message names it and lists those that exist.
        """
        missing = [name for name in self.outcomesNeeded() if name not in available]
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

    def score(self, values: Mapping[str, float]) -> float:
        """The value of a point for the goal: the weighted sum of its outcomes, each in its
        own direction. A higher score is a better point.

        Args:
            values: The value of each outcome at the point. It must hold every optimized
                outcome.

        Returns:
            The score. For one minimized outcome it is minus the value.
        """
        return sum(coefficient * values[name] for name, coefficient in self.coefficients)

    def isFeasible(self, values: Mapping[str, float]) -> bool:
        """Whether a point meets every outcome constraint.

        Args:
            values: The value of each outcome at the point. It must hold every constrained
                outcome.

        Returns:
            `True` if every constraint holds (a bound itself is met: `<=` and `>=` are not
            strict), and also if there is no constraint.
        """
        return all(
            _COMPARATORS[constraint.comparator](values[constraint.outcome], constraint.bound)
            for constraint in self.constraints
        )
