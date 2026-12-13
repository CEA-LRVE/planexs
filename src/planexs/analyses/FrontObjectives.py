"""The objectives of a multi-objective optimize goal, and the limits a point must meet."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, Self

from planexs.analyses.meetsOutcomeConstraints import meetsOutcomeConstraints
from planexs.analyses.requireOutcomesCovered import requireOutcomesCovered
from planexs.core.ConfigError import ConfigError
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.OptimizeGoalConfig import Direction, OptimizeGoalConfig
from planexs.goals.OutcomeConstraint import OutcomeConstraint


@dataclass(frozen=True, slots=True)
class FrontObjectives:
    """What a Pareto front is a front of, and which points it admits (specification 4, 5.7,
    5.10).

    A multi-objective optimize goal names several outcomes, each with a direction, and states
    no preference between them: it is a Pareto problem. This is the goal read for the analyses
    that answer it from values, the way `ScalarObjective` is for those that answer a scalar
    goal. The objectives are the goal's outcomes in the order it names them (an order that
    nothing depends on, as the goal says), each with its own direction, and the constraints are
    the goal's outcome constraints, when asked for.

    A point is admitted if it meets every outcome constraint that the objectives were built
    with. Which values are judged, observed or predicted, is the caller's choice: the
    objectives only compare numbers.

    It is built with `fromGoal`, and is frozen: nothing in it changes after it is made.

    Attributes:
        directions: The outcomes that the goal optimizes, each with its direction, in the
            order the goal names them.
        constraints: The outcome constraints that a point must meet, empty if there are none or
            if the objectives were built without them.
    """

    directions: tuple[tuple[str, Direction], ...]
    constraints: tuple[OutcomeConstraint, ...] = ()

    @classmethod
    def fromGoal(
        cls,
        goal: AbstractGoal[Any],
        *,
        component: str,
        use_outcome_constraints: bool,
    ) -> Self:
        """Reads the objectives, and the limits if asked, from a multi-objective optimize goal.

        Args:
            goal: The goal of the study.
            component: Who is asking, for the messages, in the form
                `"analysis 'pareto_front_v1'"`.
            use_outcome_constraints: Whether a point must also meet the outcome constraints of
                the goal. `False` leaves them out, and every point is admitted.

        Returns:
            The objectives.

        Raises:
            ConfigError: if the goal is not an optimize goal, it optimizes a single outcome,
                or it combines its outcomes into one scalar preference with weights: a Pareto
                front is the answer to a goal that has several outcomes and no preference
                between them.
        """
        config = goal.config
        if not isinstance(config, OptimizeGoalConfig):
            raise ConfigError(
                f"The {component} computes the Pareto front of the outcomes that a goal "
                f"optimizes, and the {goal.label} is not an optimize goal.",
                component=component,
                field_path="goal",
                suggestion="use an optimize goal with several outcomes, or an analysis that "
                "answers this goal",
            )
        if len(config.outcomes) < 2:  # one outcome is not a trade-off
            raise ConfigError(
                f"The goal optimizes one outcome, {next(iter(config.outcomes))!r}, so there "
                f"is a single best point and no trade-off between outcomes, and the "
                f"{component} computes the front of a trade-off.",
                component=component,
                field_path="goal.outcomes",
                suggestion="give the goal several outcomes, or use an analysis that answers "
                "a single-objective goal, such as 'best_observed_v1'",
            )
        if config.weights is not None:
            raise ConfigError(
                f"The goal combines its {len(config.outcomes)} outcomes "
                f"{list(config.outcomes)!r} into one scalar preference with weights, so it "
                f"has a single best point and no trade-off, and the {component} computes "
                "the front of a trade-off.",
                component=component,
                field_path="goal.weights",
                suggestion="remove the weights from the goal to ask for the trade-off, or use "
                "an analysis that answers a single-objective goal, such as 'best_observed_v1'",
            )
        constraints = tuple(config.outcome_constraints) if use_outcome_constraints else ()
        return cls(directions=tuple(config.outcomes.items()), constraints=constraints)

    def outcomesNeeded(self) -> tuple[str, ...]:
        """The outcomes whose values the objectives read: the optimized ones, then the
        constrained ones that are not optimized.

        Returns:
            The names, each once, in that order.
        """
        names = [name for name, _ in self.directions]
        names.extend(c.outcome for c in self.constraints)
        return tuple(dict.fromkeys(names))

    def requireCovered(
        self, available: Collection[str], *, component: str, covered_by: str
    ) -> None:
        """Checks that every outcome the objectives read is among those available.

        Args:
            available: The outcomes that exist where the values come from.
            component: Who is asking, for the message.
            covered_by: What the outcomes come from, for the message: `"the problem"` or
                `"the surrogate"`.

        Raises:
            ConfigError: if an outcome that the goal optimizes or constrains is missing. The
                message names it and lists those that exist.
        """
        requireOutcomesCovered(
            self.outcomesNeeded(), available, component=component, covered_by=covered_by
        )

    def signed(self, values: Mapping[str, float]) -> tuple[float, ...]:
        """The objective values of a point with every objective turned into a maximization: a
        minimized outcome is negated, so that a higher number is always a better one.

        Args:
            values: The value of each outcome at the point. It must hold every optimized
                outcome.

        Returns:
            One number for each objective, in the order of `directions`.
        """
        return tuple(
            -values[name] if direction == "minimize" else values[name]
            for name, direction in self.directions
        )

    def isFeasible(self, values: Mapping[str, float]) -> bool:
        """Whether a point meets every outcome constraint.

        Args:
            values: The value of each outcome at the point. It must hold every constrained
                outcome.

        Returns:
            `True` if every constraint holds (a bound itself is met), and also if there is no
            constraint.
        """
        return meetsOutcomeConstraints(self.constraints, values)
