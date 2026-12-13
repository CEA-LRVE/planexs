"""The `optimize_v1` goal: optimize one or several outcomes."""

from __future__ import annotations

from typing import Any

from planexs.domain.Problem import Problem
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.goals.optimizeRecipes import optimizeRecipes
from planexs.goals.registerGoal import registerGoal

# The capability tags of this goal. They are written once here, for the registry entry and for
# the narrowing of an instance below to agree, and are registered in the vocabulary by
# `goalRegistry` (specification 5.12).
_OPTIMIZE = "goal:optimize"
_SINGLE = "objectives:single"
_MULTI = "objectives:multi"
_OUTCOME_CONSTRAINTS = "outcome_constraints:supported"


@registerGoal(
    "optimize_v1",
    config=OptimizeGoalConfig,
    description="Optimize one or several outcomes, each with a direction.",
    needs=frozenset({_OUTCOME_CONSTRAINTS}),
    supports=frozenset({_OPTIMIZE, _SINGLE, _MULTI}),
)
class OptimizeGoal(AbstractGoal[OptimizeGoalConfig]):
    """Optimize one or several outcomes, each with a direction (specification 5.7, FR2, FR15).

    The goal says what is wanted and computes nothing (ADR-0013). Acquisitions and analyses
    read its configuration (`OptimizeGoalConfig`): the outcomes and their directions, the
    scalarizing weights and the limits on observed outcomes. It takes over the roles that
    `LegacyObjective`, `LegacyMetric` and `LegacyOutcomeConstraint` had in the legacy
    layer.

    **Capability tags.** The registry entry declares the union of what any configuration can
    state, and an instance narrows it to its own configuration:

    - it always supports `goal:optimize`;
    - it supports `objectives:single` for one outcome, and for several outcomes that `weights`
      turns into one scalar preference, as `toAxOptimizationConfig` made a weighted sum of
      them for Ax and `AlphaAcquisitionStrategy` handled them with its single-objective
      acquisition;
    - it supports `objectives:multi` for several outcomes with no weights, a Pareto problem;
    - it needs `outcome_constraints:supported`, which an acquisition supports, if and only if
      it has at least one outcome constraint, so that an acquisition that cannot enforce one is
      refused when the study is built and not discovered in the middle of a run (specification
      3.6). The legacy layer only logged a warning that it did not enforce them.

    **Recipes.** It proposes two policies, in order of preference, for a caller who gives none
    (`recipes`, below): the composed policy with a Sobol design, a single-task GP, the mixed
    optimizer and, as its acquisition, noisy expected improvement for one objective or noisy
    expected hypervolume improvement for several unweighted ones. The goal proposes both
    whatever it states, and the capability tags choose between them when the study is built:
    the first acquisition needs `objectives:single` and the second `objectives:multi`, of which
    the goal supports one. The numbers, the size of the initial design, are the `recipe`
    setting of the configuration and not the code of the recipe.

    **Default analysis.** For one scalar objective, the best point that was observed
    (`best_observed_v1`; `defaultAnalyses`, below): it reads the trials and needs no model, so
    it answers whatever policy drives the study. For several unweighted objectives the answer
    is a Pareto front, which is not written yet (roadmap task P7-03), and the goal proposes no
    analysis for them until it is.
    """

    @property
    def supports(self) -> frozenset[str]:
        """The tags this goal supports, for its own configuration: `goal:optimize` and the
        objectives tag that fits it (a lookup and a count: cheap, snake_case).

        Returns:
            `goal:optimize` and `objectives:single` or `objectives:multi`, never both. Only
            tags that the registry entry declares.
        """
        objectives = _SINGLE if self._isScalar() else _MULTI
        return super().supports & frozenset({_OPTIMIZE, objectives})

    @property
    def needs(self) -> frozenset[str]:
        """The tags this goal needs some participant to support, for its own configuration:
        `outcome_constraints:supported` only when it has outcome constraints (a lookup and a
        truth test: cheap, snake_case).

        Returns:
            The tag, or an empty set for a goal with no outcome constraint. Only tags that the
            registry entry declares.
        """
        if not self.config.outcome_constraints:
            return frozenset()
        return super().needs & frozenset({_OUTCOME_CONSTRAINTS})

    def validateAgainst(self, problem: Problem) -> None:
        """Checks that every outcome the goal names exists in `problem` and is of an accepted
        kind.

        The outcomes to optimize are checked first, in the order written, and then the
        outcomes of the constraints, in the order written. The kinds accepted are the
        `outcome_kinds` of the configuration. That the weights match the outcomes, and that a
        bound is finite, are checked when the configuration is built and not here.

        Args:
            problem: What can be varied and what is measured.

        Raises:
            ConfigError: if an outcome is not one of the problem's, or its kind is not accepted
                (a binary label has no direction). The message names the goal, the field of its
                configuration that is at fault (`outcomes.<name>` or
                `outcome_constraints[<position>].outcome`) and a way to fix it.
        """
        kinds = self.config.outcome_kinds
        for name in self.config.outcomes:
            self.requireOutcome(problem, name, field_path=f"outcomes.{name}", kinds=kinds)
        for position, constraint in enumerate(self.config.outcome_constraints):
            self.requireOutcome(
                problem,
                constraint.outcome,
                field_path=f"outcome_constraints[{position}].outcome",
                kinds=kinds,
            )

    def recipes(self, problem: Problem) -> list[dict[str, Any]]:
        """The policies this goal proposes for `problem`, in order of preference: the composed
        policy with noisy expected improvement, then the one with noisy expected hypervolume
        improvement.

        The goal does not pick between the two: it does not check compatibility, and the study
        keeps the first recipe whose components are compatible with the problem and with this
        goal, which is the one that fits the objectives (`chooseRecipe`).

        Args:
            problem: The problem the study is built for. The size of the initial design grows
                with the number of its parameters that are searched.

        Returns:
            Two new dictionaries, each a complete configuration of the `composed_v1` policy,
            written with the numbers of `config.recipe`.
        """
        return optimizeRecipes(problem, self.config.recipe)

    def defaultAnalyses(self) -> list[dict[str, Any]]:
        """The analyses that answer this goal: the best observed point, for a scalar objective.

        It needs no surrogate, so a study driven by random search can run it. The best
        point judged by a model, `best_posterior_mean_v1`, is not a default: it needs a
        surrogate, which an opaque policy does not have, and a caller who wants it lists it.
        Several unweighted objectives are a Pareto problem, whose analysis is not written yet
        (roadmap task P7-03), so for them the goal proposes none.

        Returns:
            A list of one new dictionary, `{"type": "best_observed_v1"}`, for one outcome or
            for outcomes that `weights` turns into one preference, and an empty list for a
            Pareto problem.
        """
        return [{"type": "best_observed_v1"}] if self._isScalar() else []

    def _isScalar(self) -> bool:
        """Whether the goal has one scalar objective: one outcome, or several that `weights`
        combines into one preference.

        Returns:
            `True` for one outcome or for weighted outcomes, `False` for a Pareto problem.
        """
        return len(self.config.outcomes) == 1 or self.config.weights is not None
