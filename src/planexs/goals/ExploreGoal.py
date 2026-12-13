"""The goal of learning outcomes as well as possible, with no direction."""

from __future__ import annotations

from typing import Any

from planexs.domain.Problem import Problem
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.goals.exploreRecipes import exploreRecipes
from planexs.goals.registerGoal import registerGoal


@registerGoal(
    "explore_v1",
    config=ExploreGoalConfig,
    description="Learn the outcomes as well as possible, with no direction (FR21).",
    supports=frozenset({"goal:explore"}),
)
class ExploreGoal(AbstractGoal[ExploreGoalConfig]):
    """Learn the named outcomes as well as possible, with no direction (specification 5.7).

    Nothing is maximized, minimized or searched for: the aim is a surrogate that is accurate
    over the whole search space, which is active learning (UC-6). The goal names the outcomes
    to learn and, by default, names all of them.

    Like every goal it computes nothing (ADR-0013): it holds the names, which the acquisitions
    and the analyses of an exploration read through `effectiveOutcomes`, and it declares
    `goal:explore`, which an exploration acquisition needs.

    **Recipe.** It proposes one policy for a caller who gives none (`recipes`, below): the
    composed policy with a Sobol design, the single-task GP, the negative integrated variance
    and the mixed optimizer. The Gaussian process models continuous outcomes only, so the
    recipe serves a problem whose outcomes are all continuous, and for any other the study is
    refused with a message that says what is missing, since a recipe is never changed to fit.
    The numbers, the size of the initial design, are the `recipe` setting of the configuration
    and not the code of the recipe.

    **Default analysis.** What an exploration produces is a model, so the analysis that
    answers it is a check of how well the model has learned: the leave-one-out diagnostics
    (`loo_cross_validation_v1`; `defaultAnalyses`, below). Parameter importance is not a
    default, because it cannot be computed on a search space that has constraints, and a
    default that fails on a valid study is worse than none; a caller who wants it lists it.

    What the configuration cannot say, because it depends on the problem, is checked in
    `validateAgainst`: every outcome that is named must be an outcome of the problem. Any
    kind of outcome can be learned, so the kind is not checked.
    """

    def validateAgainst(self, problem: Problem) -> None:
        """Checks that every outcome the goal names is an outcome of the problem.

        Args:
            problem: What can be varied and what is measured.

        Raises:
            ConfigError: if a name is not an outcome of the problem. The error names the goal,
                the field at fault (`outcomes[i]`, the position of the name) and the outcomes
                the problem does have.
        """
        self.effectiveOutcomes(problem)

    def recipes(self, problem: Problem) -> list[dict[str, Any]]:
        """The policies this goal proposes for `problem`: the composed policy with the
        negative integrated variance, and nothing after it.

        The goal does not check compatibility: the study resolves the recipe against the
        problem and the goal (`chooseRecipe`), and refuses it if its components cannot serve
        them.

        Args:
            problem: The problem the study is built for. The size of the initial design grows
                with the number of its parameters that are searched.

        Returns:
            A list of one new dictionary, a complete configuration of the `composed_v1`
            policy, written with the numbers of `config.recipe`.
        """
        return exploreRecipes(problem, self.config.recipe)

    def defaultAnalyses(self) -> list[dict[str, Any]]:
        """The analyses that answer this goal: the leave-one-out diagnostics of the model that
        the exploration has learned.

        They need a surrogate that has an exact Gaussian posterior, which the recipe of this
        goal has, and the study checks that its components can supply one before the analysis
        runs.

        Returns:
            A list of one new dictionary, `{"type": "loo_cross_validation_v1"}`, whose
            settings are the defaults of the analysis' own schema.
        """
        return [{"type": "loo_cross_validation_v1"}]

    def effectiveOutcomes(self, problem: Problem) -> tuple[str, ...]:
        """The names of the outcomes to learn, once the goal is checked against `problem`.

        They are the `outcomes` of the configuration in the order given, and when there are
        none, which means all, the outcomes of the problem in the order of the problem. It is
        a method and not a property because the default depends on the problem
        (specification 10.2).

        Args:
            problem: The problem the goal is used with.

        Returns:
            The names, at least one, each once.

        Raises:
            ConfigError: for any of the reasons `validateAgainst` lists.
        """
        names = self.config.outcomes
        if names is None:
            return tuple(outcome.name for outcome in problem.outcomes)
        for position, name in enumerate(names):
            self.requireOutcome(problem, name, field_path=f"outcomes[{position}]")
        return tuple(names)
