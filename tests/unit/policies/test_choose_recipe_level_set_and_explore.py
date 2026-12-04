"""Unit tests for which recipe `chooseRecipe` takes for the level-set and explore goals
(roadmap task P6-08, specification 5.7, 5.9, FR20, FR21).

The recipes are the real ones of the goals, resolved over the real components of the earlier
phases behind the fake `composed_v1` entry of the `kinds` fixture (which stands for the real
composed policy, as `conftest.py` says). The choice itself, first compatible and skip the
incompatible, is tested with the optimize goal in `test_choose_recipe.py`; here the point is
that each goal and each kind of outcome ends at the expected recipe, and that a level set of
a binary outcome never ends at the exact Gaussian process.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from resolution_cases import outcomesOf, problemOf

import planexs.acquisition
import planexs.designs
import planexs.goals
import planexs.optimizers
import planexs.policies
import planexs.surrogates  # noqa: F401  importing the packages registers the components
from planexs import Boolean, Categorical, Integer, LinearConstraint, NonlinearConstraint, Real
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.domain.Problem import Problem
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.goals.LevelSetGoal import LevelSetGoal
from planexs.goals.LevelSetGoalConfig import LevelSetGoalConfig
from planexs.policies.chooseRecipe import chooseRecipe
from planexs.policies.ChosenRecipe import ChosenRecipe
from planexs.policies.ComposedPolicy import ComposedPolicy
from planexs.policies.resolvePolicy import resolvePolicy

ENCODER = EncoderConfig()
GP = "single_task_gp_v1"
CLASSIFIER = "variational_gp_classifier_v1"


def levelSet(outcome: str = "y", **fields: Any) -> LevelSetGoal:
    """A level-set goal on an outcome, at the level 0.5 unless the fields say otherwise."""
    return LevelSetGoal(LevelSetGoalConfig(**{"outcome": outcome, "level": 0.5, **fields}))


def explore(**fields: Any) -> ExploreGoal:
    """An explore goal, over all the outcomes unless the fields name some."""
    return ExploreGoal(ExploreGoalConfig(**fields))


def binary() -> Problem:
    """A problem whose only outcome is a binary label, `phase`."""
    return problemOf(outcomes=outcomesOf("phase", type="binary"))


def choose(goal: AbstractGoal[Any], problem: Problem) -> ChosenRecipe:
    """Chooses a recipe for a goal and a problem."""
    return chooseRecipe(goal, problem, encoder=ENCODER)


def resolvedOf(chosen: ChosenRecipe) -> dict[str, Any]:
    """The resolved configuration of the policy that was chosen."""
    return toResolvedConfig(chosen.policy.config)


class OnlyTheExactGP(LevelSetGoal):
    """A level-set goal that proposes its exact-GP recipe and nothing else, as a goal would
    that chose its recipe itself and not by compatibility."""

    def recipes(self, problem: Problem) -> list[dict[str, Any]]:
        """The first recipe of the level-set goal."""
        return super().recipes(problem)[:1]


MIXED = [Real("x", 0.0, 1.0), Categorical("kind", ["a", "b", "c"])]
LINEAR = LinearConstraint({"x": 1.0, "w": 1.0}, 1.0, "<=")
BOX = [Real("x", 0.0, 1.0), Real("w", 0.0, 1.0)]

CASES: list[Any] = [
    pytest.param(problemOf(), levelSet("y"), 0, GP, "straddle_v1", id="level set, continuous"),
    pytest.param(
        problemOf(outcomes=outcomesOf("y", "z")),
        levelSet("y"),
        0,
        GP,
        "straddle_v1",
        id="level set, continuous with another continuous outcome",
    ),
    pytest.param(
        problemOf(MIXED),
        levelSet("y"),
        0,
        GP,
        "straddle_v1",
        id="level set, continuous, mixed",
    ),
    pytest.param(
        problemOf([Integer("n", 1, 9), Boolean("flag")]),
        levelSet("y"),
        0,
        GP,
        "straddle_v1",
        id="level set, continuous, integer and boolean",
    ),
    pytest.param(
        problemOf(BOX, constraints=[LINEAR]),
        levelSet("y"),
        0,
        GP,
        "straddle_v1",
        id="level set, continuous, linear constraint",
    ),
    pytest.param(
        problemOf(BOX, constraints=[NonlinearConstraint("x * w", ">=", 0.1)]),
        levelSet("y"),
        0,
        GP,
        "straddle_v1",
        id="level set, continuous, nonlinear constraint",
    ),
    pytest.param(
        binary(),
        levelSet("phase", level=None),
        1,
        CLASSIFIER,
        "straddle_v1",
        id="level set, binary, default level",
    ),
    pytest.param(
        binary(),
        levelSet("phase", level=0.3),
        1,
        CLASSIFIER,
        "straddle_v1",
        id="level set, binary, given level",
    ),
    pytest.param(
        problemOf(MIXED, outcomes=outcomesOf("phase", type="binary")),
        levelSet("phase", level=None),
        1,
        CLASSIFIER,
        "straddle_v1",
        id="level set, binary, mixed",
    ),
    pytest.param(
        problemOf(BOX, constraints=[LINEAR], outcomes=outcomesOf("phase", type="binary")),
        levelSet("phase", level=None),
        1,
        CLASSIFIER,
        "straddle_v1",
        id="level set, binary, linear constraint",
    ),
    pytest.param(
        problemOf(), explore(), 0, GP, "neg_integrated_variance_v1", id="explore, one outcome"
    ),
    pytest.param(
        problemOf(outcomes=outcomesOf("y", "z")),
        explore(),
        0,
        GP,
        "neg_integrated_variance_v1",
        id="explore, all of two outcomes",
    ),
    pytest.param(
        problemOf(outcomes=outcomesOf("y", "z")),
        explore(outcomes=["z"]),
        0,
        GP,
        "neg_integrated_variance_v1",
        id="explore, one of two outcomes",
    ),
    pytest.param(
        problemOf(MIXED), explore(), 0, GP, "neg_integrated_variance_v1", id="explore, mixed"
    ),
    pytest.param(
        problemOf(BOX, constraints=[LINEAR]),
        explore(),
        0,
        GP,
        "neg_integrated_variance_v1",
        id="explore, linear constraint",
    ),
]


@pytest.mark.usefixtures("kinds")
class TestEachGoalAndOutcomeKindPicksTheExpectedRecipe:
    @pytest.mark.parametrize(
        ("problem", "goal", "position", "surrogate", "acquisition"), CASES
    )
    def test_the_expected_recipe_is_chosen(
        self,
        problem: Problem,
        goal: AbstractGoal[Any],
        position: int,
        surrogate: str,
        acquisition: str,
    ) -> None:
        resolved = resolvedOf(choose(goal, problem))

        assert resolved["surrogate"]["type"] == surrogate
        assert resolved["acquisition"]["type"] == acquisition
        assert choose(goal, problem).position == position

    @pytest.mark.parametrize(
        ("problem", "goal", "position", "surrogate", "acquisition"), CASES
    )
    def test_the_policy_is_the_composed_one_over_the_components_of_the_card(
        self,
        problem: Problem,
        goal: AbstractGoal[Any],
        position: int,
        surrogate: str,
        acquisition: str,
    ) -> None:
        resolved = resolvedOf(choose(goal, problem))

        assert resolved["type"] == "composed_v1"
        assert resolved["design"]["type"] == "sobol_v1"
        assert resolved["acquisition_optimizer"]["type"] == "botorch_mixed_v1"

    def test_the_initial_design_is_sized_from_the_problem(self) -> None:
        problem = problemOf([Real(f"x{index}", 0.0, 1.0) for index in range(6)])

        for goal in (levelSet("y"), explore()):
            resolved = resolvedOf(choose(goal, problem))

            assert resolved["design"]["n_points"] == 12
            assert resolved["model_phase_start"] == 12

    def test_the_numbers_of_the_goal_reach_the_policy(self) -> None:
        # One parameter: 6 points is what these settings give, and the defaults would give 5.
        recipe = {"initial_points_per_dimension": 6, "min_initial_points": 3}
        goals = [levelSet("y", recipe=recipe), explore(recipe=recipe)]

        for goal in goals:
            assert resolvedOf(choose(goal, problemOf()))["design"]["n_points"] == 6

    def test_the_chosen_policy_survives_json(self) -> None:
        resolved = resolvedOf(choose(levelSet("phase", level=None), binary()))

        assert json.loads(json.dumps(resolved)) == resolved


BINARY_PROBLEMS: list[Any] = [
    pytest.param(binary(), id="a plain box"),
    pytest.param(
        problemOf(MIXED, outcomes=outcomesOf("phase", type="binary")), id="a mixed space"
    ),
    pytest.param(
        problemOf(
            [Integer("n", 1, 9), Boolean("flag")],
            outcomes=outcomesOf("phase", type="binary"),
        ),
        id="integers and booleans",
    ),
]


@pytest.mark.usefixtures("kinds")
class TestALevelSetOfABinaryOutcomeNeverSelectsTheExactGP:
    @pytest.mark.parametrize("problem", BINARY_PROBLEMS)
    @pytest.mark.parametrize("level", [None, 0.2, 0.5, 0.9])
    def test_the_surrogate_is_the_classifier_for_any_level(
        self, problem: Problem, level: float | None
    ) -> None:
        resolved = resolvedOf(choose(levelSet("phase", level=level), problem))

        assert resolved["surrogate"]["type"] == CLASSIFIER
        assert GP not in json.dumps(resolved)

    def test_the_exact_gp_recipe_is_the_first_one_and_is_refused_for_a_binary_outcome(
        self,
    ) -> None:
        goal = levelSet("phase", level=None)
        first = goal.recipes(binary())[0]
        assert first["surrogate"]["type"] == GP

        with pytest.raises(CompatibilityError, match="outcome_kind:binary") as refused:
            resolvePolicy(first, problem=binary(), goal=goal, encoder=ENCODER)

        # The refusal says who has the need and who would support it: the classifier.
        assert "needed by: problem" in str(refused.value)
        assert f"surrogate '{CLASSIFIER}'" in str(refused.value)

    def test_the_exact_gp_is_skipped_for_the_classifier_and_not_repaired(self) -> None:
        chosen = choose(levelSet("phase", level=None), binary())

        assert chosen.position == 1
        resolved = resolvedOf(chosen)
        assert resolved["acquisition"]["type"] == "straddle_v1"
        assert resolved["acquisition_optimizer"]["type"] == "botorch_mixed_v1"

    def test_a_goal_that_proposed_only_the_exact_gp_would_get_no_recipe_at_all(self) -> None:
        # Compatibility is what keeps the exact GP away from a binary outcome: with nothing
        # else to fall back on, the study is refused and the GP is not taken.
        goal = OnlyTheExactGP(LevelSetGoalConfig(outcome="phase"))

        with pytest.raises(CompatibilityError, match="outcome_kind:binary"):
            choose(goal, binary())

    def test_a_continuous_outcome_does_not_reach_the_classifier(self) -> None:
        # The other way round: the first recipe fits, so the second is never looked at.
        chosen = choose(levelSet("y"), problemOf())

        assert chosen.position == 0
        assert CLASSIFIER not in json.dumps(resolvedOf(chosen))


@pytest.mark.usefixtures("kinds")
class TestTheExploreRecipeCanBeMaximized:
    def test_the_acquisition_has_what_both_optimizers_need(self) -> None:
        # `botorch_mixed_v1` needs `acquisition:differentiable`, which the exploration
        # acquisition did not declare until this task: the recipe was refused for want of it.
        chosen = choose(explore(), problemOf())

        assert resolvedOf(chosen)["acquisition_optimizer"]["type"] == "botorch_mixed_v1"
        assert chosen.position == 0


@pytest.mark.usefixtures("kinds")
class TestWhatNoRecipeCanServe:
    """Limits of the recipes of the card, each recorded as what the library says today."""

    def test_a_level_set_of_a_continuous_outcome_next_to_a_binary_one_gets_no_recipe(
        self,
    ) -> None:
        # The surrogate of a recipe models every outcome of the problem with one model kind,
        # and neither the Gaussian process (continuous only) nor the classifier (binary only)
        # can.
        problem = problemOf(outcomes=[*outcomesOf("y"), *outcomesOf("phase", type="binary")])

        with pytest.raises(CompatibilityError) as refused:
            choose(levelSet("y"), problem)

        text = str(refused.value)
        assert "Recipe 0, composed_v1 with sobol_v1, single_task_gp_v1, straddle_v1, " in text
        assert (
            "Recipe 1, composed_v1 with sobol_v1, variational_gp_classifier_v1, straddle_v1"
            in text
        )
        assert "Need 'outcome_kind:binary'" in text
        assert "Need 'outcome_kind:continuous'" in text

    def test_exploring_a_binary_outcome_gets_no_recipe(self) -> None:
        # The goal accepts any kind of outcome, but the one recipe has the Gaussian process,
        # which models continuous outcomes only.
        with pytest.raises(CompatibilityError, match="outcome_kind:binary") as refused:
            choose(explore(), binary())

        assert "Recipe 0, composed_v1 with sobol_v1, single_task_gp_v1, " in str(refused.value)
        assert "neg_integrated_variance_v1" in str(refused.value)

    def test_the_message_of_the_level_set_gives_each_recipe_its_own_heading(self) -> None:
        problem = problemOf(outcomes=[*outcomesOf("y"), *outcomesOf("phase", type="binary")])

        with pytest.raises(CompatibilityError) as refused:
            choose(levelSet("y"), problem)

        headings = [
            line for line in str(refused.value).splitlines() if line.startswith("Recipe ")
        ]
        assert headings == [
            "Recipe 0, composed_v1 with sobol_v1, single_task_gp_v1, straddle_v1, "
            "botorch_mixed_v1:",
            "Recipe 1, composed_v1 with sobol_v1, variational_gp_classifier_v1, straddle_v1, "
            "botorch_mixed_v1:",
        ]


class TestWithTheRealComposedPolicy:
    """The tests above choose through a fake `composed_v1` in an isolated `policy` kind. These
    choose through the real one, in the process-wide registry and with no fixture, for one
    problem of each goal and kind of outcome."""

    @pytest.mark.parametrize(
        ("problem", "goal", "position", "surrogate", "acquisition"),
        [
            pytest.param(problemOf(), levelSet("y"), 0, GP, "straddle_v1", id="level set"),
            pytest.param(
                binary(),
                levelSet("phase"),
                1,
                CLASSIFIER,
                "straddle_v1",
                id="binary level set",
            ),
            pytest.param(
                problemOf(), explore(), 0, GP, "neg_integrated_variance_v1", id="explore"
            ),
        ],
    )
    def test_the_expected_recipe_is_chosen_for_the_real_policy(
        self,
        problem: Problem,
        goal: AbstractGoal[Any],
        position: int,
        surrogate: str,
        acquisition: str,
    ) -> None:
        chosen = choose(goal, problem)
        resolved = resolvedOf(chosen)

        assert type(chosen.policy.config).__name__ == "ComposedPolicyConfig"
        assert chosen.policy.entry.builder.__self__ is ComposedPolicy  # type: ignore[attr-defined]
        assert chosen.position == position
        assert resolved["surrogate"]["type"] == surrogate
        assert resolved["acquisition"]["type"] == acquisition
