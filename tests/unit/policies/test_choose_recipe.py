"""Unit tests for `chooseRecipe`: which recipe of a goal a study uses (roadmap task P6-07,
specification 5.7, 5.9, FR4).

The recipes are the real ones of the `optimize_v1` goal, resolved over the real components of
the earlier phases behind the fake `composed_v1` entry of the `kinds` fixture (which stands
for the real composed policy, as `conftest.py` says). The tests of the choice itself,
that it is the first compatible recipe and that an incompatible one is skipped, give the goal
a list of recipes of its own, so that the order and the incompatibilities are exact; a recipe
is made incompatible with a problem by naming a fake optimizer that supports less than the
problem needs.
"""

from __future__ import annotations

import copy
import json
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
from composed_policy_fakes import defineFakeOptimizer
from resolution_cases import composed, maximize, outcomesOf, problemOf

import planexs.acquisition
import planexs.designs
import planexs.goals
import planexs.optimizers
import planexs.policies
import planexs.surrogates  # noqa: F401  importing the packages registers the components
from planexs import (
    Boolean,
    Categorical,
    Choice,
    Fixed,
    Integer,
    LinearConstraint,
    NonlinearConstraint,
    Real,
)
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ConfigError import ConfigError
from planexs.core.KindTable import KindTable
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.domain.Problem import Problem
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.goals.OutcomeConstraint import OutcomeConstraint
from planexs.policies.chooseRecipe import chooseRecipe
from planexs.policies.ChosenRecipe import ChosenRecipe
from planexs.policies.ComposedPolicy import ComposedPolicy
from planexs.policies.resolvePolicy import resolvePolicy

ENCODER = EncoderConfig()


class ProposingGoal(OptimizeGoal):
    """An optimize goal that proposes the recipes it was given, and remembers being asked.

    It keeps the tags of a real `optimize_v1` goal, so that a recipe is checked against what
    that goal states, and replaces only what it proposes.
    """

    def __init__(self, recipes: list[dict[str, Any]]) -> None:
        super().__init__(OptimizeGoalConfig(outcomes={"y": "maximize"}))
        self._proposed = recipes
        self.asked: list[Problem] = []

    def recipes(self, problem: Problem) -> list[dict[str, Any]]:
        """The recipes given to the constructor, as new dictionaries."""
        self.asked.append(problem)
        return copy.deepcopy(self._proposed)


def choose(goal: OptimizeGoal | None = None, problem: Problem | None = None) -> ChosenRecipe:
    """Chooses a recipe for a goal and a problem, which are plain by default."""
    return chooseRecipe(goal or maximize(), problem or problemOf(), encoder=ENCODER)


def acquisitionOf(chosen: ChosenRecipe) -> str:
    """The registered name of the acquisition of the policy that was chosen."""
    return str(toResolvedConfig(chosen.policy.config)["acquisition"]["type"])


def weak(recipe: dict[str, Any] | None = None) -> dict[str, Any]:
    """A recipe whose optimizer is a fake one that supports no capability tag.

    It is compatible with a problem that is a plain box and incompatible with one that has a
    categorical parameter, a conditional one or a constraint, which the optimizer must support.
    """
    return {**(recipe or composed()), "acquisition_optimizer": {"type": "weak_v1"}}


def categorical() -> Problem:
    """A categorical and a real: a space that the fake optimizer cannot search."""
    return problemOf([Real("x", 0.0, 1.0), Categorical("kind", ["a", "b", "c"])])


@pytest.fixture
def weakKinds(kinds: KindTable) -> KindTable:
    """The kind table with a fake optimizer `weak_v1` that supports nothing."""
    defineFakeOptimizer("weak_v1")
    return kinds


def severalOutcomes(**fields: Any) -> OptimizeGoal:
    """An optimize goal over `y` and `z`, with the given fields of its configuration."""
    return OptimizeGoal(
        OptimizeGoalConfig(outcomes={"y": "maximize", "z": "minimize"}, **fields)
    )


CASES: list[Any] = [
    pytest.param(
        problemOf(), maximize("y"), 0, "qlog_nei_v1", id="one real parameter, one objective"
    ),
    pytest.param(
        problemOf([Integer("n", 1, 9), Boolean("flag")]),
        maximize("y"),
        0,
        "qlog_nei_v1",
        id="an integer and a boolean",
    ),
    pytest.param(categorical(), maximize("y"), 0, "qlog_nei_v1", id="a categorical parameter"),
    pytest.param(
        problemOf(
            [
                Real("x", 0.0, 1.0),
                Categorical("kind", ["a", "b"], dependent_parameters={"b": ["depth"]}),
                Integer("depth", 1, 5),
            ]
        ),
        maximize("y"),
        0,
        "qlog_nei_v1",
        id="a conditional parameter",
    ),
    pytest.param(
        problemOf([Real("x", 0.0, 1.0), Fixed("batch", 32)]),
        maximize("y"),
        0,
        "qlog_nei_v1",
        id="a fixed parameter",
    ),
    pytest.param(
        problemOf(
            [Real("x", 0.0, 1.0), Real("w", 0.0, 1.0)],
            constraints=[LinearConstraint({"x": 1.0, "w": 1.0}, 1.0, "<=")],
        ),
        maximize("y"),
        0,
        "qlog_nei_v1",
        id="a linear constraint",
    ),
    pytest.param(
        problemOf(
            [Real("x", 0.0, 1.0), Real("w", 0.0, 1.0)],
            constraints=[NonlinearConstraint("x * w", ">=", 0.1)],
        ),
        maximize("y"),
        0,
        "qlog_nei_v1",
        id="a nonlinear constraint",
    ),
    pytest.param(
        problemOf(outcomes=outcomesOf("y", "z")),
        maximize("y", limits=[OutcomeConstraint(outcome="z", comparator="<=", bound=1.0)]),
        0,
        "qlog_nei_v1",
        id="one objective and a limit on another outcome",
    ),
    pytest.param(
        problemOf(outcomes=outcomesOf("y", "z")),
        severalOutcomes(weights={"y": 1.0, "z": 2.0}),
        0,
        "qlog_nei_v1",
        id="several outcomes with weights are one objective",
    ),
    pytest.param(
        problemOf(outcomes=outcomesOf("y", "z")),
        maximize("y", "z"),
        1,
        "qlog_nehvi_v1",
        id="two objectives without weights",
    ),
    pytest.param(
        problemOf(outcomes=outcomesOf("y", "z", "u")),
        maximize("y", "z", "u"),
        1,
        "qlog_nehvi_v1",
        id="three objectives without weights",
    ),
    pytest.param(
        problemOf(outcomes=outcomesOf("y", "z", "u")),
        maximize(
            "y", "z", limits=[OutcomeConstraint(outcome="u", comparator=">=", bound=0.2)]
        ),
        1,
        "qlog_nehvi_v1",
        id="two objectives and a limit on a third outcome",
    ),
    pytest.param(
        problemOf(
            [Real("x", 0.0, 1.0), Categorical("kind", ["a", "b"])],
            outcomes=outcomesOf("y", "z"),
        ),
        maximize("y", "z"),
        1,
        "qlog_nehvi_v1",
        id="two objectives over a mixed space",
    ),
]


@pytest.mark.usefixtures("kinds")
class TestEachCasePicksTheExpectedRecipe:
    @pytest.mark.parametrize(("problem", "goal", "position", "acquisition"), CASES)
    def test_the_expected_recipe_is_chosen(
        self, problem: Problem, goal: OptimizeGoal, position: int, acquisition: str
    ) -> None:
        chosen = choose(goal, problem)

        assert (chosen.position, acquisitionOf(chosen)) == (position, acquisition)

    @pytest.mark.parametrize(("problem", "goal", "position", "acquisition"), CASES)
    def test_the_policy_is_the_composed_one_over_the_components_of_the_card(
        self, problem: Problem, goal: OptimizeGoal, position: int, acquisition: str
    ) -> None:
        resolved = toResolvedConfig(choose(goal, problem).policy.config)

        assert resolved["type"] == "composed_v1"
        assert resolved["design"]["type"] == "sobol_v1"
        assert resolved["surrogate"]["type"] == "single_task_gp_v1"
        assert resolved["acquisition_optimizer"]["type"] == "botorch_mixed_v1"

    def test_the_policy_is_resolved_through_the_policy_registry(self) -> None:
        chosen = choose()

        assert chosen.policy.entry.name == "composed_v1"
        assert chosen.policy.entry is KindTable.default().registry("policy").lookup(
            "composed_v1"
        )

    def test_the_initial_design_is_sized_from_the_problem(self) -> None:
        problem = problemOf([Real(f"x{index}", 0.0, 1.0) for index in range(6)])

        resolved = toResolvedConfig(choose(maximize("y"), problem).policy.config)

        assert resolved["design"]["n_points"] == 12
        assert resolved["model_phase_start"] == 12

    def test_the_numbers_of_the_goal_reach_the_policy(self) -> None:
        # One parameter: 6 points is what these settings give, and the defaults would give 5.
        goal = OptimizeGoal(
            OptimizeGoalConfig(
                outcomes={"y": "maximize"},
                recipe={"initial_points_per_dimension": 6, "min_initial_points": 3},
            )
        )

        resolved = toResolvedConfig(choose(goal, problemOf()).policy.config)

        assert resolved["design"]["n_points"] == 6

    def test_the_resolved_policy_writes_every_default_out_and_survives_json(self) -> None:
        resolved = toResolvedConfig(choose().policy.config)

        assert json.loads(json.dumps(resolved)) == resolved
        assert set(resolved["acquisition"]) > {"type"}
        assert set(resolved["surrogate"]) > {"type"}


@pytest.mark.usefixtures("weakKinds")
class TestTheChosenRecipeIsTheFirstCompatibleOne:
    def test_the_first_recipe_is_taken_when_it_is_compatible(self) -> None:
        goal = ProposingGoal([composed(), composed(acquisition={"type": "qlog_nehvi_v1"})])

        chosen = choose(goal)

        assert (chosen.position, acquisitionOf(chosen)) == (0, "qlog_nei_v1")

    def test_a_later_recipe_that_is_also_compatible_is_not_taken(self) -> None:
        # Nothing ranks the compatible recipes: the first one wins, whatever the others are.
        small = composed(design={"type": "sobol_v1", "n_points": 3})
        large = composed(design={"type": "sobol_v1", "n_points": 9})

        chosen = choose(ProposingGoal([small, large]))

        assert toResolvedConfig(chosen.policy.config)["design"]["n_points"] == 3

    def test_the_order_of_the_goal_is_the_order_of_preference(self) -> None:
        small = composed(design={"type": "sobol_v1", "n_points": 3})
        large = composed(design={"type": "sobol_v1", "n_points": 9})

        chosen = choose(ProposingGoal([large, small]))

        assert toResolvedConfig(chosen.policy.config)["design"]["n_points"] == 9

    def test_an_incompatible_first_recipe_is_skipped_for_the_next(self) -> None:
        chosen = choose(ProposingGoal([weak(), composed()]), categorical())

        assert chosen.position == 1
        assert toResolvedConfig(chosen.policy.config)["acquisition_optimizer"]["type"] == (
            "botorch_mixed_v1"
        )

    def test_several_incompatible_recipes_are_skipped(self) -> None:
        recipes = [weak(), weak(composed(acquisition={"type": "qlog_nehvi_v1"})), composed()]

        chosen = choose(ProposingGoal(recipes), categorical())

        assert chosen.position == 2

    def test_a_recipe_after_the_chosen_one_is_not_looked_at(self) -> None:
        # The search stops at the first compatible recipe: a mistake in a later one is not
        # reached, so it cannot fail a study that did not need it.
        recipes = [composed(), {"type": "composed_v1", "design": {"type": "no_such_design"}}]

        assert choose(ProposingGoal(recipes)).position == 0

    def test_a_skipped_recipe_is_not_repaired(self) -> None:
        # The incompatible recipe is dropped as it is. The recipe that is taken is the goal's
        # own, with its own components, and nothing of the first is carried over to it.
        second = composed(design={"type": "sobol_v1", "n_points": 4})

        chosen = choose(ProposingGoal([weak(), second]), categorical())

        resolved = toResolvedConfig(chosen.policy.config)
        assert resolved["acquisition_optimizer"]["type"] == "botorch_mixed_v1"
        assert resolved["design"]["n_points"] == 4

    def test_the_recipe_chosen_is_what_resolving_it_alone_gives(self) -> None:
        problem = categorical()
        goal = ProposingGoal([weak(), composed()])

        chosen = choose(goal, problem)
        alone = resolvePolicy(composed(), problem=problem, goal=goal, encoder=ENCODER)

        assert toResolvedConfig(chosen.policy.config) == toResolvedConfig(alone.config)

    def test_a_recipe_incompatible_with_the_goal_is_skipped_like_one_with_the_problem(
        self,
    ) -> None:
        # `qlog_nehvi_v1` needs `objectives:multi`, which a one-objective goal does not
        # support, so the recipe that holds it is skipped for the next.
        nehvi = composed(acquisition={"type": "qlog_nehvi_v1"})

        chosen = choose(ProposingGoal([nehvi, composed()]))

        assert (chosen.position, acquisitionOf(chosen)) == (1, "qlog_nei_v1")

    def test_the_goal_is_asked_once_with_the_problem_of_the_study(self) -> None:
        problem = categorical()
        goal = ProposingGoal([weak(), composed()])

        choose(goal, problem)

        assert goal.asked == [problem]


@pytest.mark.usefixtures("weakKinds")
class TestIncompatibilityWithTheProblemMovesOn:
    @pytest.mark.parametrize(
        "problem",
        [
            problemOf(
                [Real("x", 0.0, 1.0), Real("w", 0.0, 1.0)],
                constraints=[LinearConstraint({"x": 1.0, "w": 1.0}, 1.0, "<=")],
            ),
            problemOf(
                [Real("x", 0.0, 1.0), Real("w", 0.0, 1.0)],
                constraints=[NonlinearConstraint("x * w", ">=", 0.1)],
            ),
            problemOf(
                [
                    Real("x", 0.0, 1.0),
                    Categorical("kind", ["a", "b"], dependent_parameters={"b": ["depth"]}),
                    Integer("depth", 1, 5),
                ]
            ),
            categorical(),
        ],
        ids=["linear constraint", "nonlinear constraint", "conditional", "categorical"],
    )
    def test_a_recipe_whose_optimizer_cannot_search_the_space_is_skipped(
        self, problem: Problem
    ) -> None:
        chosen = choose(ProposingGoal([weak(), composed()]), problem)

        assert chosen.position == 1

    def test_the_same_recipe_is_taken_when_the_space_is_a_plain_box(self) -> None:
        # The first recipe is not bad: it fits the problem that its optimizer can search.
        chosen = choose(ProposingGoal([weak(), composed()]), problemOf())

        assert chosen.position == 0

    def test_the_encoder_configuration_decides_whether_a_choice_needs_categorical_support(
        self,
    ) -> None:
        # A numeric choice with three values and no declared order is ordered by default, and
        # categorical when the rule says `never`: the check follows the encoder it is given.
        problem = problemOf([Real("x", 0.0, 1.0), Choice("n", [1, 2, 3], "int")])
        goal = ProposingGoal([weak(), composed()])

        by_default = chooseRecipe(goal, problem, encoder=EncoderConfig())
        never_ordered = chooseRecipe(
            goal, problem, encoder=EncoderConfig(unset_choice_ordering="never")
        )

        assert (by_default.position, never_ordered.position) == (0, 1)


@pytest.mark.usefixtures("weakKinds")
class TestWhenNoRecipeIsCompatible:
    def refusal(self, goal: OptimizeGoal, problem: Problem) -> CompatibilityError:
        with pytest.raises(CompatibilityError) as raised:
            choose(goal, problem)
        return raised.value

    def test_a_problem_that_no_recipe_can_serve_is_refused(self) -> None:
        goal = ProposingGoal([weak(), weak(composed(acquisition={"type": "qlog_nehvi_v1"}))])

        error = self.refusal(goal, categorical())

        assert error.component == "goal 'optimize_v1'"
        assert error.suggestion is not None

    def test_the_message_says_what_each_recipe_lacks_in_order(self) -> None:
        goal = ProposingGoal([weak(), weak(composed(acquisition={"type": "qlog_nehvi_v1"}))])

        lines = str(self.refusal(goal, categorical())).splitlines()

        assert lines[0] == (
            "No recipe of the goal 'optimize_v1' is compatible with the problem: each of the "
            "2 recipes was tried, in order of preference, and none can work."
        )
        headings = [line for line in lines if line.startswith("Recipe ")]
        assert headings == [
            "Recipe 0, composed_v1 with sobol_v1, single_task_gp_v1, qlog_nei_v1, weak_v1:",
            "Recipe 1, composed_v1 with sobol_v1, single_task_gp_v1, qlog_nehvi_v1, weak_v1:",
        ]

    def test_what_a_recipe_lacks_is_indented_under_it(self) -> None:
        goal = ProposingGoal([weak()])

        text = str(self.refusal(goal, categorical()))

        assert (
            "\nRecipe 0, composed_v1 with sobol_v1, single_task_gp_v1, qlog_nei_v1, weak_v1:\n"
            in text
        )
        assert "\n    Need 'space:categorical'" in text
        assert "\n      needed by: problem" in text
        assert "supported by: " in text

    def test_the_second_recipe_is_refused_for_its_own_reasons_too(self) -> None:
        # The second recipe lacks the optimizer's support, and also `objectives:multi`.
        goal = ProposingGoal([weak(), weak(composed(acquisition={"type": "qlog_nehvi_v1"}))])

        text = str(self.refusal(goal, categorical()))
        second = text.split("Recipe 1, ", maxsplit=1)[1]

        assert "Need 'objectives:multi'" in second
        assert "Need 'space:categorical'" in second

    def test_one_recipe_is_not_counted_in_the_plural(self) -> None:
        text = str(self.refusal(ProposingGoal([weak()]), categorical()))

        assert text.startswith(
            "No recipe of the goal 'optimize_v1' is compatible with the problem: the recipe "
            "was tried, in order of preference, and none can work."
        )

    def test_the_real_recipes_are_refused_for_a_problem_with_an_extra_binary_outcome(
        self,
    ) -> None:
        # The recipes model each outcome with a single-task GP, which has no need for a
        # classifier: a binary outcome, even one that is not optimized, is a need no recipe
        # meets, and the message lists it for both recipes.
        problem = problemOf(outcomes=[*outcomesOf("y"), *outcomesOf("phase", type="binary")])

        text = str(self.refusal(maximize("y"), problem))

        assert text.count("Need 'outcome_kind:binary'") == 2
        assert "Recipe 0, composed_v1 with sobol_v1, single_task_gp_v1, qlog_nei_v1, " in text
        assert (
            "Recipe 1, composed_v1 with sobol_v1, single_task_gp_v1, qlog_nehvi_v1, " in text
        )

    def test_nothing_is_chosen_and_nothing_is_changed(self) -> None:
        goal = ProposingGoal([weak()])

        with pytest.raises(CompatibilityError):
            choose(goal, categorical())

        assert goal.recipes(problemOf()) == [weak()]


@pytest.mark.usefixtures("kinds")
class TestWhatIsNotAnIncompatibility:
    def test_a_goal_that_proposes_nothing_has_no_default_policy(self) -> None:
        with pytest.raises(ConfigError, match="proposes no recipe") as raised:
            choose(ProposingGoal([]))

        assert raised.value.component == "goal 'optimize_v1'"
        assert raised.value.suggestion is not None
        assert "policy" in raised.value.suggestion

    def test_a_recipe_that_does_not_validate_is_a_mistake_and_is_not_skipped(self) -> None:
        # Skipping it would hide a bug of the goal behind the next recipe, which would be
        # chosen with no sign that the first one was broken.
        broken = {"type": "composed_v1", "design": {"type": "no_such_design"}}

        with pytest.raises(ConfigError):
            choose(ProposingGoal([broken, composed()]))

    def test_a_recipe_of_a_policy_that_does_not_exist_is_a_mistake_and_is_not_skipped(
        self,
    ) -> None:
        with pytest.raises(ConfigError, match="no_such_policy"):
            choose(ProposingGoal([{"type": "no_such_policy"}, composed()]))


class TestTheChoice:
    @pytest.mark.usefixtures("kinds")
    def test_it_is_a_frozen_record(self) -> None:
        chosen = choose()

        with pytest.raises(FrozenInstanceError):
            chosen.position = 3  # type: ignore[misc]

    @pytest.mark.usefixtures("kinds")
    def test_it_compares_by_value(self) -> None:
        assert choose() == choose()

    def test_the_real_registry_is_left_as_it_was(self) -> None:
        # The isolated kind table is swapped back, so the fake composed policy never takes
        # the place of the real one that the process registers.
        entry = KindTable.default().registry("policy").lookup("composed_v1")

        assert entry.builder.__self__ is ComposedPolicy  # type: ignore[attr-defined]
