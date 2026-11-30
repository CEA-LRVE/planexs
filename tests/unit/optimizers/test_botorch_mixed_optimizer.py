"""Unit tests for the `botorch_mixed_v1` optimizer (roadmap task P5-13, specification 5.8).

What is tested: the registration, that the best assignment of an unordered choice is found
where relaxing it cannot, that the number of assignments searched is configuration and the
subset reproducible from a seed, that a decoded point never holds an inactive conditional
parameter, that the result is as good as the legacy alpha layer's on the same acquisition,
that a nonlinear constraint holds with a choice, and that what the mixed optimizer shares with
the relaxed one (the batch, the rounding, the fallback, the generator) holds for it too.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from typing import Any, ClassVar

import pytest
import torch
from botorch.acquisition.analytic import UpperConfidenceBound
from botorch.exceptions.errors import CandidateGenerationError
from botorch.optim.optimize import optimize_acqf
from optimizer_fakes import makeSpace
from relaxed_fixtures import (
    MIXED_MODULE,
    MIXED_SEARCH,
    OPTIMIZER_LOGGER,
    OneHotInteraction,
    Parameterization,
    Problem,
    contextOf,
    failSearches,
    fitProblem,
    recordPools,
    recordSearches,
    spyOn,
    valueOf,
    weightedContext,
)
from torch import Tensor

from planexs import (
    Categorical,
    Integer,
    LinearConstraint,
    NonlinearConstraint,
    Real,
    SearchSpace,
)
from planexs.core.resolveComponent import resolveComponent
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.optimizers.AbstractRelaxedOptimizer import AbstractRelaxedOptimizer
from planexs.optimizers.BotorchMixedConfig import BotorchMixedConfig
from planexs.optimizers.BotorchMixedOptimizer import BotorchMixedOptimizer
from planexs.optimizers.BotorchRelaxedConfig import BotorchRelaxedConfig
from planexs.optimizers.BotorchRelaxedOptimizer import BotorchRelaxedOptimizer
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.OptimizerError import OptimizerError
from planexs.optimizers.optimizerRegistry import optimizerRegistry

#: How far the acquisition value of the optimizer's point may be from the legacy layer's, on
#: the same acquisition. The two searches fix the same assignments and maximize the same
#: function over the rest, from different starting points, so they reach the same maxima up to
#: the convergence of the solver: they differ by about 1e-7 at most, and 1e-4 leaves room for
#: another platform's arithmetic without letting a search that stops short of a maximum pass.
PARITY_TOLERANCE = 1e-4

LEVELS = ["p", "q", "r", "s"]
KINDS = ["a", "b", "c"]

#: The value that `kindValue` gives to each kind.
OFFSET = {"a": 0.0, "b": 2.0, "c": 1.0}


def small(**overrides: Any) -> BotorchMixedOptimizer:
    """The optimizer with small budgets: these tests check behaviour and not the quality of a
    solution.

    Args:
        **overrides: Fields of `BotorchMixedConfig` to set.
    """
    fields: dict[str, Any] = {"num_restarts": 4, "raw_samples": 64}
    fields.update(overrides)
    return BotorchMixedOptimizer(BotorchMixedConfig(**fields))


def kindSpace(*constraints: Any) -> SearchSpace:
    """One unordered choice of three kinds (columns 0 to 2) and an integer (column 3)."""
    return SearchSpace(
        [Categorical("kind", KINDS), Integer("n", 0, 10)], constraints=list(constraints)
    )


def interactionContext(
    base: list[float], slope: list[float], *, seed: int = 3
) -> OptimizerContext:
    """A context over `kindSpace` whose acquisition is an `OneHotInteraction`."""
    return contextOf(kindSpace(), OneHotInteraction(base, slope), seed=seed)


def threeChoices() -> SearchSpace:
    """Three unordered choices of four levels (64 assignments, columns 0 to 11) and an
    integer (column 12).
    """
    return SearchSpace(
        [Categorical(name, LEVELS) for name in ("a", "b", "c")] + [Integer("n", 0, 10)]
    )


def kindValue(point: Parameterization) -> float:
    """The metric of the fitted problems: a value for each kind, a real, and a peak in `n`."""
    return OFFSET[str(point["kind"])] + float(point["x"]) - (float(point["n"]) - 6) ** 2 / 20


def fitKinds(*constraints: Any) -> Problem:
    """A fitted problem over a choice, an integer and a real, with `constraints`."""
    space = SearchSpace(
        [Categorical("kind", KINDS), Integer("n", 0, 10), Real("x", 0.0, 1.0)],
        constraints=list(constraints),
    )
    return fitProblem(space, kindValue)


@pytest.fixture(scope="module")
def kinds() -> Problem:
    """The fitted problem without constraints."""
    return fitKinds()


def reproducible(problem: Problem, alpha: float, seed: int) -> OptimizerContext:
    """A context whose acquisition is the same at every call.

    The acquisition of the legacy layer draws the base samples of its Monte Carlo sampler from
    the global random state of torch when it is built, which is before the optimizer is called
    and outside what a generator of the context can reach: the global state is therefore the
    same at each build.
    """
    torch.manual_seed(0)
    return problem.context(alpha, seed=seed)


class TestRegistration:
    def test_the_entry_holds_the_name_the_schema_and_the_tags_of_the_card(self) -> None:
        entry = optimizerRegistry().lookup("botorch_mixed_v1")

        assert entry.name == "botorch_mixed_v1"
        assert entry.config_schema is BotorchMixedConfig
        assert entry.needs == {"acquisition:differentiable"}
        assert entry.supports == {
            "space:categorical",
            "space:conditional",
            "constraints:linear",
            "constraints:equality",
            "constraints:nonlinear",
        }

    def test_it_supports_what_the_relaxed_optimizer_does_and_the_categorical_spaces(
        self,
    ) -> None:
        relaxed = optimizerRegistry().lookup("botorch_relaxed_v1")
        mixed = optimizerRegistry().lookup("botorch_mixed_v1")

        assert mixed.supports == relaxed.supports | {"space:categorical"}
        assert mixed.needs == relaxed.needs

    def test_the_description_is_one_line_and_says_what_a_batch_needs(self) -> None:
        description = optimizerRegistry().lookup("botorch_mixed_v1").description

        assert description.splitlines() == [description]
        assert "subset" in description
        assert "pending points" in description

    def test_the_two_optimizers_are_two_entries_of_the_same_kind(self) -> None:
        assert {"botorch_relaxed_v1", "botorch_mixed_v1"} <= set(optimizerRegistry().names())

    def test_a_configuration_builds_the_optimizer_that_optimizes(self) -> None:
        resolved = resolveComponent(
            optimizerRegistry(),
            {
                "type": "botorch_mixed_v1",
                "num_restarts": 3,
                "raw_samples": 16,
                "max_categorical_combinations": 2,
            },
        )

        optimizer = resolved.entry.builder(resolved.config)
        points = optimizer.optimize(interactionContext([1.0, 3.0, 2.0], [0.0, 0.0, 0.0]), 2)

        assert isinstance(optimizer, BotorchMixedOptimizer)
        assert optimizer.config.max_categorical_combinations == 2
        assert points.shape == (2, 4)

    def test_it_shares_its_search_with_the_relaxed_optimizer_through_one_base_class(
        self,
    ) -> None:
        assert issubclass(BotorchMixedOptimizer, AbstractRelaxedOptimizer)
        assert issubclass(BotorchRelaxedOptimizer, AbstractRelaxedOptimizer)
        assert not issubclass(BotorchMixedOptimizer, BotorchRelaxedOptimizer)

    def test_importing_the_package_in_a_fresh_interpreter_registers_it(self) -> None:
        # The population rule (specification 5.12).
        program = (
            "import planexs.optimizers\n"
            "from planexs.optimizers.optimizerRegistry import optimizerRegistry\n"
            "print('botorch_mixed_v1' in optimizerRegistry())\n"
        )

        result = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, check=False
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "True"


class TestTheBestAssignment:
    """The first Done-when of the card: on a space with a categorical and an integer parameter,
    the best categorical assignment is found on a toy acquisition.
    """

    def test_the_best_assignment_is_found_where_relaxing_the_choice_cannot_find_it(
        self,
    ) -> None:
        # The value of each kind is a line in `n`: a at 1, b at `3 - u`, c at `2 + 2 * u`. The
        # best point is `c` with the largest `n`, worth 4, and it is neither the kind with the
        # best value at `n = 0` (b) nor the first.
        context = interactionContext([1.0, 3.0, 2.0], [0.0, -1.0, 2.0])

        point = small().optimize(context, 1)[0]

        assert context.encoder.decode(point) == {"kind": "c", "n": 10}
        assert point.tolist() == [0.0, 0.0, 1.0, 1.0]
        assert valueOf(context.acquisition, point) == pytest.approx(4.0)

    def test_the_relaxed_optimizer_does_not_find_it_which_is_why_this_one_exists(self) -> None:
        # The relaxed block has every level at 1 at its best, rounding gives the first level,
        # and the value of that point is 1, a quarter of the best.
        context = interactionContext([1.0, 3.0, 2.0], [0.0, -1.0, 2.0])

        point = BotorchRelaxedOptimizer(
            BotorchRelaxedConfig(num_restarts=4, raw_samples=64)
        ).optimize(context, 1)[0]

        assert context.encoder.decode(point)["kind"] == "a"
        assert valueOf(context.acquisition, point) == pytest.approx(1.0)

    @pytest.mark.parametrize(
        ("base", "slope", "kind", "n"),
        [
            ([5.0, 1.0, 1.0], [0.0, 0.0, 0.0], "a", None),
            ([1.0, 5.0, 1.0], [0.0, 0.0, 0.0], "b", None),
            ([1.0, 1.0, 5.0], [0.0, 0.0, 0.0], "c", None),
            ([1.0, 3.0, 2.0], [0.0, -4.0, 0.0], "b", 0),
            ([1.0, 3.0, 2.0], [0.0, -1.0, 2.0], "c", 10),
        ],
    )
    def test_each_kind_is_found_when_it_is_the_best(
        self, base: list[float], slope: list[float], kind: str, n: int | None
    ) -> None:
        context = interactionContext(base, slope)

        decoded = context.encoder.decode(small().optimize(context, 1)[0])

        assert decoded["kind"] == kind
        if n is not None:
            assert decoded["n"] == n

    def test_the_integer_parameter_is_rounded_onto_its_grid(self) -> None:
        context = interactionContext([1.0, 3.0, 2.0], [0.0, -1.0, 2.0])

        point = small().optimize(context, 1)[0]

        assert torch.equal(point, context.encoder.snapColumns(point))
        assert isinstance(context.encoder.decode(point)["n"], int)

    def test_a_choice_of_two_levels_has_one_column_and_is_enumerated_too(self) -> None:
        space = SearchSpace([Categorical("flag", ["off", "on"]), Integer("n", 0, 10)])
        context = weightedContext(space, [1.0, 1.0])

        decoded = context.encoder.decode(small().optimize(context, 1)[0])

        assert decoded == {"flag": "on", "n": 10}

    def test_several_choices_are_assigned_together_and_the_best_combination_is_found(
        self,
    ) -> None:
        # The weight of a level grows with its position, so the best level of each choice is
        # the last, and the best combination of the 64 is the one of the three last levels.
        weights = [float(i) for i in range(12)] + [1.0]
        context = weightedContext(threeChoices(), weights)

        decoded = context.encoder.decode(small().optimize(context, 1)[0])

        assert decoded == {"a": "s", "b": "s", "c": "s", "n": 10}


class TestTheSubset:
    """The first Done-when of the card, again: the number of assignments is configuration, and
    a seed makes the subset reproducible.
    """

    @staticmethod
    def searched(
        monkeypatch: pytest.MonkeyPatch, cap: int, *, seed: int = 1, count: int = 1
    ) -> tuple[torch.Tensor, list[list[dict[int, float]]]]:
        """The points of a search, and the assignments that each point's search was for."""
        calls = recordSearches(monkeypatch, MIXED_SEARCH)
        context = weightedContext(
            threeChoices(), [float(i) for i in range(12)] + [1.0], seed=seed
        )

        points = small(
            num_restarts=2, raw_samples=16, max_categorical_combinations=cap
        ).optimize(context, count)

        return points, [call["fixed_features_list"] for call in calls]

    def test_every_assignment_is_searched_when_they_fit_the_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        everything = SearchSpaceEncoder(threeChoices()).categoricalFixedFeatures(10**6)

        _, (assignments,) = self.searched(monkeypatch, 64)

        assert len(everything) == 64
        assert assignments == everything

    def test_a_cap_above_the_number_of_assignments_searches_them_all_and_no_more(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, (assignments,) = self.searched(monkeypatch, 100)

        assert len(assignments) == 64

    @pytest.mark.parametrize("cap", [1, 5, 8, 30])
    def test_a_random_subset_of_the_configured_size_is_searched_when_they_do_not_fit(
        self, monkeypatch: pytest.MonkeyPatch, cap: int
    ) -> None:
        everything = SearchSpaceEncoder(threeChoices()).categoricalFixedFeatures(10**6)

        _, (assignments,) = self.searched(monkeypatch, cap)

        assert len(assignments) == cap
        assert len({tuple(sorted(a.items())) for a in assignments}) == cap  # all different
        assert all(assignment in everything for assignment in assignments)

    def test_a_generator_seed_makes_the_subset_reproducible(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        first_points, (first,) = self.searched(monkeypatch, 8, seed=1)
        monkeypatch.undo()
        second_points, (second,) = self.searched(monkeypatch, 8, seed=1)

        assert first == second
        assert torch.equal(first_points, second_points)

    def test_another_generator_seed_gives_another_subset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, (first,) = self.searched(monkeypatch, 8, seed=1)
        monkeypatch.undo()
        _, (second,) = self.searched(monkeypatch, 8, seed=2)

        assert first != second

    def test_each_point_of_a_batch_draws_its_own_subset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A point that the subset of one point misses can be found by the next.
        _, subsets = self.searched(monkeypatch, 8, seed=5, count=3)

        assert [len(subset) for subset in subsets] == [8, 8, 8]
        assert not all(subset == subsets[0] for subset in subsets)

    def test_the_global_random_state_does_not_change_the_subset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        torch.manual_seed(1)
        _, (first,) = self.searched(monkeypatch, 8, seed=1)
        monkeypatch.undo()
        torch.manual_seed(2)
        _, (second,) = self.searched(monkeypatch, 8, seed=1)

        assert first == second

    def test_the_best_of_the_searched_assignments_is_returned_and_not_the_best_of_all(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # With a subset of 4 of the 64, the best combination is rarely in it: the point is the
        # best of what was searched, by the acquisition.
        weights = torch.tensor([float(i) for i in range(12)] + [1.0], dtype=torch.float64)

        points, (assignments,) = self.searched(monkeypatch, 4, seed=3)

        searched_values = []
        for assignment in assignments:
            block = torch.zeros(13, dtype=torch.float64)
            for column, value in assignment.items():
                block[column] = value
            block[12] = 1.0  # the integer is at its largest, whichever the assignment
            searched_values.append(float((block * weights).sum()))
        best_of_all = 3 * 3 + 7 + 11 + 1.0  # not reachable: the last levels are 3, 7 and 11
        assert float((points[0] * weights).sum()) == pytest.approx(max(searched_values))
        assert max(searched_values) < best_of_all + 1e-9

    def test_a_cap_of_one_searches_one_assignment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, (assignments,) = self.searched(monkeypatch, 1)

        assert len(assignments) == 1


class TestConditionalParameters:
    """The second Done-when of the card: decoded points never contain inactive conditional
    parameters.
    """

    @staticmethod
    def space() -> SearchSpace:
        """`extra` is active only for the model `b`: the choice is unordered."""
        return SearchSpace(
            [
                Categorical("model", KINDS, dependent_parameters={"b": ["extra"]}),
                Real("extra", 0.0, 1.0),
                Integer("n", 0, 10),
            ]
        )

    @staticmethod
    def never_inactive(decoded: dict[str, Any]) -> bool:
        """Whether `extra` is there exactly when the model is `b`."""
        return ("extra" in decoded) == (decoded["model"] == "b")

    @pytest.mark.parametrize("model", KINDS)
    def test_the_decoded_point_holds_the_parameter_exactly_when_its_condition_is_met(
        self, model: str
    ) -> None:
        # The weight of the best model is the largest of the three, `extra` and `n` weigh 1.
        weights = [10.0 if kind == model else 0.0 for kind in KINDS] + [1.0, 1.0]
        context = weightedContext(self.space(), weights)

        decoded = context.encoder.decode(small().optimize(context, 1)[0])

        assert decoded["model"] == model
        assert self.never_inactive(decoded)
        assert ("extra" in decoded) is (model == "b")

    def test_the_inactive_parameter_is_optimized_as_if_it_were_active_and_dropped_on_decoding(
        self,
    ) -> None:
        context = weightedContext(self.space(), [10.0, 0.0, 0.0, 1.0, 1.0])

        point = small().optimize(context, 1)[0]

        assert point[3].item() == 1.0  # the column of `extra`: at its best, as if it counted
        assert "extra" not in context.encoder.decode(point)

    def test_no_point_of_a_batch_holds_an_inactive_parameter(self) -> None:
        # A batch of a fitted problem, on three seeds, whichever model each point chooses.
        space = self.space()
        problem = fitProblem(
            space,
            lambda p: {"a": 0.0, "b": 1.0, "c": 0.5}[str(p["model"])] - float(p["n"]) / 20,
        )

        for seed in (1, 2, 3):
            points = small().optimize(problem.context(0.5, seed=seed), 4)
            for point in points:
                assert self.never_inactive(problem.encoder.decode(point))

    def test_every_assignment_of_the_model_is_decoded_without_an_inactive_parameter(
        self,
    ) -> None:
        # Whatever the assignment that the search ends in, with the three of them searched.
        encoder = SearchSpaceEncoder(self.space())

        for assignment in encoder.categoricalFixedFeatures(10):
            point = torch.full((encoder.n_columns,), 0.5, dtype=torch.float64)
            for column, value in assignment.items():
                point[column] = value
            assert self.never_inactive(encoder.decode(encoder.snapColumns(point)))


class TestTheResultComparedWithTheLegacyOne:
    """The result is as good as the legacy alpha layer's on the same acquisition, as for the
    relaxed optimizer: the legacy layer used the engine's mixed search for these spaces.
    """

    @pytest.mark.parametrize(
        ("constraints", "alpha"),
        [
            ((), 0.0),
            ((), 0.5),
            ((LinearConstraint({"x": 1.0, "n": 0.1}, 1.2, "<="),), 0.5),
        ],
        ids=["unconstrained-exploiting", "unconstrained-blend", "linear"],
    )
    def test_the_point_is_feasible_and_as_good_as_the_legacy_one(
        self, constraints: tuple[Any, ...], alpha: float
    ) -> None:
        problem = fitKinds(*constraints)
        legacy_acquisition = problem.acquisition(alpha)
        relaxed = problem.strategy._optimizeOne(
            legacy_acquisition, problem.encoder, problem.constraints, 0
        )
        legacy_point = problem.strategy._resolveCandidate(
            legacy_acquisition, problem.encoder, problem.constraints, relaxed, 0
        )
        acquisition = problem.acquisition(alpha)

        points = small(raw_samples=128).optimize(
            problem.context(alpha, acquisition=acquisition), 1
        )

        assert bool(problem.constraints.isFeasible(points).all())
        value = valueOf(acquisition, points[0])
        assert value == pytest.approx(
            valueOf(legacy_acquisition, legacy_point), abs=PARITY_TOLERANCE
        )

    def test_with_a_nonlinear_constraint_the_point_is_feasible_and_not_worse(self) -> None:
        # The legacy layer hands the assignments to the engine's mixed search, which ignores a
        # nonlinear constraint when it fixes columns (see `BotorchMixedOptimizer`): the legacy
        # result is then the best of its fallback pool, and this optimizer's is at least as
        # good, whichever the acquisition values.
        problem = fitKinds(NonlinearConstraint("x * n", "<=", 3.0))
        legacy_acquisition = problem.acquisition(0.0)
        relaxed = problem.strategy._optimizeOne(
            legacy_acquisition, problem.encoder, problem.constraints, 0
        )
        legacy_point = problem.strategy._resolveCandidate(
            legacy_acquisition, problem.encoder, problem.constraints, relaxed, 0
        )
        acquisition = problem.acquisition(0.0)

        points = small(raw_samples=128).optimize(
            problem.context(0.0, acquisition=acquisition), 1
        )

        assert bool(problem.constraints.isFeasible(points).all())
        assert valueOf(acquisition, points[0]) >= (
            valueOf(legacy_acquisition, legacy_point) - PARITY_TOLERANCE
        )


class TestConstraintsAndChoices:
    """Every kind of constraint holds for a space with an unordered choice."""

    @staticmethod
    def space(constraint: Any) -> SearchSpace:
        return SearchSpace(
            [Categorical("kind", KINDS), Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)],
            constraints=[constraint],
        )

    @pytest.mark.parametrize(
        "constraint",
        [
            LinearConstraint({"x": 1.0, "y": 1.0}, 1.2, "<="),
            LinearConstraint({"x": 1.0, "y": 1.0}, 1.0, "="),
            NonlinearConstraint("x * y", "<=", 0.2),
        ],
        ids=["linear", "equality", "nonlinear"],
    )
    def test_every_point_of_a_batch_is_feasible_and_has_the_best_kind(
        self, constraint: Any
    ) -> None:
        context = weightedContext(self.space(constraint), [0.0, 5.0, 0.0, 1.0, 2.0])

        points = small().optimize(context, 2)

        assert bool(context.constraints.isFeasible(points).all())
        for point in points:
            decoded = context.encoder.decode(point)
            assert decoded["kind"] == "b"
            assert point[:3].tolist() == [0.0, 1.0, 0.0]

    def test_the_equality_holds_in_natural_values(self) -> None:
        context = weightedContext(
            self.space(LinearConstraint({"x": 1.0, "y": 1.0}, 1.0, "=")),
            [0.0, 5.0, 0.0, 1.0, 2.0],
        )

        decoded = context.encoder.decode(small().optimize(context, 1)[0])

        assert decoded["x"] + decoded["y"] == pytest.approx(1.0, abs=1e-5)


class TestNonlinearConstraintsAndChoices:
    """The engine's mixed search ignores a nonlinear constraint when it fixes columns (BoTorch
    0.18), and every candidate then ends infeasible: with such a constraint the optimizer
    searches the assignments itself, fixing their columns through the bounds.
    """

    #: The metric rewards a high `y`, then a high `x`, and the second kind: the constraint
    #: `x * y <= 0.5` keeps the point from the corner and the best one is on its boundary.
    WEIGHTS: ClassVar[list[float]] = [0.0, 5.0, 0.0, 1.0, 2.0]

    @staticmethod
    def context(weights: list[float] | None = None, *, seed: int = 3) -> OptimizerContext:
        space = SearchSpace(
            [Categorical("kind", KINDS), Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)],
            constraints=[NonlinearConstraint("x * y", "<=", 0.5)],
        )
        return weightedContext(
            space, weights or TestNonlinearConstraintsAndChoices.WEIGHTS, seed=seed
        )

    @staticmethod
    def recordEach(
        monkeypatch: pytest.MonkeyPatch, failing: frozenset[int] = frozenset()
    ) -> list[dict[str, Any]]:
        """Records the calls of the search of one assignment, and makes those of the kinds
        in `failing` find no candidate, as the engine does when every start ends infeasible.
        """
        calls: list[dict[str, Any]] = []

        def search(**kwargs: Any) -> tuple[Tensor, Tensor | None]:
            calls.append(kwargs)
            if int(kwargs["bounds"][0, :3].argmax()) in failing:
                raise CandidateGenerationError("no candidate")
            return optimize_acqf(**kwargs)

        monkeypatch.setattr(f"{MIXED_MODULE}.optimize_acqf", search)
        return calls

    def test_the_best_point_is_on_the_boundary_of_the_constraint_for_the_best_kind(
        self,
    ) -> None:
        context = self.context()

        points = small().optimize(context, 2)

        for point in points:
            decoded = context.encoder.decode(point)
            assert decoded["kind"] == "b"
            assert decoded["x"] == pytest.approx(0.5, abs=1e-6)
            assert decoded["y"] == pytest.approx(1.0, abs=1e-6)

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_it_holds_for_any_seed(self, seed: int) -> None:
        context = self.context(seed=seed)

        decoded = context.encoder.decode(small().optimize(context, 1)[0])

        assert decoded["kind"] == "b"
        assert decoded["x"] * decoded["y"] <= 0.5 + 1e-6

    def test_each_assignment_has_its_own_search_and_the_mixed_search_is_not_used(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mixed = recordSearches(monkeypatch, MIXED_SEARCH)
        each = self.recordEach(monkeypatch)

        small().optimize(self.context(), 1)

        assert mixed == []
        assert len(each) == 3

    def test_the_columns_of_the_assignment_are_fixed_through_the_bounds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        context = self.context()
        each = self.recordEach(monkeypatch)

        small().optimize(context, 1)

        unit = context.encoder.unit_bounds
        for call, level in zip(each, range(3), strict=True):
            lower, upper = call["bounds"]
            assert "fixed_features" not in call
            assert (
                lower[:3].tolist()
                == upper[:3].tolist()
                == [float(i == level) for i in range(3)]
            )
            assert lower[3:].tolist() == unit[0, 3:].tolist()
            assert upper[3:].tolist() == unit[1, 3:].tolist()
        # The bounds of the encoder are not changed by the fixing.
        assert unit[0, :3].tolist() == [0.0, 0.0, 0.0]
        assert unit[1, :3].tolist() == [1.0, 1.0, 1.0]

    def test_the_other_arguments_are_those_of_the_search_of_the_relaxed_optimizer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        context = self.context()
        each = self.recordEach(monkeypatch)

        small(num_restarts=3, raw_samples=16, max_iterations=11).optimize(context, 1)

        for call in each:
            assert call["acq_function"] is context.acquisition
            assert call["q"] == 1
            assert call["num_restarts"] == 3
            assert call["raw_samples"] == 16
            assert call["options"]["maxiter"] == 11
            assert call["nonlinear_inequality_constraints"] is context.constraints.nonlinear

    def test_the_starting_points_of_each_search_have_its_assignment_and_satisfy_the_constraint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        each = self.recordEach(monkeypatch)
        small().optimize(self.context(), 1)

        starts = [call["ic_generator"].keywords["generator"](6, 1, 7) for call in each]

        for level, points in enumerate(starts):
            assert points.shape == (6, 1, 5)
            assert (points[..., :3] == torch.eye(3, dtype=points.dtype)[level]).all()
            assert bool((points[..., 3] * points[..., 4] <= 0.5 + 1e-9).all())
        # Only the assignment differs: the numeric columns are those of the same draw.
        assert torch.equal(starts[0][..., 3:], starts[1][..., 3:])
        assert torch.equal(starts[1][..., 3:], starts[2][..., 3:])

    def test_the_best_assignment_by_the_acquisition_is_kept_whichever_the_order(self) -> None:
        # The last kind is the best: the first of the searches is not the one that is kept.
        context = self.context([0.0, 2.0, 7.0, 1.0, 2.0])

        decoded = context.encoder.decode(small().optimize(context, 1)[0])

        assert decoded["kind"] == "c"

    def test_an_assignment_without_a_candidate_is_skipped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The best kind has no candidate, as when every start of its search ends infeasible:
        # the best of the others is returned, as the engine's own loop does.
        each = self.recordEach(monkeypatch, failing=frozenset({1}))
        context = self.context([1.0, 5.0, 3.0, 1.0, 2.0])

        decoded = context.encoder.decode(small().optimize(context, 1)[0])

        assert len(each) == 3
        assert decoded["kind"] == "c"
        assert bool(context.constraints.isFeasible(small().optimize(context, 1)).all())

    def test_no_candidate_for_any_assignment_is_an_error_of_the_engine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.recordEach(monkeypatch, failing=frozenset({0, 1, 2}))

        with pytest.raises(CandidateGenerationError, match="all the assignments"):
            small().optimize(self.context(), 1)

    def test_a_space_without_unordered_choices_still_has_the_plain_search(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        space = SearchSpace(
            [Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)],
            constraints=[NonlinearConstraint("x * y", "<=", 0.5)],
        )
        each = self.recordEach(monkeypatch)

        point = small().optimize(weightedContext(space, [1.0, 2.0]), 1)[0]

        assert len(each) == 1  # the plain search is the same function, called once
        assert "fixed_features" not in each[0]
        assert point.tolist() == pytest.approx([0.5, 1.0], abs=1e-6)


class TestABatch:
    """FR10: the points of a batch complement each other, as they do for the relaxed
    optimizer, from which the mixed one has the loop.
    """

    def test_a_batch_of_three_has_three_distinct_feasible_points(self, kinds: Problem) -> None:
        points = small().optimize(kinds.context(0.5, seed=3), 3)

        assert points.shape == (3, 5)
        assert len({tuple(row) for row in points.tolist()}) == 3
        assert bool(kinds.constraints.isFeasible(points).all())

    def test_each_point_is_made_pending_for_the_search_of_the_next(
        self, kinds: Problem
    ) -> None:
        acquisition = kinds.acquisition(0.5)
        context = kinds.context(0.5, acquisition=acquisition)
        record: list[Any] = []
        spyOn(acquisition, "set_X_pending", record)

        points = small().optimize(context, 3)

        assert len(record) == 2
        assert torch.equal(record[0], points[:1])
        assert torch.equal(record[1], points[:2])

    def test_the_search_is_made_once_for_each_point(
        self, kinds: Problem, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = recordSearches(monkeypatch, MIXED_SEARCH)

        small().optimize(kinds.context(0.5), 3)

        assert len(calls) == 3

    def test_an_acquisition_that_ignores_pending_points_serves_one_point_and_refuses_a_batch(
        self, kinds: Problem
    ) -> None:
        def analytic() -> Any:
            return UpperConfidenceBound(kinds.model, beta=0.2)

        single = small().optimize(kinds.context(0.0, acquisition=analytic()), 1)
        with pytest.raises(OptimizerError, match="pending points") as caught:
            small().optimize(kinds.context(0.0, acquisition=analytic()), 2)

        assert single.shape == (1, 5)
        # The error is about the optimizer that was asked, not the one it shares code with.
        assert caught.value.component == "acquisition_optimizer 'botorch_mixed_v1'"
        assert caught.value.field_path == "acquisition"


class TestTheFallback:
    """A rounding that cannot be repaired falls back to the best of a pool of random
    feasible points, with a warning, as for the relaxed optimizer: the pool holds every
    assignment.
    """

    @staticmethod
    def context() -> OptimizerContext:
        """A choice and two reals under `x + y <= 1.2`, which the corner `x = y = 1` breaks."""
        space = SearchSpace(
            [Categorical("kind", KINDS), Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)],
            constraints=[LinearConstraint({"x": 1.0, "y": 1.0}, 1.2, "<=")],
        )
        return weightedContext(space, [0.0, 5.0, 0.0, 1.0, 1.0])

    #: A corner at which the search of the engine ends, with the choice at its second level.
    CORNER: ClassVar[list[float]] = [0.0, 1.0, 0.0, 1.0, 1.0]

    def test_the_fallback_is_taken_with_a_warning_that_names_the_mixed_optimizer(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        failSearches(monkeypatch, self.CORNER, MIXED_SEARCH)
        pools = recordPools(monkeypatch)
        context = self.context()

        with caplog.at_level(logging.WARNING, logger=OPTIMIZER_LOGGER):
            points = small(fallback_pool_size=64).optimize(context, 1)

        records = [r for r in caplog.records if r.name == OPTIMIZER_LOGGER]
        assert len(records) == 1
        message = records[0].getMessage()
        assert message.startswith("botorch_mixed_v1:")
        assert "falling back to the best of 64 random feasible points" in message
        _, pool = pools[0]
        assert pool.shape[0] == 64
        assert torch.equal(
            points[0], pool[int((pool * context.acquisition.weights).sum(-1).argmax())]
        )  # type: ignore[union-attr,operator]
        assert bool(context.constraints.isFeasible(points).all())

    def test_nothing_is_logged_when_the_search_ends_on_a_feasible_point(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG, logger=OPTIMIZER_LOGGER):
            small().optimize(self.context(), 2)

        assert [r for r in caplog.records if r.name == OPTIMIZER_LOGGER] == []


class TestWhatReachesTheEngine:
    def test_the_assignments_and_the_settings_of_the_configuration_are_given(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        context = interactionContext([1.0, 3.0, 2.0], [0.0, 0.0, 0.0])
        calls = recordSearches(monkeypatch, MIXED_SEARCH)

        small(num_restarts=3, raw_samples=16, max_iterations=11).optimize(context, 1)

        (call,) = calls
        assert call["fixed_features_list"] == [
            {0: 1.0, 1: 0.0, 2: 0.0},
            {0: 0.0, 1: 1.0, 2: 0.0},
            {0: 0.0, 1: 0.0, 2: 1.0},
        ]
        assert call["acq_function"] is context.acquisition
        assert torch.equal(call["bounds"], context.encoder.unit_bounds)
        assert call["q"] == 1
        assert call["num_restarts"] == 3
        assert call["raw_samples"] == 16
        assert call["options"]["maxiter"] == 11

    def test_the_linear_constraints_of_the_context_are_given_to_the_mixed_search(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        space = SearchSpace(
            [Categorical("kind", KINDS), Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)],
            constraints=[
                LinearConstraint({"x": 1.0, "y": 1.0}, 1.2, "<="),
                LinearConstraint({"x": 1.0, "y": -1.0}, 0.0, "="),
            ],
        )
        context = weightedContext(space, [0.0, 1.0, 0.0, 1.0, 1.0])
        calls = recordSearches(monkeypatch, MIXED_SEARCH)

        small(num_restarts=3, raw_samples=16).optimize(context, 1)

        (call,) = calls
        assert call["inequality_constraints"] is context.constraints.inequality
        assert call["equality_constraints"] is context.constraints.equality
        assert call["nonlinear_inequality_constraints"] is None
        assert call["options"]["n_burnin"] == small().config.sampling.polytope_burn_in
        assert call["options"]["n_thinning"] == small().config.sampling.polytope_thinning
        assert "ic_generator" not in call

    def test_a_space_without_unordered_choices_has_one_search_that_is_not_the_mixed_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        space = SearchSpace([Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)])
        context = weightedContext(space, [1.0, 1.0])
        mixed = recordSearches(monkeypatch, MIXED_SEARCH)
        plain = recordSearches(monkeypatch, f"{MIXED_MODULE}.optimize_acqf")

        point = small().optimize(context, 1)[0]

        assert mixed == []
        assert len(plain) == 1
        assert "fixed_features_list" not in plain[0]
        assert torch.allclose(point, torch.ones(2, dtype=torch.float64))

    def test_the_two_optimizers_agree_where_there_is_nothing_to_enumerate(self) -> None:
        # The setting of the cap does not matter without unordered choices: the same optimum,
        # up to the convergence of the solver.
        space = SearchSpace(
            [Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)],
            constraints=[LinearConstraint({"x": 1.0, "y": 1.0}, 1.2, "<=")],
        )

        mixed = small(max_categorical_combinations=1).optimize(
            weightedContext(space, [1.0, 2.0]), 1
        )
        relaxed = BotorchRelaxedOptimizer(
            BotorchRelaxedConfig(num_restarts=4, raw_samples=64)
        ).optimize(weightedContext(space, [1.0, 2.0]), 1)

        assert torch.allclose(mixed, relaxed, atol=1e-6)
        assert mixed[0].tolist() == pytest.approx([0.2, 1.0], abs=1e-6)


class TestReproducibility:
    """Every random number comes from the generator of the context, the subset of the
    assignments included (specification 3.7, 6).
    """

    def test_the_same_generator_seed_gives_the_same_points(self, kinds: Problem) -> None:
        first = small().optimize(reproducible(kinds, 0.5, 11), 3)
        second = small().optimize(reproducible(kinds, 0.5, 11), 3)

        assert torch.equal(first, second)

    def test_the_global_random_state_of_torch_neither_matters_nor_changes(
        self, kinds: Problem
    ) -> None:
        one = reproducible(kinds, 0.5, 11)
        two = reproducible(kinds, 0.5, 11)
        torch.manual_seed(1)
        state = torch.get_rng_state()

        first = small().optimize(one, 3)
        after = torch.get_rng_state()
        torch.manual_seed(2)
        second = small().optimize(two, 3)

        assert torch.equal(first, second)
        assert torch.equal(state, after)

    def test_using_the_generator_advances_it(self, kinds: Problem) -> None:
        context = kinds.context(0.5, seed=11)
        before = context.generator.get_state()

        small().optimize(context, 1)

        assert not torch.equal(before, context.generator.get_state())

    def test_the_seed_reaches_the_fallback_pool(self, monkeypatch: pytest.MonkeyPatch) -> None:
        failSearches(monkeypatch, [1.0, 1.0], f"{MIXED_MODULE}.optimize_acqf")
        space = makeSpace()

        def pick(seed: int) -> torch.Tensor:
            context = weightedContext(space, [1.0, 1.0], seed=seed)
            return small(fallback_pool_size=64).optimize(context, 1)

        assert torch.equal(pick(1), pick(1))
        assert not torch.equal(pick(1), pick(2))
