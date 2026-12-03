"""Unit tests for the `random_candidates_v1` optimizer (roadmap task P5-14, specification 5.8).

What is tested: the registration and the tags, that the result is feasible and the best of the
candidates that were scored (and beats their median), that every feature of a problem that
the entry declares as supported works (specification 10.6), that a batch is made of points
that complement each other, that the pool is drawn once, deduplicated and scored in chunks
with the gradient off, that a score that is not a number is an error, that an acquisition that
is not differentiable works where the gradient-based optimizers are refused at the
compatibility check, and that the same generator seed gives the same points.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import pytest
import torch
from botorch.acquisition.analytic import UpperConfidenceBound
from optimizer_fakes import makeAcquisition, makeContext, makeSpace
from relaxed_fixtures import (
    OneHotInteraction,
    WeightedSum,
    contextOf,
    spyOn,
    weightedContext,
)
from torch import Tensor

from planexs import (
    Categorical,
    Choice,
    Integer,
    LinearConstraint,
    NonlinearConstraint,
    Real,
    SearchSpace,
)
from planexs.core.checkCompatibility import checkCompatibility
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.DeclaredParticipant import DeclaredParticipant
from planexs.core.KindTable import KindTable
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig
from planexs.encoding.sampleFeasibleEncoded import sampleFeasibleEncoded
from planexs.encoding.torch_runtime import torchGenerator
from planexs.optimizers.AbstractRelaxedOptimizer import AbstractRelaxedOptimizer
from planexs.optimizers.BotorchRelaxedConfig import BotorchRelaxedConfig
from planexs.optimizers.BotorchRelaxedOptimizer import BotorchRelaxedOptimizer
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.OptimizerError import OptimizerError
from planexs.optimizers.optimizerRegistry import optimizerRegistry
from planexs.optimizers.RandomCandidatesConfig import RandomCandidatesConfig
from planexs.optimizers.RandomCandidatesOptimizer import (
    RandomCandidatesOptimizer,
    _distinct,
)

#: Where the optimizer looks up the feasible sampler and where it logs, for the tests that
#: look at the pool it draws and at its warning.
MODULE = "planexs.optimizers.RandomCandidatesOptimizer"
SAMPLER = f"{MODULE}.sampleFeasibleEncoded"

#: The relative slack that a constraint is checked with in natural values: the encoded check
#: has its own tolerance, and a decoded value is rounded once more.
SLACK = 1e-5

#: How far the value of the best point of the default pool may be from the optimum on the
#: edge of the constraint of `makeSpace` (`u_x + u_y = 1.2`, value 1.2). Measured on 20 seeds,
#: 1024 candidates leave a gap of 0.0033 at most: 0.02 is six times the worst gap measured, and
#: a pool that was not searched properly (a few dozen candidates) leaves more.
OPTIMUM_GAP = 0.02

#: The same, for the smooth interior optimum of `Bowl`, in squared distance to it. Measured on
#: 20 seeds, 1024 candidates leave 0.00065 at most and 16 candidates 0.039: 0.005 is about
#: seven times the worst gap of the default pool, and a pool of a few dozen does not pass.
BOWL_GAP = 0.005

#: Where the maximum of `Bowl` is.
BOWL_CENTER = (0.3, 0.6)

KINDS = ["a", "b", "c"]


def small(**overrides: Any) -> RandomCandidatesOptimizer:
    """The optimizer with a small pool: these tests check behaviour and not the quality of a
    solution, except where they say so.

    Args:
        **overrides: Fields of `RandomCandidatesConfig` to set.
    """
    fields: dict[str, Any] = {"n_candidates": 256}
    fields.update(overrides)
    return RandomCandidatesOptimizer(RandomCandidatesConfig(**fields))


class FarthestFromPending(WeightedSum):
    """A native acquisition that takes the pending points into account: a weighted sum of the
    coordinates until there is a pending point, and then the distance to the nearest one.

    A batch built from it spreads out: the first point is the corner of the box, and each next
    one is the farthest from those chosen before. It is how a test sees that the points of a
    batch complement each other.
    """

    X_pending: Tensor | None = None

    def forward(self, X: Tensor) -> Tensor:
        """The weighted sum, or the distance to the nearest pending point."""
        self.calls += 1
        if self.X_pending is None:
            return (X * self.weights).sum(dim=(-2, -1))
        return torch.cdist(X.squeeze(-2), self.X_pending).min(dim=-1).values


class Bowl(WeightedSum):
    """A native acquisition with one smooth maximum inside the unit square, at `BOWL_CENTER`:
    minus the squared distance to it. It is where looking at candidates is judged by how close
    it comes to the maximum, which it never reaches exactly.
    """

    def forward(self, X: Tensor) -> Tensor:
        """Minus the squared distance of each candidate to the center."""
        self.calls += 1
        center = torch.tensor(BOWL_CENTER, dtype=X.dtype)
        return -((X.squeeze(-2) - center) ** 2).sum(dim=-1)


def squaredDistanceToBowl(point: Tensor) -> float:
    """The squared distance of an encoded point to the maximum of `Bowl`."""
    return float(((point - torch.tensor(BOWL_CENTER, dtype=point.dtype)) ** 2).sum())


class FromFunction(WeightedSum):
    """A native acquisition whose score is a function of the candidates, which records what it
    was called with.

    Args:
        function: Maps the candidates, shape `(m, 1, d)`, to their scores.
        n_columns: The number of encoded columns.
    """

    def __init__(self, function: Callable[[Tensor], Tensor], n_columns: int = 2) -> None:
        super().__init__([1.0] * n_columns)
        self.function = function
        self.shapes: list[tuple[int, ...]] = []
        self.gradient_enabled: list[bool] = []

    def forward(self, X: Tensor) -> Tensor:
        """The function of the candidates."""
        self.calls += 1
        self.shapes.append(tuple(X.shape))
        self.gradient_enabled.append(torch.is_grad_enabled())
        return self.function(X)


def staircase(X: Tensor) -> Tensor:
    """A score that is not differentiable: it has no gradient to follow, and no `grad_fn`."""
    return torch.floor(4 * X.sum(dim=(-2, -1)).detach())


def recordPools(monkeypatch: pytest.MonkeyPatch) -> list[tuple[dict[str, Any], Tensor]]:
    """Makes the optimizer's draws of candidates visible, and leaves them as they are.

    Args:
        monkeypatch: The fixture of the test, which puts the real function back afterwards.

    Returns:
        The list that the keyword arguments of each call, with the points it returned, are
        appended to. The size of the draw is `kwargs["n"]`.
    """
    draws: list[tuple[dict[str, Any], Tensor]] = []

    def sample(encoder: Any, constraints: Any, n: int, **kwargs: Any) -> Tensor:
        points = sampleFeasibleEncoded(encoder, constraints, n, **kwargs)
        draws.append(({"n": n, **kwargs}, points))
        return points

    monkeypatch.setattr(SAMPLER, sample)
    return draws


def scoresOf(context: OptimizerContext, points: Tensor) -> Tensor:
    """The acquisition at each row of `points`, as one candidate each."""
    with torch.no_grad():
        return context.acquisition(points.unsqueeze(1))


def pointSet(points: Tensor) -> set[tuple[float, ...]]:
    """The rows of `points` as a set of tuples, to compare points without their order."""
    return {tuple(row) for row in points.tolist()}


def kindSpace(*constraints: Any) -> SearchSpace:
    """One unordered choice of three kinds (columns 0 to 2) and an integer (column 3)."""
    return SearchSpace(
        [Categorical("kind", KINDS), Integer("n", 0, 10)], constraints=list(constraints)
    )


def fewPoints() -> SearchSpace:
    """A space of three points: one unordered choice of three kinds."""
    return SearchSpace([Categorical("kind", KINDS)])


class TestRegistration:
    def test_the_entry_holds_the_name_the_schema_and_the_tags_of_the_card(self) -> None:
        entry = optimizerRegistry().lookup("random_candidates_v1")

        assert entry.name == "random_candidates_v1"
        assert entry.config_schema is RandomCandidatesConfig
        assert entry.needs == frozenset()
        assert entry.supports == {
            "space:categorical",
            "space:conditional",
            "constraints:linear",
            "constraints:equality",
            "constraints:nonlinear",
        }

    def test_it_supports_every_problem_feature_tag_of_the_vocabulary(self) -> None:
        # The card: "all the problem-feature tags registered in P5-11". A tag added later
        # for another feature of a problem makes this test say that the entry is to review.
        vocabulary = KindTable.default().vocabulary
        features = set(vocabulary.tags("space")) | set(vocabulary.tags("constraints"))

        assert optimizerRegistry().lookup("random_candidates_v1").supports == features

    def test_it_needs_nothing_of_the_acquisition_not_even_its_gradient(self) -> None:
        relaxed = optimizerRegistry().lookup("botorch_relaxed_v1")
        random = optimizerRegistry().lookup("random_candidates_v1")

        assert "acquisition:differentiable" in relaxed.needs
        assert "acquisition:differentiable" not in random.needs
        assert random.needs == frozenset()

    def test_it_supports_what_the_mixed_optimizer_does(self) -> None:
        mixed = optimizerRegistry().lookup("botorch_mixed_v1")
        random = optimizerRegistry().lookup("random_candidates_v1")

        assert random.supports == mixed.supports

    def test_the_description_is_one_line_and_says_what_it_does_and_what_a_batch_needs(
        self,
    ) -> None:
        description = optimizerRegistry().lookup("random_candidates_v1").description

        assert description.splitlines() == [description]
        assert "no gradient" in description
        assert "pending points" in description

    def test_it_is_the_second_family_next_to_the_gradient_based_ones(self) -> None:
        names = set(optimizerRegistry().names())

        assert {"botorch_relaxed_v1", "botorch_mixed_v1", "random_candidates_v1"} <= names
        assert not issubclass(RandomCandidatesOptimizer, AbstractRelaxedOptimizer)

    def test_a_configuration_builds_the_optimizer_that_optimizes(self) -> None:
        resolved = resolveComponent(
            optimizerRegistry(),
            {"type": "random_candidates_v1", "n_candidates": 32, "scoring_batch_size": 8},
        )

        optimizer = resolved.entry.builder(resolved.config)
        points = optimizer.optimize(makeContext(), 2)

        assert isinstance(optimizer, RandomCandidatesOptimizer)
        assert optimizer.config.n_candidates == 32
        assert points.shape == (2, 2)

    def test_importing_the_package_in_a_fresh_interpreter_registers_it(self) -> None:
        # The population rule (specification 5.12).
        program = (
            "import planexs.optimizers\n"
            "from planexs.optimizers.optimizerRegistry import optimizerRegistry\n"
            "print('random_candidates_v1' in optimizerRegistry())\n"
        )

        result = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, check=False
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "True"


class TestTheResult:
    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_every_point_is_feasible_and_snapped(self, seed: int) -> None:
        context = makeContext(generator=torchGenerator(seed, RuntimeConfig()))

        points = small().optimize(context, 3)

        assert points.shape == (3, 2)
        assert bool(context.constraints.isFeasible(points).all())
        assert torch.equal(points, context.encoder.snapColumns(points))

    def test_the_point_is_the_best_of_the_candidates_that_were_scored(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pools = recordPools(monkeypatch)
        context = makeContext()

        point = small().optimize(context, 1)[0]

        _, pool = pools[0]
        scores = scoresOf(context, pool)
        assert float(scoresOf(context, point.unsqueeze(0))) == float(scores.max())
        assert any(torch.equal(point, row) for row in pool)

    def test_the_point_beats_the_median_of_its_own_candidates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pools = recordPools(monkeypatch)
        context = contextOf(makeSpace(), WeightedSum([1.0, 2.0]))

        point = small().optimize(context, 1)[0]

        _, pool = pools[0]
        scores = scoresOf(context, pool)
        value = float(scoresOf(context, point.unsqueeze(0)))
        assert value > float(scores.median())
        assert value > float(scores.mean())
        assert value == float(scores.max())

    def test_the_default_pool_ends_within_a_stated_distance_of_the_optimum(self) -> None:
        space = SearchSpace([Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)])
        for seed in range(5):
            context = contextOf(space, Bowl([1.0, 1.0]), seed=seed)

            point = RandomCandidatesOptimizer(RandomCandidatesConfig()).optimize(context, 1)[0]

            assert squaredDistanceToBowl(point) < BOWL_GAP

    def test_a_larger_pool_finds_a_better_point(self) -> None:
        space = SearchSpace([Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)])

        def meanGap(n_candidates: int) -> float:
            gaps = []
            for seed in range(10):
                context = contextOf(space, Bowl([1.0, 1.0]), seed=seed)
                point = small(n_candidates=n_candidates).optimize(context, 1)[0]
                gaps.append(squaredDistanceToBowl(point))
            return sum(gaps) / len(gaps)

        assert meanGap(1024) < meanGap(16) / 10  # measured: about 0.00024 against 0.0145

    def test_it_is_close_to_what_the_gradient_based_search_finds_and_never_better(
        self,
    ) -> None:
        # The relaxed optimizer refines its result and reaches the edge of the constraint
        # exactly; looking at candidates only comes close, from the inside.
        relaxed = BotorchRelaxedOptimizer(BotorchRelaxedConfig(num_restarts=4, raw_samples=64))
        best = float(relaxed.optimize(makeContext(), 1)[0].sum())

        point = RandomCandidatesOptimizer(RandomCandidatesConfig()).optimize(makeContext(), 1)[
            0
        ]

        assert best == pytest.approx(1.2, abs=1e-6)
        assert best - OPTIMUM_GAP <= float(point.sum()) <= best + SLACK

    def test_the_best_unordered_choice_is_found_where_relaxing_it_cannot_find_it(self) -> None:
        # The value of a kind is a line in `n` that differs from kind to kind: the best point
        # is the end of the best line, which no relaxation of the one-hot block can tell.
        context = contextOf(kindSpace(), OneHotInteraction([0.0, 0.0, 0.0], [1.0, 3.0, -2.0]))

        point = small().optimize(context, 1)[0]

        assert context.encoder.decode(point) == {"kind": "b", "n": 10}

    @pytest.mark.parametrize(
        ("slope", "kind", "n"),
        [
            ([3.0, 1.0, -2.0], "a", 10),
            ([1.0, 3.0, -2.0], "b", 10),
            ([-2.0, 1.0, 3.0], "c", 10),
        ],
    )
    def test_each_kind_is_found_when_it_is_the_best(
        self, slope: list[float], kind: str, n: int
    ) -> None:
        context = contextOf(kindSpace(), OneHotInteraction([0.0, 0.0, 0.0], slope))

        point = small().optimize(context, 1)[0]

        assert context.encoder.decode(point) == {"kind": kind, "n": n}

    def test_the_integer_parameter_is_rounded_onto_its_grid(self) -> None:
        context = contextOf(kindSpace(), WeightedSum([0.1, 0.1, 0.1, 1.0]))

        points = small().optimize(context, 4)

        for point in points:
            n = context.encoder.decode(point)["n"]
            assert isinstance(n, int)
            assert 0 <= n <= 10

    def test_the_tensors_of_the_context_are_never_modified(self) -> None:
        pending = torch.tensor([[0.3, 0.3]], dtype=torch.float64)
        context = makeContext(pending_points=pending)
        before = pending.clone()

        small().optimize(context, 2)

        assert torch.equal(pending, before)
        assert context.pending_points is pending


class TestConditionalParameters:
    """`space:conditional`: parameters are optimized as if all were active, and the inactive
    ones are dropped when the point is decoded.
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

    @pytest.mark.parametrize("model", KINDS)
    def test_the_parameter_is_there_exactly_when_its_condition_is_met(
        self, model: str
    ) -> None:
        weights = [10.0 if kind == model else 0.0 for kind in KINDS] + [1.0, 1.0]
        context = weightedContext(self.space(), weights)

        decoded = context.encoder.decode(small().optimize(context, 1)[0])

        assert decoded["model"] == model
        assert ("extra" in decoded) is (model == "b")

    def test_no_point_of_a_batch_holds_an_inactive_parameter(
        self,
    ) -> None:
        for seed in (1, 2, 3):
            context = contextOf(self.space(), WeightedSum([0, 1.0, 0, 1.0, 1.0]), seed=seed)

            for point in small().optimize(context, 4):
                decoded = context.encoder.decode(point)
                assert ("extra" in decoded) == (decoded["model"] == "b")

    def test_an_ordered_parent_switches_its_dependent_parameter(
        self,
    ) -> None:
        space = SearchSpace(
            [
                Choice(
                    "size", [1, 2, 3], "int", is_ordered=True, dependent_parameters={3: ["x"]}
                ),
                Real("x", 0.0, 1.0),
            ]
        )
        low = weightedContext(space, [-1.0, 1.0])
        high = weightedContext(space, [1.0, 1.0])

        assert low.encoder.decode(small().optimize(low, 1)[0]) == {"size": 1}
        decoded = high.encoder.decode(small().optimize(high, 1)[0])
        # Only candidates are looked at, so `x` comes close to its best value and not to it.
        assert decoded["size"] == 3
        assert decoded["x"] > 0.95  # type: ignore[operator]


class TestEveryTagItSupports:
    """Specification 10.6: a component that declares that it supports something works with
    it. One test for each tag, and one for all of them at once.
    """

    def test_space_categorical_an_unordered_choice_is_covered_level_by_level(self) -> None:
        context = contextOf(kindSpace(), WeightedSum([0.0, 5.0, 0.0, 1.0]))

        point = small().optimize(context, 1)[0]

        assert context.encoder.decode(point)["kind"] == "b"

    def test_constraints_linear_the_inequality_holds_in_natural_values(self) -> None:
        context = makeContext()

        for point in small().optimize(context, 4):
            decoded = context.encoder.decode(point)
            assert decoded["x"] + decoded["y"] <= 12 * (1 + SLACK)  # type: ignore[operator]

    def test_constraints_linear_a_rounded_integer_never_breaks_it(self) -> None:
        space = SearchSpace(
            [Integer("a", 0, 10), Integer("b", 0, 10)],
            constraints=[LinearConstraint({"a": 1.0, "b": 1.0}, 7.0, "<=")],
        )
        context = weightedContext(space, [1.0, 2.0])

        for point in small(n_candidates=512).optimize(context, 3):
            decoded = context.encoder.decode(point)
            assert decoded["a"] + decoded["b"] <= 7  # type: ignore[operator]

    def test_constraints_equality_a_mixture_sums_to_one_in_natural_values(self) -> None:
        space = SearchSpace(
            [Real("a", 0.0, 1.0), Real("b", 0.0, 1.0), Real("c", 0.0, 1.0)],
            constraints=[LinearConstraint({"a": 1.0, "b": 1.0, "c": 1.0}, 1.0, "=")],
        )
        context = weightedContext(space, [1.0, 0.5, 0.0])

        for point in small().optimize(context, 3):
            decoded = context.encoder.decode(point)
            assert decoded["a"] + decoded["b"] + decoded["c"] == pytest.approx(1.0, abs=SLACK)  # type: ignore[operator]

    def test_constraints_equality_the_best_candidate_is_near_the_best_mixture(self) -> None:
        space = SearchSpace(
            [Real("a", 0.0, 1.0), Real("b", 0.0, 1.0), Real("c", 0.0, 1.0)],
            constraints=[LinearConstraint({"a": 1.0, "b": 1.0, "c": 1.0}, 1.0, "=")],
        )
        context = weightedContext(space, [1.0, 0.5, 0.0])

        point = small(n_candidates=256).optimize(context, 1)[0]

        # The best mixture is all `a`: value 1. The hit-and-run candidates come close:
        # measured, 256 of them give 0.917 at worst over 5 seeds.
        assert float(scoresOf(context, point.unsqueeze(0))) > 0.85

    def test_constraints_nonlinear_the_expression_holds_in_natural_values(self) -> None:
        space = SearchSpace(
            [Real("x", 0.1, 10.0), Real("y", 0.1, 10.0)],
            constraints=[NonlinearConstraint("x * y ** 2", "<=", 50.0)],
        )
        context = weightedContext(space, [1.0, 1.0])

        for point in small().optimize(context, 4):
            decoded = context.encoder.decode(point)
            assert decoded["x"] * decoded["y"] ** 2 <= 50.0 * (1 + SLACK)  # type: ignore[operator]

    def test_constraints_nonlinear_over_integers_is_honoured(self) -> None:
        space = SearchSpace(
            [Integer("a", 1, 10), Integer("b", 1, 10)],
            constraints=[NonlinearConstraint("a * b", "<=", 20.0)],
        )
        context = weightedContext(space, [1.0, 1.0])

        for point in small(n_candidates=512).optimize(context, 3):
            decoded = context.encoder.decode(point)
            assert decoded["a"] * decoded["b"] <= 20  # type: ignore[operator]

    def test_all_the_tags_at_once(self) -> None:
        # A mixture that sums to one, a nonlinear constraint, an unordered choice with a
        # parameter that only one of its levels switches on.
        space = SearchSpace(
            [
                Categorical("model", KINDS, dependent_parameters={"b": ["extra"]}),
                Real("extra", 0.0, 1.0),
                Real("a", 0.0, 1.0),
                Real("b", 0.0, 1.0),
                Real("c", 0.0, 1.0),
            ],
            constraints=[
                LinearConstraint({"a": 1.0, "b": 1.0, "c": 1.0}, 1.0, "="),
                NonlinearConstraint("a * b", ">=", 0.05),
            ],
        )
        # 7 encoded columns: three for the model, then extra, a, b and c.
        context = weightedContext(space, [1.0] * 7)

        points = small(n_candidates=512).optimize(context, 3)

        assert bool(context.constraints.isFeasible(points).all())
        for point in points:
            decoded = context.encoder.decode(point)
            assert ("extra" in decoded) == (decoded["model"] == "b")
            assert decoded["a"] + decoded["b"] + decoded["c"] == pytest.approx(1.0, abs=SLACK)  # type: ignore[operator]
            assert decoded["a"] * decoded["b"] >= 0.05 * (1 - SLACK)  # type: ignore[operator]


def pairwiseGap(points: Tensor) -> float:
    """The smallest distance between two different rows of `points`."""
    distances = torch.cdist(points, points)
    distances.fill_diagonal_(torch.inf)
    return float(distances.min())


class TestABatch:
    """FR10: the points of a batch complement each other, each chosen point being pending for
    the choice of the next, and are distinct.
    """

    def test_a_batch_of_three_has_three_distinct_feasible_points(self) -> None:
        context = contextOf(makeSpace(), FarthestFromPending([1.0, 1.0]))

        points = small().optimize(context, 3)

        assert points.shape == (3, 2)
        assert len(pointSet(points)) == 3
        assert bool(context.constraints.isFeasible(points).all())

    def test_an_acquisition_that_takes_pending_points_into_account_spreads_the_batch_out(
        self,
    ) -> None:
        spread = contextOf(makeSpace(), FarthestFromPending([1.0, 1.0]))
        blind = contextOf(makeSpace(), WeightedSum([1.0, 1.0]))

        spread_points = small(n_candidates=512).optimize(spread, 3)
        blind_points = small(n_candidates=512).optimize(blind, 3)

        # The first point is the best by the sum, the next ones are the farthest from the
        # points before them: far from each other, where the three best candidates by the
        # sum alone lie next to one another along the edge of the constraint.
        assert pairwiseGap(spread_points) > 0.4
        assert pairwiseGap(blind_points) < 0.1

    def test_each_point_is_made_pending_for_the_choice_of_the_next(self) -> None:
        acquisition = FarthestFromPending([1.0, 1.0])
        context = contextOf(makeSpace(), acquisition)
        record: list[Any] = []
        spyOn(acquisition, "set_X_pending", record)

        points = small().optimize(context, 3)

        assert len(record) == 2
        assert torch.equal(record[0], points[:1])
        assert torch.equal(record[1], points[:2])

    def test_the_pending_points_of_the_context_stay_pending_through_the_batch(self) -> None:
        acquisition = FarthestFromPending([1.0, 1.0])
        pending = torch.tensor([[0.05, 0.05], [0.9, 0.1]], dtype=torch.float64)
        context = contextOf(makeSpace(), acquisition)
        context = OptimizerContext(
            acquisition=acquisition,
            encoder=context.encoder,
            constraints=context.constraints,
            generator=context.generator,
            pending_points=pending,
        )
        record: list[Any] = []
        spyOn(acquisition, "set_X_pending", record)

        points = small().optimize(context, 3)

        assert len(record) == 2
        assert torch.equal(record[0], torch.cat([pending, points[:1]]))
        assert torch.equal(record[1], torch.cat([pending, points[:2]]))

    def test_one_point_never_touches_the_pending_set_of_the_acquisition(self) -> None:
        acquisition = FarthestFromPending([1.0, 1.0])
        record: list[Any] = []
        spyOn(acquisition, "set_X_pending", record)

        small().optimize(contextOf(makeSpace(), acquisition), 1)

        assert record == []

    def test_a_batch_never_repeats_a_point_even_if_the_acquisition_ignores_the_pending_ones(
        self,
    ) -> None:
        # `WeightedSum` accepts pending points and does not use them: left to itself, the best
        # candidate would be chosen again and again.
        context = contextOf(makeSpace(), WeightedSum([1.0, 1.0]))

        points = small().optimize(context, 5)

        assert len(pointSet(points)) == 5

    def test_the_best_points_come_first_when_the_acquisition_ignores_the_pending_ones(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pools = recordPools(monkeypatch)
        context = contextOf(makeSpace(), WeightedSum([1.0, 1.0]))

        points = small().optimize(context, 3)

        _, pool = pools[0]
        best = pool[scoresOf(context, pool).topk(3).indices]
        assert pointSet(points) == pointSet(best)
        assert torch.equal(points[0], best[0])

    def test_one_pool_is_drawn_for_a_batch_whatever_its_size(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pools = recordPools(monkeypatch)

        small(n_candidates=64).optimize(contextOf(makeSpace(), FarthestFromPending([1, 1])), 4)

        assert len(pools) == 1
        assert pools[0][0]["n"] == 64

    def test_the_pool_is_scored_again_after_each_point_because_the_pending_set_changed(
        self,
    ) -> None:
        acquisition = FarthestFromPending([1.0, 1.0])

        small(n_candidates=64, scoring_batch_size=64).optimize(
            contextOf(makeSpace(), acquisition), 3
        )

        assert acquisition.calls == 3

    def test_an_acquisition_that_ignores_pending_points_serves_one_point_and_refuses_a_batch(
        self,
    ) -> None:
        def analytic() -> Any:
            return UpperConfidenceBound(makeAcquisition().model, beta=0.2)

        single = small().optimize(makeContext(acquisition=analytic()), 1)
        with pytest.raises(OptimizerError, match="pending points") as caught:
            small().optimize(makeContext(acquisition=analytic()), 2)

        assert single.shape == (1, 2)
        assert caught.value.component == "acquisition_optimizer 'random_candidates_v1'"
        assert caught.value.field_path == "acquisition"

    def test_a_batch_as_large_as_the_number_of_distinct_points_has_them_all_and_no_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        context = contextOf(fewPoints(), WeightedSum([1.0, 2.0, 3.0]))

        with caplog.at_level(logging.WARNING, logger=MODULE):
            points = small().optimize(context, 3)

        kinds = [context.encoder.decode(point)["kind"] for point in points]
        assert kinds == ["c", "b", "a"]  # best first
        assert [r for r in caplog.records if r.name == MODULE] == []

    def test_a_batch_larger_than_the_pool_repeats_points_after_all_were_chosen_and_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        context = contextOf(fewPoints(), WeightedSum([1.0, 2.0, 3.0]))

        with caplog.at_level(logging.WARNING, logger=MODULE):
            points = small().optimize(context, 5)

        kinds = [context.encoder.decode(point)["kind"] for point in points]
        assert points.shape == (5, 3)
        assert kinds[:3] == ["c", "b", "a"]  # every point is chosen before one is repeated
        assert kinds[3:] == ["c", "b"]
        warnings = [r for r in caplog.records if r.name == MODULE]
        assert len(warnings) == 1
        assert warnings[0].levelno == logging.WARNING
        assert "random_candidates_v1" in warnings[0].getMessage()
        assert "3 distinct" in warnings[0].getMessage()


class TestTheCandidates:
    def test_the_pool_is_drawn_by_the_feasible_sampler_with_the_settings_of_the_configuration(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pools = recordPools(monkeypatch)
        sampling = FeasibleSamplingConfig(max_rounds=3, polytope_burn_in=7, min_draw=8)

        small(n_candidates=40, sampling=sampling).optimize(makeContext(), 1)

        kwargs, pool = pools[0]
        assert kwargs["n"] == 40
        assert kwargs["config"] == sampling
        assert kwargs["snap"] is True
        assert pool.shape == (40, 2)

    def test_the_seed_of_the_pool_comes_from_the_generator_and_changes_with_each_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pools = recordPools(monkeypatch)
        context = makeContext()

        small().optimize(context, 1)
        small().optimize(context, 1)
        fresh = makeContext()
        small().optimize(fresh, 1)

        first, second, again = (kwargs["seed"] for kwargs, _ in pools)
        assert first != second
        assert first == again  # the same generator seed, the same pool seed

    def test_candidates_that_are_the_same_point_once_rounded_are_scored_once(self) -> None:
        # A space of three points, a pool of 1024 draws: the acquisition sees three rows.
        acquisition = FromFunction(lambda X: X.sum(dim=(-2, -1)), n_columns=3)

        small(n_candidates=1024).optimize(contextOf(fewPoints(), acquisition), 1)

        assert acquisition.shapes == [(3, 1, 3)]

    def test_the_candidates_are_scored_in_the_order_in_which_they_were_drawn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pools = recordPools(monkeypatch)
        acquisition = FromFunction(lambda X: torch.zeros(X.shape[0], dtype=X.dtype))
        space = SearchSpace([Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)])

        points = small().optimize(contextOf(space, acquisition), 3)

        # Every score is the same, so the first candidates drawn are the ones that are chosen.
        _, pool = pools[0]
        assert torch.equal(points, pool[:3])

    def test_a_pool_that_repeats_points_gives_the_first_of_each_in_the_order_drawn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pools = recordPools(monkeypatch)
        acquisition = FromFunction(lambda X: torch.zeros(X.shape[0], dtype=X.dtype), 3)
        context = contextOf(fewPoints(), acquisition)

        points = small(n_candidates=64).optimize(context, 3)

        _, pool = pools[0]
        assert pool.shape[0] == 64
        assert torch.equal(points, _distinct(pool))

    def test_a_candidate_is_kept_only_if_the_constraints_themselves_accept_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The sampler is told to accept anything, so its pool holds points that break the
        # constraint of the context, which has its own, strict tolerance: the best point of
        # the pool by the acquisition is one of them, and must not be the one returned.
        space = SearchSpace(
            [Real("x", 0.1, 10.0), Real("y", 0.1, 10.0)],
            constraints=[NonlinearConstraint("x * y", "<=", 5.0)],
        )
        context = weightedContext(space, [1.0, 1.0])
        pools = recordPools(monkeypatch)
        lax = FeasibleSamplingConfig(feasibility_tolerance=1e9)

        point = small(sampling=lax).optimize(context, 1)[0]

        _, pool = pools[0]
        assert not bool(context.constraints.isFeasible(pool).all())  # the pool does hold some
        assert bool(context.constraints.isFeasible(point))

    def test_a_pool_without_an_acceptable_point_is_an_error_that_says_why(self) -> None:
        space = SearchSpace(
            [Real("x", 0.1, 10.0), Real("y", 0.1, 10.0)],
            constraints=[NonlinearConstraint("x * y", "<=", -1.0)],
        )
        lax = FeasibleSamplingConfig(feasibility_tolerance=1e9)

        with pytest.raises(RuntimeError, match="tolerance of the sampling settings"):
            small(sampling=lax).optimize(weightedContext(space, [1.0, 1.0]), 1)

    def test_infeasible_constraints_raise_instead_of_returning_violating_points(self) -> None:
        space = SearchSpace(
            [Real("x", 0.1, 1.0), Real("y", 0.1, 1.0)],
            constraints=[NonlinearConstraint("x * y", "<=", -1.0)],
        )

        with pytest.raises(RuntimeError, match="no point satisfying"):
            small().optimize(weightedContext(space, [1.0, 1.0]), 1)


class TestDistinct:
    def test_it_keeps_the_first_of_each_row_in_the_order_of_first_occurrence(self) -> None:
        points = torch.tensor([[2.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [1.0, 0.0]])

        result = _distinct(points)

        assert result.tolist() == [[2.0, 0.0], [1.0, 0.0], [3.0, 0.0]]

    def test_rows_without_repeats_come_back_unchanged(self) -> None:
        points = torch.rand(
            7, 3, dtype=torch.float64, generator=torchGenerator(0, RuntimeConfig())
        )

        assert torch.equal(_distinct(points), points)

    def test_identical_rows_give_one(self) -> None:
        assert _distinct(torch.ones(5, 2)).tolist() == [[1.0, 1.0]]

    def test_the_dtype_is_kept(self) -> None:
        assert _distinct(torch.zeros(3, 2, dtype=torch.float32)).dtype == torch.float32


class TestScoring:
    @staticmethod
    def space() -> SearchSpace:
        """Two reals: every candidate of a pool is a different point."""
        return SearchSpace([Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)])

    def test_the_pool_is_scored_in_chunks_of_the_batch_size(self) -> None:
        acquisition = FromFunction(lambda X: X.sum(dim=(-2, -1)))

        small(n_candidates=100, scoring_batch_size=30).optimize(
            contextOf(self.space(), acquisition), 1
        )

        assert acquisition.shapes == [(30, 1, 2), (30, 1, 2), (30, 1, 2), (10, 1, 2)]

    def test_a_batch_size_larger_than_the_pool_scores_it_in_one_call(self) -> None:
        acquisition = FromFunction(lambda X: X.sum(dim=(-2, -1)))

        small(n_candidates=100, scoring_batch_size=4096).optimize(
            contextOf(self.space(), acquisition), 1
        )

        assert acquisition.shapes == [(100, 1, 2)]

    @pytest.mark.parametrize("size", [1, 7, 100, 4096])
    def test_the_points_are_the_same_whatever_the_batch_size(self, size: int) -> None:
        reference = small(n_candidates=100, scoring_batch_size=4096).optimize(
            contextOf(self.space(), WeightedSum([1.0, 2.0])), 3
        )

        points = small(n_candidates=100, scoring_batch_size=size).optimize(
            contextOf(self.space(), WeightedSum([1.0, 2.0])), 3
        )

        assert torch.equal(points, reference)

    def test_the_gradient_is_off_while_the_pool_is_scored_and_back_on_afterwards(self) -> None:
        acquisition = FromFunction(lambda X: X.sum(dim=(-2, -1)))

        small().optimize(contextOf(self.space(), acquisition), 1)

        assert acquisition.gradient_enabled == [False]
        assert torch.is_grad_enabled()

    def test_each_candidate_is_one_point_of_the_encoded_space(self) -> None:
        acquisition = FromFunction(lambda X: X.sum(dim=(-2, -1)))

        small(n_candidates=16).optimize(contextOf(self.space(), acquisition), 1)

        (shape,) = acquisition.shapes
        assert shape[1:] == (1, 2)  # q = 1 and d columns

    @pytest.mark.parametrize("bad", [float("nan"), float("inf")])
    def test_a_score_that_is_not_a_number_or_is_plus_infinity_is_an_error(
        self, bad: float
    ) -> None:
        def scores(X: Tensor) -> Tensor:
            values = X.sum(dim=(-2, -1)).clone()
            values[3] = bad
            return values

        context = contextOf(self.space(), FromFunction(scores))

        with pytest.raises(OptimizerError, match="cannot be told") as caught:
            small(n_candidates=16).optimize(context, 1)

        assert caught.value.component == "acquisition_optimizer 'random_candidates_v1'"
        assert caught.value.field_path == "acquisition"
        assert caught.value.suggestion

    def test_minus_infinity_is_the_worst_score_and_is_allowed(self) -> None:
        def scores(X: Tensor) -> Tensor:
            total = X.sum(dim=(-2, -1))
            return torch.where(X[:, 0, 0] > 0.5, total, torch.full_like(total, -torch.inf))

        context = contextOf(self.space(), FromFunction(scores))

        point = small().optimize(context, 1)[0]

        assert float(point[0]) > 0.5
        assert float(point.sum()) > 1.5  # the best of those that were not ruled out

    def test_when_every_score_is_minus_infinity_the_first_candidate_drawn_is_returned(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pools = recordPools(monkeypatch)
        context = contextOf(
            self.space(),
            FromFunction(lambda X: torch.full((X.shape[0],), -torch.inf, dtype=X.dtype)),
        )

        points = small().optimize(context, 3)

        _, pool = pools[0]
        assert torch.equal(points, pool[:3])

    @pytest.mark.parametrize(
        "shape_of",
        [
            pytest.param(lambda scores: scores.unsqueeze(-1), id="column"),
            pytest.param(lambda scores: scores.sum(), id="scalar"),
            pytest.param(lambda scores: scores[:-1], id="one-short"),
        ],
    )
    def test_an_acquisition_that_does_not_give_one_score_per_candidate_is_an_error(
        self, shape_of: Callable[[Tensor], Tensor]
    ) -> None:
        context = contextOf(
            self.space(), FromFunction(lambda X: shape_of(X.sum(dim=(-2, -1))))
        )

        with pytest.raises(OptimizerError, match="one score for each candidate") as caught:
            small(n_candidates=16).optimize(context, 1)

        assert caught.value.field_path == "acquisition"


class TestANonDifferentiableAcquisition:
    """The reason for the optimizer: an acquisition with no gradient to follow."""

    @staticmethod
    def participant(name: str) -> DeclaredParticipant:
        entry = optimizerRegistry().lookup(name)
        return DeclaredParticipant.fromEntry("acquisition_optimizer", entry)

    @staticmethod
    def stepAcquisition(*tags: str) -> DeclaredParticipant:
        """A stand-in for the builder of a staircase acquisition, which declares the tags it
        supports: not `acquisition:differentiable`, which it could not honour.
        """
        return DeclaredParticipant(
            label="acquisition 'staircase_v1'", supports=frozenset(tags)
        )

    def test_the_optimizer_works_with_it_and_finds_the_top_step(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pools = recordPools(monkeypatch)
        context = contextOf(makeSpace(), FromFunction(staircase))

        points = small().optimize(context, 2)

        _, pool = pools[0]
        top = float(scoresOf(context, pool).max())
        assert top == 4.0  # the sum reaches 1.0 and more inside the constraint
        for point in points:
            assert float(scoresOf(context, point.unsqueeze(0))) == top
        assert bool(context.constraints.isFeasible(points).all())

    def test_the_gradient_based_optimizer_cannot_run_on_it(self) -> None:
        # Which is why it needs the tag.
        context = contextOf(makeSpace(), FromFunction(staircase))
        relaxed = BotorchRelaxedOptimizer(BotorchRelaxedConfig(num_restarts=2, raw_samples=16))

        with pytest.raises(RuntimeError, match="does not require grad"):
            relaxed.optimize(context, 1)

    @pytest.mark.parametrize("name", ["botorch_relaxed_v1", "botorch_mixed_v1"])
    def test_the_gradient_based_optimizers_are_refused_at_the_compatibility_check(
        self, name: str
    ) -> None:
        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility([self.stepAcquisition(), self.participant(name)])

        lines = caught.value.message.splitlines()
        assert "1 need is not met" in lines[0]
        assert lines[1].startswith("Need 'acquisition:differentiable'")
        assert lines[2].strip() == f"needed by: acquisition_optimizer '{name}'"
        # The message points to what would work: the acquisitions that do have a gradient.
        assert "acquisition 'log_ei_v1'" in lines[3]
        assert caught.value.suggestion

    def test_the_random_candidates_optimizer_passes_the_same_check(self) -> None:
        checkCompatibility([self.stepAcquisition(), self.participant("random_candidates_v1")])

    def test_it_also_passes_with_a_differentiable_acquisition(self) -> None:
        differentiable = self.stepAcquisition("acquisition:differentiable")

        for name in ("botorch_relaxed_v1", "botorch_mixed_v1", "random_candidates_v1"):
            checkCompatibility([differentiable, self.participant(name)])


class TestReproducibility:
    def test_the_same_generator_seed_gives_the_same_points(self) -> None:
        first = small().optimize(
            contextOf(makeSpace(), FarthestFromPending([1, 1]), seed=9), 3
        )
        second = small().optimize(
            contextOf(makeSpace(), FarthestFromPending([1, 1]), seed=9), 3
        )

        assert torch.equal(first, second)

    def test_another_generator_seed_gives_other_points(self) -> None:
        first = small().optimize(contextOf(makeSpace(), WeightedSum([1, 1]), seed=1), 3)
        second = small().optimize(contextOf(makeSpace(), WeightedSum([1, 1]), seed=2), 3)

        assert not torch.equal(first, second)

    def test_the_global_random_state_of_torch_neither_matters_nor_changes(self) -> None:
        # An acquisition that draws from the global state: the optimizer sets it from the
        # generator for the scoring, and puts it back.
        def noisy(X: Tensor) -> Tensor:
            return X.sum(dim=(-2, -1)) + 0.1 * torch.rand(X.shape[0], dtype=X.dtype)

        def run() -> Tensor:
            return small().optimize(contextOf(makeSpace(), FromFunction(noisy)), 3)

        torch.manual_seed(0)
        first = run()
        torch.manual_seed(12345)
        before = torch.get_rng_state()
        second = run()
        after = torch.get_rng_state()

        assert torch.equal(first, second)
        assert torch.equal(before, after)

    def test_the_noise_of_that_acquisition_does_depend_on_the_global_state(self) -> None:
        # The check above would pass vacuously if the acquisition were deterministic.
        X = torch.zeros(4, 1, 2, dtype=torch.float64)

        torch.manual_seed(0)
        first = 0.1 * torch.rand(X.shape[0], dtype=X.dtype)
        torch.manual_seed(1)
        second = 0.1 * torch.rand(X.shape[0], dtype=X.dtype)

        assert not torch.equal(first, second)

    def test_using_the_generator_advances_it(self) -> None:
        context = makeContext()
        before = context.generator.get_state()

        small().optimize(context, 1)

        assert not torch.equal(context.generator.get_state(), before)

    def test_it_works_in_single_precision(self) -> None:
        single = RuntimeConfig(dtype="float32")
        context = makeContext(single)

        points = small().optimize(context, 2)

        assert points.dtype == torch.float32
        assert bool(context.constraints.isFeasible(points).all())
