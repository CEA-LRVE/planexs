"""Unit tests for the `botorch_relaxed_v1` optimizer (roadmap task P5-12, specification 5.8,
FR9, FR10, FR17).

What is tested: the registration, the result on a problem with a nonlinear constraint
(feasible, and as good as the legacy alpha layer's on the same acquisition), the batch
(distinct points, each pending for the next), the fallback (the neighbouring roundings, then a
pool of random feasible points, with a warning), what reaches the engine from the
configuration, and that every random number comes from the generator of the context.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from typing import Any, ClassVar

import pytest
import torch
from botorch.acquisition.analytic import UpperConfidenceBound
from botorch.optim.initializers import gen_batch_initial_conditions
from optimizer_fakes import makeContext, makeSpace
from relaxed_fixtures import (
    OPTIMIZER_LOGGER,
    Problem,
    WeightedSum,
    failSearches,
    fitProblem,
    recordPools,
    recordSearches,
    spyOn,
    valueOf,
    weightedContext,
)

from planexs import (
    Choice,
    Integer,
    LinearConstraint,
    NonlinearConstraint,
    Real,
    SearchSpace,
)
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig
from planexs.optimizers.AbstractOptimizer import AbstractOptimizer
from planexs.optimizers.BotorchRelaxedConfig import BotorchRelaxedConfig
from planexs.optimizers.BotorchRelaxedOptimizer import BotorchRelaxedOptimizer
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.OptimizerError import OptimizerError
from planexs.optimizers.optimizerRegistry import optimizerRegistry

#: How far the acquisition value of the optimizer's point may be from the legacy layer's, on
#: the same acquisition. The two searches maximize the same function from different starting
#: points, so they reach the same maximum up to the convergence of the solver: they differ by
#: about 1e-10 on values of order 1, and 1e-4 leaves room for another platform's arithmetic
#: without letting a search that stops short of the maximum pass.
PARITY_TOLERANCE = 1e-4

#: The relative slack that a constraint is checked with in natural values, as in the legacy
#: tests: the encoded check has its own tolerance, and a decoded value is rounded once more.
SLACK = 1e-5


def small(**overrides: Any) -> BotorchRelaxedOptimizer:
    """The optimizer with small budgets: these tests check behaviour and not the quality of
    a solution.

    Args:
        **overrides: Fields of `BotorchRelaxedConfig` to set.
    """
    fields: dict[str, Any] = {"num_restarts": 4, "raw_samples": 128}
    fields.update(overrides)
    return BotorchRelaxedOptimizer(BotorchRelaxedConfig(**fields))


@pytest.fixture(scope="module")
def nonlinear() -> Problem:
    """Maximize `x + y` on two reals under the nonlinear constraint `x * y ** 2 <= 50`."""
    space = SearchSpace(
        [Real("x", 0.1, 10.0), Real("y", 0.1, 10.0)],
        constraints=[NonlinearConstraint("x * y ** 2", "<=", 50.0)],
    )
    return fitProblem(space, lambda p: p["x"] + p["y"])  # type: ignore[operator]


def pairwiseGap(points: torch.Tensor) -> float:
    """The smallest distance between two different rows of `points`."""
    distances = torch.cdist(points, points)
    distances.fill_diagonal_(torch.inf)
    return float(distances.min())


class TestRegistration:
    def test_the_real_registry_holds_it_with_the_tags_of_the_card(self) -> None:
        entry = optimizerRegistry().lookup("botorch_relaxed_v1")

        assert entry.name == "botorch_relaxed_v1"
        assert entry.config_schema is BotorchRelaxedConfig
        assert entry.needs == {"acquisition:differentiable"}
        assert entry.supports == {
            "constraints:linear",
            "constraints:equality",
            "constraints:nonlinear",
            "space:conditional",
        }

    def test_it_does_not_claim_the_categorical_spaces(self) -> None:
        # Unordered choices are relaxed and rounded by this search, which is not what to do
        # with them: their enumeration is another optimizer's job, and the compatibility
        # check must be able to say so.
        assert (
            "space:categorical"
            not in optimizerRegistry().lookup("botorch_relaxed_v1").supports
        )

    def test_it_needs_nothing_of_the_acquisition_but_its_gradient(self) -> None:
        # Pending points are not a need: an analytic acquisition serves a batch of one.
        assert optimizerRegistry().lookup("botorch_relaxed_v1").needs == {
            "acquisition:differentiable"
        }

    def test_the_description_is_one_line(self) -> None:
        description = optimizerRegistry().lookup("botorch_relaxed_v1").description

        assert description.strip()
        assert description.splitlines() == [description]

    def test_the_description_says_what_a_batch_needs(self) -> None:
        # What a batch means for an acquisition that cannot take pending points is said where
        # a person choosing an optimizer reads, since it is not a tag: the same optimizer
        # serves that acquisition for one point (decision 4 of roadmap task P5-11).
        description = optimizerRegistry().lookup("botorch_relaxed_v1").description

        assert "pending points" in description
        assert "batch" in description

    def test_a_configuration_builds_the_optimizer_that_optimizes(
        self, nonlinear: Problem
    ) -> None:
        resolved = resolveComponent(
            optimizerRegistry(),
            {"type": "botorch_relaxed_v1", "num_restarts": 3, "raw_samples": 32},
        )

        optimizer = resolved.entry.builder(resolved.config)
        points = optimizer.optimize(nonlinear.context(0.5), 2)

        assert isinstance(optimizer, AbstractOptimizer)
        assert isinstance(optimizer, BotorchRelaxedOptimizer)
        assert optimizer.config.num_restarts == 3
        assert points.shape == (2, 2)

    def test_importing_the_package_in_a_fresh_interpreter_registers_it(self) -> None:
        # The population rule (specification 5.12): the package imports the module, so that a
        # study that imports the package finds the optimizer without importing anything else.
        program = (
            "import planexs.optimizers\n"
            "from planexs.optimizers.optimizerRegistry import optimizerRegistry\n"
            "print(optimizerRegistry().names())\n"
        )

        result = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, check=False
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "['botorch_relaxed_v1']"


class TestTheResultOnANonlinearConstraint:
    """The first Done-when of the card: every point is feasible, and its acquisition value is
    within a stated tolerance of the legacy result for the same acquisition.
    """

    @pytest.mark.parametrize("alpha", [0.0, 0.5])
    def test_the_point_is_feasible_and_as_good_as_the_legacy_one(
        self, nonlinear: Problem, alpha: float
    ) -> None:
        legacy_acquisition = nonlinear.acquisition(alpha)
        relaxed = nonlinear.strategy._optimizeOne(
            legacy_acquisition, nonlinear.encoder, nonlinear.constraints, 0
        )
        legacy_point = nonlinear.strategy._resolveCandidate(
            legacy_acquisition, nonlinear.encoder, nonlinear.constraints, relaxed, 0
        )
        acquisition = nonlinear.acquisition(alpha)

        points = small().optimize(nonlinear.context(alpha, acquisition=acquisition), 1)

        assert bool(nonlinear.constraints.isFeasible(points).all())
        value = valueOf(acquisition, points[0])
        reference = valueOf(legacy_acquisition, legacy_point)
        assert value == pytest.approx(reference, abs=PARITY_TOLERANCE)

    def test_every_point_of_a_batch_satisfies_the_constraint_in_natural_values(
        self, nonlinear: Problem
    ) -> None:
        points = small().optimize(nonlinear.context(0.0), 3)

        for point in points:
            decoded = nonlinear.encoder.decode(point)
            assert decoded["x"] * decoded["y"] ** 2 <= 50.0 * (1 + SLACK)  # type: ignore[operator]

    def test_the_best_point_sits_on_the_boundary_of_the_constraint(
        self, nonlinear: Problem
    ) -> None:
        # Maximizing `x + y` under `x * y ** 2 <= 50`: the gradient search reaches the boundary
        # and does not stop at a safe interior point.
        point = small().optimize(nonlinear.context(0.0), 1)[0]

        decoded = nonlinear.encoder.decode(point)
        assert decoded["x"] * decoded["y"] ** 2 > 0.8 * 50.0  # type: ignore[operator]

    def test_infeasible_constraints_raise_instead_of_returning_violating_points(self) -> None:
        space = SearchSpace(
            [Real("x", 0.1, 1.0), Real("y", 0.1, 1.0)],
            constraints=[NonlinearConstraint("x * y", "<=", -1.0)],
        )

        with pytest.raises(RuntimeError, match="no point satisfying"):
            small().optimize(weightedContext(space, [1.0, 1.0]), 1)


class TestConstraintsOfOtherKinds:
    def test_a_mixture_and_a_nonlinear_constraint_hold_together(self) -> None:
        # FR9 and FR17 at once: an equality that the polytope sampler meets exactly, and a
        # nonlinear inequality that the starting points are drawn for.
        space = SearchSpace(
            [Real("a", 0.0, 1.0), Real("b", 0.0, 1.0), Real("c", 0.0, 1.0)],
            constraints=[
                LinearConstraint({"a": 1.0, "b": 1.0, "c": 1.0}, 1.0, "="),
                NonlinearConstraint("a * b", ">=", 0.05),
            ],
        )
        problem = fitProblem(space, lambda p: p["c"], minimize=True)  # type: ignore[arg-type,return-value]

        points = small().optimize(problem.context(0.3), 3)

        for point in points:
            decoded = problem.encoder.decode(point)
            assert decoded["a"] + decoded["b"] + decoded["c"] == pytest.approx(1.0, abs=1e-5)  # type: ignore[operator]
            assert decoded["a"] * decoded["b"] >= 0.05 * (1 - 1e-4)  # type: ignore[operator]

    def test_integer_rounding_never_breaks_a_linear_constraint(self) -> None:
        space = SearchSpace(
            [Integer("a", 0, 10), Integer("b", 0, 10)],
            constraints=[LinearConstraint({"a": 1.0, "b": 1.0}, 7.0, "<=")],
        )

        point = small().optimize(weightedContext(space, [1.0, 2.0]), 1)[0]

        decoded = weightedContext(space, [1.0, 2.0]).encoder.decode(point)
        assert decoded["a"] + decoded["b"] <= 7  # type: ignore[operator]
        assert decoded["b"] == 7  # the best integer point of `a + 2 * b` under `a + b <= 7`

    def test_a_nonlinear_constraint_over_integers_is_honoured(self) -> None:
        space = SearchSpace(
            [Integer("a", 1, 10), Integer("b", 1, 10)],
            constraints=[NonlinearConstraint("a * b", "<=", 20.0)],
        )
        context = weightedContext(space, [1.0, 1.0])

        points = small().optimize(context, 3)

        for point in points:
            decoded = context.encoder.decode(point)
            assert decoded["a"] * decoded["b"] <= 20  # type: ignore[operator]


class TestConditionalParameters:
    """`space:conditional`: parameters are optimized as if all were active, and the inactive
    ones are dropped when the point is decoded.
    """

    @staticmethod
    def space() -> SearchSpace:
        return SearchSpace(
            [
                Choice(
                    "size",
                    [1, 2, 3],
                    "int",
                    is_ordered=True,
                    dependent_parameters={3: ["extra"]},
                ),
                Real("extra", 0.0, 1.0),
            ]
        )

    def test_a_point_whose_condition_is_not_met_drops_the_parameter(self) -> None:
        # The best point has the smallest `size`, for which `extra` is inactive.
        context = weightedContext(self.space(), [-1.0, 1.0])

        point = small().optimize(context, 1)[0]

        assert context.encoder.decode(point) == {"size": 1}

    def test_a_point_whose_condition_is_met_keeps_it(self) -> None:
        context = weightedContext(self.space(), [1.0, 1.0])

        point = small().optimize(context, 1)[0]

        assert context.encoder.decode(point) == {"size": 3, "extra": 1.0}

    def test_the_ordered_parent_is_rounded_onto_one_of_its_levels(self) -> None:
        context = weightedContext(self.space(), [1.0, 1.0])

        point = small().optimize(context, 1)[0]

        assert torch.equal(point, context.encoder.snapColumns(point))


class TestABatch:
    """The second Done-when of the card, and FR10: the points of a batch complement each
    other.
    """

    @pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
    def test_a_batch_of_three_has_three_distinct_feasible_points(
        self, nonlinear: Problem, alpha: float
    ) -> None:
        points = small().optimize(nonlinear.context(alpha, seed=3), 3)

        assert points.shape == (3, 2)
        assert len({tuple(row) for row in points.tolist()}) == 3
        assert pairwiseGap(points) > 1e-3
        assert bool(nonlinear.constraints.isFeasible(points).all())

    def test_each_point_is_made_pending_for_the_search_of_the_next(
        self, nonlinear: Problem
    ) -> None:
        acquisition = nonlinear.acquisition(0.5)
        context = nonlinear.context(0.5, acquisition=acquisition)
        record: list[Any] = []
        spyOn(acquisition, "set_X_pending", record)

        points = small().optimize(context, 3)

        # After the first point and after the second, and not after the last: no search
        # follows it, and the acquisition is not told of a point that nothing is chosen with.
        assert len(record) == 2
        assert torch.equal(record[0], points[:1])
        assert torch.equal(record[1], points[:2])

    def test_the_pending_points_of_the_context_stay_pending_through_the_batch(
        self, nonlinear: Problem
    ) -> None:
        pending = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
        acquisition = nonlinear.acquisition(0.5)
        context = nonlinear.context(0.5, acquisition=acquisition, pending_points=pending)
        record: list[Any] = []
        spyOn(acquisition, "set_X_pending", record)

        points = small().optimize(context, 3)

        # The acquisition was built with them, and `set_X_pending` replaces what it holds.
        assert torch.equal(record[0], torch.cat([pending, points[:1]]))
        assert torch.equal(record[1], torch.cat([pending, points[:2]]))
        assert torch.equal(acquisition.X_pending, torch.cat([pending, points[:2]]))  # type: ignore[arg-type]

    def test_a_point_that_is_pending_already_is_not_suggested_again(
        self, nonlinear: Problem
    ) -> None:
        pending = torch.tensor([[0.0, 1.0]], dtype=torch.float64)

        points = small().optimize(nonlinear.context(0.5, pending_points=pending), 2)

        assert float(torch.cdist(points, pending).min()) > 1e-3

    def test_the_tensors_of_the_context_are_never_modified(self, nonlinear: Problem) -> None:
        pending = torch.tensor([[0.0, 1.0], [0.5, 0.5]], dtype=torch.float64)
        context = nonlinear.context(0.5, pending_points=pending)
        before = pending.clone()

        small().optimize(context, 3)

        assert context.pending_points is pending
        assert torch.equal(pending, before)

    def test_one_point_never_touches_the_pending_set_of_the_acquisition(
        self, nonlinear: Problem
    ) -> None:
        acquisition = nonlinear.acquisition(0.5)
        context = nonlinear.context(0.5, acquisition=acquisition)
        record: list[Any] = []
        spyOn(acquisition, "set_X_pending", record)

        small().optimize(context, 1)

        assert record == []

    def test_an_acquisition_that_ignores_pending_points_serves_one_point_and_refuses_a_batch(
        self, nonlinear: Problem
    ) -> None:
        # An analytic acquisition has no use for pending points, and BoTorch refuses to be told
        # of them: that is a fact about the acquisition, and the optimizer says what it means.
        def analytic() -> Any:
            return UpperConfidenceBound(nonlinear.model, beta=0.2)

        single = small().optimize(nonlinear.context(0.0, acquisition=analytic()), 1)
        with pytest.raises(OptimizerError, match="pending points") as caught:
            small().optimize(nonlinear.context(0.0, acquisition=analytic()), 2)

        assert single.shape == (1, 2)
        assert caught.value.component == "acquisition_optimizer 'botorch_relaxed_v1'"
        assert caught.value.field_path == "acquisition"
        assert caught.value.suggestion is not None
        assert "one point at a time" in caught.value.suggestion


class TestRounding:
    """The search is continuous, and the point that is returned is on valid values."""

    @staticmethod
    def space(*constraints: LinearConstraint) -> SearchSpace:
        return SearchSpace(
            [Integer("a", 0, 10), Integer("b", 0, 10)], constraints=list(constraints)
        )

    def test_a_relaxed_result_is_snapped_onto_the_grid(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        context = weightedContext(self.space(), [1.0, 1.0])
        failSearches(monkeypatch, [0.34, 0.77])

        point = small().optimize(context, 1)[0]

        assert context.encoder.decode(point) == {"a": 3, "b": 8}
        assert torch.equal(point, context.encoder.snapColumns(point))

    def test_a_snapped_result_that_satisfies_the_constraints_is_the_point_as_it_is(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        context = weightedContext(
            self.space(LinearConstraint({"a": 1.0, "b": 1.0}, 7.0, "<=")), [1.0, 1.0]
        )
        failSearches(monkeypatch, [0.34, 0.33])
        pools = recordPools(monkeypatch)

        with caplog.at_level(logging.WARNING, logger=OPTIMIZER_LOGGER):
            point = small().optimize(context, 1)[0]

        assert context.encoder.decode(point) == {"a": 3, "b": 3}
        assert torch.equal(point, context.encoder.snapColumns(point))
        assert pools == []
        assert [r for r in caplog.records if r.name == OPTIMIZER_LOGGER] == []


class TestTheFallback:
    """The third Done-when of the card: a rounding failure is forced, the fallback is taken,
    and it logs a warning.
    """

    #: The corner of the unit cube, where the search of `makeContext` ends: the constraint of
    #: its space is `u_x + u_y <= 1.2`, and rounding changes nothing there.
    CORNER: ClassVar[list[float]] = [1.0, 1.0]

    def test_a_rounding_that_cannot_be_repaired_falls_back_to_the_best_random_point(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        failSearches(monkeypatch, self.CORNER)
        pools = recordPools(monkeypatch)
        context = makeContext()

        with caplog.at_level(logging.WARNING, logger=OPTIMIZER_LOGGER):
            points = small(fallback_pool_size=64).optimize(context, 1)

        assert len(pools) == 1
        _, pool = pools[0]
        assert pool.shape[0] == 64
        # The best of the pool by the acquisition, which scores a point by the sum of its
        # coordinates: not the corner, which the constraint forbids.
        assert torch.equal(points[0], pool[int(pool.sum(dim=-1).argmax())])
        assert bool(context.constraints.isFeasible(points).all())
        assert not torch.equal(points[0], torch.tensor(self.CORNER, dtype=torch.float64))

    def test_the_fallback_logs_one_warning_that_says_what_happened(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        failSearches(monkeypatch, self.CORNER)

        with caplog.at_level(logging.WARNING, logger=OPTIMIZER_LOGGER):
            small(fallback_pool_size=64).optimize(makeContext(), 1)

        records = [r for r in caplog.records if r.name == OPTIMIZER_LOGGER]
        assert len(records) == 1
        assert records[0].levelno == logging.WARNING
        message = records[0].getMessage()
        assert "botorch_relaxed_v1" in message
        assert "after rounding" in message
        assert "falling back to the best of 64 random feasible points" in message

    def test_each_point_of_a_batch_that_falls_back_logs_its_own_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        failSearches(monkeypatch, self.CORNER)

        with caplog.at_level(logging.WARNING, logger=OPTIMIZER_LOGGER):
            points = small(fallback_pool_size=64).optimize(makeContext(), 3)

        records = [r for r in caplog.records if r.name == OPTIMIZER_LOGGER]
        assert len(records) == 3
        assert points.shape == (3, 2)

    def test_the_size_of_the_pool_and_its_sampler_are_configuration(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failSearches(monkeypatch, self.CORNER)
        pools = recordPools(monkeypatch)
        sampling = FeasibleSamplingConfig(max_rounds=3, polytope_burn_in=7)

        small(fallback_pool_size=48, sampling=sampling).optimize(makeContext(), 1)

        kwargs, pool = pools[0]
        assert kwargs["n"] == pool.shape[0] == 48
        assert kwargs["config"] == sampling
        assert kwargs["snap"] is True

    def test_the_default_pool_is_the_one_of_the_configuration(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        failSearches(monkeypatch, self.CORNER)
        pools = recordPools(monkeypatch)

        with caplog.at_level(logging.WARNING, logger=OPTIMIZER_LOGGER):
            small().optimize(makeContext(), 1)

        assert pools[0][0]["n"] == BotorchRelaxedConfig().fallback_pool_size
        assert f"best of {BotorchRelaxedConfig().fallback_pool_size} random" in caplog.text

    def test_nothing_is_logged_when_the_search_ends_on_a_feasible_point(
        self, nonlinear: Problem, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG, logger=OPTIMIZER_LOGGER):
            small().optimize(nonlinear.context(0.5), 3)

        assert [r for r in caplog.records if r.name == OPTIMIZER_LOGGER] == []

    def test_a_rounding_that_a_neighbour_repairs_needs_no_pool_and_no_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        # The search ends at (3.6, 3.6): its nearest rounding, (4, 4), breaks `a + b <= 7`, and
        # the closest feasible roundings are (3, 4) and (4, 3), and not (3, 3).
        space = SearchSpace(
            [Integer("a", 0, 10), Integer("b", 0, 10)],
            constraints=[LinearConstraint({"a": 1.0, "b": 1.0}, 7.0, "<=")],
        )
        context = weightedContext(space, [1.0, 1.0])
        failSearches(monkeypatch, [0.36, 0.36])
        pools = recordPools(monkeypatch)
        assert not bool(
            context.constraints.isFeasible(
                context.encoder.snapColumns(torch.tensor([0.36, 0.36], dtype=torch.float64))
            )
        )

        with caplog.at_level(logging.WARNING, logger=OPTIMIZER_LOGGER):
            point = small().optimize(context, 1)[0]

        decoded = context.encoder.decode(point)
        assert {decoded["a"], decoded["b"]} == {3, 4}
        assert pools == []
        assert [r for r in caplog.records if r.name == OPTIMIZER_LOGGER] == []

    def test_a_pool_point_is_kept_only_if_the_constraints_themselves_accept_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The sampler is told to accept anything, so its pool holds points that break the
        # constraint of the context, which has its own, strict tolerance: the best point of the
        # pool by the acquisition is one of them, and must not be the one returned.
        space = SearchSpace(
            [Real("x", 0.1, 10.0), Real("y", 0.1, 10.0)],
            constraints=[NonlinearConstraint("x * y", "<=", 5.0)],
        )
        context = weightedContext(space, [1.0, 1.0])
        failSearches(monkeypatch, [1.0, 1.0])
        pools = recordPools(monkeypatch)
        lax = FeasibleSamplingConfig(feasibility_tolerance=1e9)

        point = small(fallback_pool_size=64, sampling=lax).optimize(context, 1)[0]

        _, pool = pools[0]
        assert not bool(context.constraints.isFeasible(pool).all())  # the pool does hold some
        assert bool(context.constraints.isFeasible(point))

    def test_a_pool_without_an_acceptable_point_is_an_error_that_says_why(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        space = SearchSpace(
            [Real("x", 0.1, 10.0), Real("y", 0.1, 10.0)],
            constraints=[NonlinearConstraint("x * y", "<=", -1.0)],
        )
        failSearches(monkeypatch, [1.0, 1.0])
        lax = FeasibleSamplingConfig(feasibility_tolerance=1e9)

        with pytest.raises(RuntimeError, match="tolerance of the sampling settings"):
            small(sampling=lax).optimize(weightedContext(space, [1.0, 1.0]), 1)


class TestWhatReachesTheEngine:
    """The settings are the ones of the configuration, and the constraints are the ones of the
    context, as the legacy layer passed them.
    """

    CONFIGURED: ClassVar[dict[str, Any]] = {
        "num_restarts": 3,
        "raw_samples": 16,
        "max_iterations": 11,
        "sampling": FeasibleSamplingConfig(polytope_burn_in=5, polytope_thinning=2),
    }

    def test_without_constraints_only_the_budgets_are_given(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        space = SearchSpace([Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)])
        context = weightedContext(space, [1.0, 1.0])
        calls = recordSearches(monkeypatch)

        small(**self.CONFIGURED).optimize(context, 1)

        (call,) = calls
        assert call["acq_function"] is context.acquisition
        assert torch.equal(call["bounds"], context.encoder.unit_bounds)
        assert call["q"] == 1
        assert call["num_restarts"] == 3
        assert call["raw_samples"] == 16
        assert set(call["options"]) == {"maxiter", "seed"}
        assert call["options"]["maxiter"] == 11
        assert call["inequality_constraints"] is None
        assert call["equality_constraints"] is None
        assert call["nonlinear_inequality_constraints"] is None
        assert "ic_generator" not in call

    def test_linear_constraints_are_given_with_the_burn_in_and_thinning_of_the_sampling(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        context = makeContext()
        calls = recordSearches(monkeypatch)

        small(**self.CONFIGURED).optimize(context, 1)

        (call,) = calls
        assert call["inequality_constraints"] is context.constraints.inequality
        assert call["inequality_constraints"] is not None
        assert call["equality_constraints"] is None
        assert call["options"]["n_burnin"] == 5
        assert call["options"]["n_thinning"] == 2
        assert "ic_generator" not in call

    def test_equality_constraints_are_given_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        space = SearchSpace(
            [Real("a", 0.0, 1.0), Real("b", 0.0, 1.0)],
            constraints=[LinearConstraint({"a": 1.0, "b": 1.0}, 1.0, "=")],
        )
        context = weightedContext(space, [1.0, 2.0])
        calls = recordSearches(monkeypatch)

        small(**self.CONFIGURED).optimize(context, 1)

        (call,) = calls
        assert call["equality_constraints"] is context.constraints.equality
        assert call["equality_constraints"] is not None
        assert call["options"]["n_burnin"] == 5

    def test_nonlinear_constraints_are_given_with_a_generator_of_feasible_starting_points(
        self, nonlinear: Problem, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        context = nonlinear.context(0.5)
        calls = recordSearches(monkeypatch)

        small(**self.CONFIGURED).optimize(context, 1)

        (call,) = calls
        assert call["nonlinear_inequality_constraints"] is context.constraints.nonlinear
        assert call["nonlinear_inequality_constraints"] is not None
        assert call["ic_generator"].func is gen_batch_initial_conditions
        assert "n_burnin" not in call["options"]

    def test_the_starting_points_are_feasible_and_on_the_relaxed_encoding(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        space = SearchSpace(
            [Integer("a", 0, 10), Real("b", 0.0, 10.0)],
            constraints=[NonlinearConstraint("a * b", "<=", 20.0)],
        )
        context = weightedContext(space, [1.0, 1.0])
        calls = recordSearches(monkeypatch)
        small().optimize(context, 1)
        starts = calls[0]["ic_generator"].keywords["generator"]

        draws = starts(16, 2, 0)

        assert draws.shape == (16, 2, 2)
        flat = draws.reshape(-1, 2)
        assert bool(context.constraints.isFeasible(flat).all())
        # Not snapped: the engine starts from a continuous point, and rounds at the end.
        assert not torch.equal(flat, context.encoder.snapColumns(flat))

    def test_the_starting_points_are_drawn_with_the_sampling_settings_and_the_engines_seed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        space = SearchSpace(
            [Real("a", 0.1, 10.0), Real("b", 0.1, 10.0)],
            constraints=[NonlinearConstraint("a * b", "<=", 20.0)],
        )
        sampling = FeasibleSamplingConfig(max_rounds=3, oversampling_factor=4)
        calls = recordSearches(monkeypatch)
        small(sampling=sampling).optimize(weightedContext(space, [1.0, 1.0]), 1)
        starts = calls[0]["ic_generator"].keywords["generator"]
        draws = recordPools(monkeypatch)

        starts(16, 2, 9)

        ((kwargs, _),) = draws
        assert kwargs["n"] == 32  # `q` points for each of the 16 starting points
        assert kwargs["config"] == sampling
        assert kwargs["seed"] == 9
        assert kwargs["snap"] is False

    def test_the_seed_of_each_search_comes_from_the_generator_and_changes_with_each_point(
        self, nonlinear: Problem, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = recordSearches(monkeypatch)

        small().optimize(nonlinear.context(0.5, seed=5), 3)
        first = [call["options"]["seed"] for call in calls]
        small().optimize(nonlinear.context(0.5, seed=5), 3)
        second = [call["options"]["seed"] for call in calls[3:]]
        small().optimize(nonlinear.context(0.5, seed=6), 3)
        other = [call["options"]["seed"] for call in calls[6:]]

        assert len(set(first)) == 3
        assert first == second
        assert first != other


class TestReproducibility:
    """Every random number comes from the generator of the context (specification 3.7, 6)."""

    @staticmethod
    def context(problem: Problem, seed: int) -> OptimizerContext:
        """A context whose acquisition is the same at every call.

        The acquisition of the legacy layer draws the base samples of its Monte Carlo sampler
        from the global random state of torch when it is built, which is before the optimizer
        is called and outside what a generator of the context can reach: two acquisitions
        built from different global states are two different acquisitions, whatever the
        optimizer does. The global state is therefore the same at each build.
        """
        torch.manual_seed(0)
        return problem.context(0.5, seed=seed)

    def test_the_same_generator_seed_gives_the_same_points(self, nonlinear: Problem) -> None:
        first = small().optimize(self.context(nonlinear, 11), 3)
        second = small().optimize(self.context(nonlinear, 11), 3)

        assert torch.equal(first, second)

    def test_the_global_random_state_of_torch_neither_matters_nor_changes(
        self, nonlinear: Problem
    ) -> None:
        one = self.context(nonlinear, 11)
        two = self.context(nonlinear, 11)
        torch.manual_seed(1)
        state = torch.get_rng_state()

        first = small().optimize(one, 3)
        after = torch.get_rng_state()
        torch.manual_seed(2)
        second = small().optimize(two, 3)

        assert torch.equal(first, second)
        assert torch.equal(state, after)

    def test_using_the_generator_advances_it(self, nonlinear: Problem) -> None:
        context = nonlinear.context(0.5, seed=11)
        before = context.generator.get_state()

        small().optimize(context, 1)

        assert not torch.equal(before, context.generator.get_state())

    def test_the_seed_reaches_the_fallback_pool(self, monkeypatch: pytest.MonkeyPatch) -> None:
        failSearches(monkeypatch, [1.0, 1.0])

        def pick(seed: int) -> torch.Tensor:
            context = weightedContext(makeSpace(), [1.0, 1.0], seed=seed)
            return small(fallback_pool_size=64).optimize(context, 1)

        assert torch.equal(pick(1), pick(1))
        assert not torch.equal(pick(1), pick(2))

    def test_it_works_in_single_precision(self) -> None:
        single = RuntimeConfig(dtype="float32")
        context = makeContext(single)

        points = small().optimize(context, 2)

        assert points.dtype == torch.float32
        assert bool(context.constraints.isFeasible(points).all())


class TestWhatTheToyAcquisitionKnows:
    """A known optimum: the optimizer finds the corner of a box, and the constraint's edge."""

    def test_the_corner_of_an_unconstrained_box(self) -> None:
        space = SearchSpace([Real("x", 0.0, 1.0), Real("y", 0.0, 1.0)])
        context = weightedContext(space, [1.0, 1.0])

        point = small().optimize(context, 1)[0]

        assert torch.allclose(point, torch.ones(2, dtype=torch.float64))
        assert isinstance(context.acquisition, WeightedSum)
        assert context.acquisition.calls > 0

    def test_the_edge_of_a_linear_constraint(self) -> None:
        # `u_x + u_y <= 1.2`: the optimum of the sum is on the constraint.
        context = makeContext()

        point = small().optimize(context, 1)[0]

        assert float(point.sum()) == pytest.approx(1.2, abs=1e-6)
