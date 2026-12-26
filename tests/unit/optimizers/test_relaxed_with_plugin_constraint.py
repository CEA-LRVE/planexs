"""A constraint type that a plugin adds is enforced by the feasible sampler and by
`botorch_relaxed_v1` (roadmap task P10-05, specification 5.5).

The toy type is an ordering between two ranges, `below + gap <= above` on natural values. It is
two registrations, the constraint and its encoding, and no line of planexs knows about it. It
is encoded in both forms that the contract has: as a linear row, which holds for linearly
scaled ranges, and as a differentiable callable, which holds for a log-scaled one too.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any, Literal

import pytest
import torch
from pydantic import Field
from relaxed_fixtures import (
    OPTIMIZER_LOGGER,
    WeightedSum,
    contextOf,
    fitProblem,
    recordSearches,
)
from torch import Tensor

from planexs import Real, SearchSpace
from planexs.core.CapabilityVocabulary import CapabilityVocabulary
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.KindTable import KindTable
from planexs.domain.constraints.Constraint import Constraint
from planexs.domain.constraints.registerConstraint import registerConstraint
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.encoding.constraint_encodings.AbstractConstraintEncodingRule import (
    AbstractConstraintEncodingRule,
    LinearRow,
)
from planexs.encoding.constraint_encodings.registerConstraintEncoding import (
    registerConstraintEncoding,
)
from planexs.encoding.EncodedConstraints import EncodedConstraints
from planexs.encoding.sampleFeasibleEncoded import sampleFeasibleEncoded
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.optimizers.BotorchRelaxedConfig import BotorchRelaxedConfig
from planexs.optimizers.BotorchRelaxedOptimizer import BotorchRelaxedOptimizer
from planexs.policies.needsOfFacts import needsOfFacts
from planexs.study.Study import Study

ORDERING = "toy_ordering_v1"

#: The required distance between the two values.
GAP = 1.0

#: The weights of the toy acquisition: it wants `low` as high as it can be, and `high` a
#: little low, so that its best point of the unit square, `(1, 0)`, breaks the ordering.
WEIGHTS = [1.0, -0.2]

#: The best point of the toy acquisition among those that keep the ordering, in natural values:
#: `high` at its upper bound and `low` one gap below it.
BEST = {"low": 5.0, "high": 6.0}


class OrderingConfig(ComponentConfig):
    """The stored form of an `Ordering`."""

    type: Literal["toy_ordering_v1"] = Field(default=ORDERING, description="The name.")
    below: str = Field(description="The parameter that stays below.")
    above: str = Field(description="The parameter that stays above.")
    gap: float = Field(description="The least distance between the two values.")


class Ordering(Constraint):
    """`below + gap <= above`, on natural values."""

    below: str
    above: str
    gap: float

    def __init__(self, below: str, above: str, gap: float) -> None:
        super().__init__(below=below, above=above, gap=gap)

    def referencedNames(self) -> frozenset[str]:
        return frozenset({self.below, self.above})

    def violation(self, parameters: Mapping[str, object]) -> float:
        below, above = parameters[self.below], parameters[self.above]
        assert isinstance(below, (int, float)) and isinstance(above, (int, float))
        return max(0.0, below + self.gap - above) / max(1.0, abs(self.gap))

    def toDict(self) -> dict[str, Any]:
        return {"type": ORDERING, **self.model_dump()}


class OrderingEncodingConfig(ComponentConfig):
    """The toy rules have no setting."""

    type: Literal["toy_ordering_v1"] = Field(default=ORDERING, description="The name.")


class OrderingRowRule(AbstractConstraintEncodingRule[OrderingEncodingConfig]):
    """`above - below >= gap` as one row on the columns of two linearly scaled ranges."""

    optimizer_needs = frozenset({"constraints:linear"})

    @property
    def inequality_rows(self) -> list[LinearRow]:
        ordering = self.constraint
        assert isinstance(ordering, Ordering)
        below = self.encoder.getEncoding(ordering.below)
        above = self.encoder.getEncoding(ordering.above)
        assert below is not None and above is not None
        return [
            (
                torch.tensor([above.column, below.column], dtype=torch.long),
                torch.tensor(
                    [above.upper - above.lower, -(below.upper - below.lower)],
                    dtype=self.encoder.dtype,
                ),
                ordering.gap - above.lower + below.lower,
            )
        ]


class OrderingCallableRule(AbstractConstraintEncodingRule[OrderingEncodingConfig]):
    """`above - below - gap >= 0` as a callable of the natural values, whatever the scale."""

    optimizer_needs = frozenset({"constraints:nonlinear"})

    @property
    def nonlinear_functions(self) -> list[Callable[[Tensor], Tensor]]:
        ordering = self.constraint
        assert isinstance(ordering, Ordering)
        encoder = self.encoder
        below = encoder.range_names.index(ordering.below)
        above = encoder.range_names.index(ordering.above)

        def margin(x: Tensor) -> Tensor:
            values = encoder.rawRangeValues(x)
            return values[..., above] - values[..., below] - ordering.gap

        return [margin]


#: Each form of the toy encoding, with the scale of `low` that it is tried on and the name of
#: the argument of the engine that carries it.
FORMS = [
    pytest.param(OrderingRowRule, "linear", "inequality_constraints", id="linear row"),
    pytest.param(
        OrderingCallableRule, "log", "nonlinear_inequality_constraints", id="callable"
    ),
]


@pytest.fixture
def isolatedTable(monkeypatch: pytest.MonkeyPatch) -> KindTable:
    """The process-wide kind table, swapped for a copy of it, for one test: a registered name
    is permanent, so the toy type must never reach the real registry.
    """
    real = KindTable.default()
    vocabulary = CapabilityVocabulary()
    for tag in real.vocabulary.tags():
        vocabulary.register(tag, real.vocabulary.describe(tag))
    table = KindTable(vocabulary)
    for kind in real.kinds():
        copy = table.define(kind)
        for name in real.registry(kind).names():
            copy.register(real.registry(kind).lookup(name))
    monkeypatch.setattr("planexs.core.KindTable._DEFAULT_TABLE", table)
    return table


def registerOrdering(rule: type[AbstractConstraintEncodingRule[Any]]) -> None:
    """Registers the toy constraint and `rule` as its encoding."""
    registerConstraint(ORDERING, config=OrderingConfig, description="An ordering, for tests.")(
        Ordering
    )
    registerConstraintEncoding(
        ORDERING, config=OrderingEncodingConfig, description="An ordering, for tests."
    )(rule)


def orderedSpace(scaling: str = "linear", *, ordered: bool = True) -> SearchSpace:
    """`low` in `[1, 10]` and `high` in `[2, 6]`, with `low + 1 <= high` unless not ordered."""
    return SearchSpace(
        [
            Real("low", 1.0, 10.0, scaling=scaling),  # type: ignore[arg-type]
            Real("high", 2.0, 6.0),
        ],
        constraints=[Ordering("low", "high", GAP)] if ordered else [],
    )


def relaxed() -> BotorchRelaxedOptimizer:
    """The optimizer with small budgets."""
    return BotorchRelaxedOptimizer(BotorchRelaxedConfig(num_restarts=4, raw_samples=128))


def keepsTheOrdering(parameters: Mapping[str, Any], slack: float = 1e-5) -> bool:
    """Whether natural values keep `low + 1 <= high`, judged here and not by the library."""
    return bool(parameters["low"] + GAP <= parameters["high"] + slack)


class TestTheSampler:
    @pytest.mark.parametrize(("rule", "scaling", "_argument"), FORMS)
    def test_it_draws_only_points_that_keep_the_ordering(
        self,
        rule: type[AbstractConstraintEncodingRule[Any]],
        scaling: str,
        _argument: str,
        isolatedTable: KindTable,
    ) -> None:
        registerOrdering(rule)
        space = orderedSpace(scaling)
        encoder = SearchSpaceEncoder(space)

        points = sampleFeasibleEncoded(
            encoder, EncodedConstraints(space, encoder), 64, seed=0, snap=True
        )

        assert points.shape == (64, 2)
        assert all(keepsTheOrdering(encoder.decode(point)) for point in points)
        # The constraint takes points away: without it, the draws do break the ordering.
        free = encoder.sampleEncoded(64, seed=0)
        assert not all(keepsTheOrdering(encoder.decode(point)) for point in free)


class TestBotorchRelaxed:
    def test_without_the_constraint_the_best_point_breaks_the_ordering(
        self, isolatedTable: KindTable
    ) -> None:
        context = contextOf(orderedSpace(ordered=False), WeightedSum(WEIGHTS))

        point = relaxed().optimize(context, 1)[0]

        assert context.encoder.decode(point) == pytest.approx({"low": 10.0, "high": 2.0})

    @pytest.mark.parametrize(("rule", "scaling", "argument"), FORMS)
    def test_the_search_itself_stops_on_the_ordering(
        self,
        rule: type[AbstractConstraintEncodingRule[Any]],
        scaling: str,
        argument: str,
        isolatedTable: KindTable,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        registerOrdering(rule)
        context = contextOf(orderedSpace(scaling), WeightedSum(WEIGHTS))
        searches = recordSearches(monkeypatch)

        with caplog.at_level(logging.WARNING, logger=OPTIMIZER_LOGGER):
            point = relaxed().optimize(context, 1)[0]

        parameters = context.encoder.decode(point)
        assert keepsTheOrdering(parameters)
        assert parameters == pytest.approx(BEST, abs=1e-3)
        # The engine was handed the form of the rule, and needed no fallback.
        assert searches and searches[0][argument]
        assert not caplog.records

    @pytest.mark.parametrize(("rule", "scaling", "_argument"), FORMS)
    def test_every_point_of_a_batch_keeps_the_ordering(
        self,
        rule: type[AbstractConstraintEncodingRule[Any]],
        scaling: str,
        _argument: str,
        isolatedTable: KindTable,
    ) -> None:
        registerOrdering(rule)
        problem = fitProblem(
            orderedSpace(scaling), lambda p: float(p["low"]) - 0.2 * float(p["high"])
        )

        points = relaxed().optimize(problem.context(0.5), 3)

        assert points.shape == (3, 2)
        assert len({tuple(point.tolist()) for point in points}) == 3
        assert all(keepsTheOrdering(problem.encoder.decode(point)) for point in points)


def orderedProblem() -> Problem:
    """The problem of a study over the ordered space."""
    return Problem(
        search_space=orderedSpace(), outcomes=[Outcome(name="y", type="continuous")]
    )


class TestWhatTheTypeAsksOfOptimizers:
    @pytest.mark.parametrize(
        ("rule", "tag"),
        [
            (OrderingRowRule, "constraints:linear"),
            (OrderingCallableRule, "constraints:nonlinear"),
        ],
    )
    def test_it_is_what_its_encoding_declares_and_not_its_name(
        self,
        rule: type[AbstractConstraintEncodingRule[Any]],
        tag: str,
        isolatedTable: KindTable,
    ) -> None:
        registerOrdering(rule)

        facts = orderedProblem().facts()

        needs = needsOfFacts(facts, undeclared_choices_are_categorical=False)

        assert {need for need in needs if need.startswith("constraints:")} == {tag}

    def test_a_study_runs_it_with_botorch_relaxed_v1(self, isolatedTable: KindTable) -> None:
        registerOrdering(OrderingRowRule)
        policy = {
            "type": "composed_v1",
            "design": {"type": "sobol_v1", "n_points": 4},
            "surrogate": {"type": "single_task_gp_v1"},
            "acquisition": {"type": "qlog_nei_v1"},
            "acquisition_optimizer": {
                "type": "botorch_relaxed_v1",
                "num_restarts": 4,
                "raw_samples": 128,
            },
            "model_phase_start": 4,
        }

        # The study is refused here if the optimizer does not serve what the type needs.
        study = Study(
            orderedProblem(),
            OptimizeGoal(OptimizeGoalConfig(outcomes={"y": "maximize"})),
            policy=policy,
            seed=0,
        )
        suggested = []
        for _ in range(6):
            [trial] = study.ask(1)
            suggested.append(trial)
            value = trial.parameters["low"] - 0.2 * trial.parameters["high"]
            study.tell(trial.id, {"y": value})

        phases = [trial.metadata["phase"] for trial in suggested]
        assert phases == ["design"] * 4 + ["model"] * 2
        assert all(keepsTheOrdering(trial.parameters) for trial in suggested)
