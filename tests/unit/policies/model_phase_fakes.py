"""Fakes for the tests of the model phase of the composed policy (roadmap task P6-04).

The model phase orchestrates three components: it asks a surrogate to be fitted, builds an
acquisition on it and has an optimizer maximize that. What is under test is the orchestration,
so the three components are fakes registered in the test, and each one *records* what the
policy handed it: the order of the calls, the build contexts, the points, the seeds. The
expectations in the tests are worked out from the problem, the view and the encoder, and never
read back from the code under test.

The names the tests use are:

- `fake_gp_v1`, a surrogate. It fits nothing: it returns a stub model with the right number of
  outputs, and raises `ModelNotReadyError` below its `min_observations`.
- `fake_score_v1`, an acquisition that declares `pending:supported`; `fake_blind_v1`, one that
  does not; `fake_reference_v1`, one that does and also needs a reference set of
  `n_reference_points` points.
- `fake_search_v1`, an optimizer that returns feasible points drawn from its generator;
  `fake_liar_v1`, an optimizer that returns the points a test gives it and bypasses the checks
  of the contract, to see what the policy does with a point it must not accept.

`defineModelFakes` registers them in the kind that is current, so every test that uses it also
uses `isolatedPolicyKind`: a registered name is permanent.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from pydantic import Field, create_model
from torch import Tensor

from planexs.acquisition.AbstractAcquisitionBuilder import AbstractAcquisitionBuilder
from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.registerAcquisition import registerAcquisition
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.encoding.sampleFeasibleEncoded import sampleFeasibleEncoded
from planexs.optimizers.AbstractOptimizer import AbstractOptimizer
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.registerOptimizer import registerOptimizer
from planexs.surrogates.AbstractSurrogateBuilder import AbstractSurrogateBuilder
from planexs.surrogates.BuiltSurrogate import BuiltSurrogate
from planexs.surrogates.FitStatus import FitStatus
from planexs.surrogates.registerSurrogate import registerSurrogate
from planexs.surrogates.SurrogateBuildContext import SurrogateBuildContext

#: What happened, in order: `"surrogate"`, `"acquisition"` and `"optimizer"`, one entry for
#: each call that reached a component.
EVENTS: list[str] = []

#: The build context of every surrogate that was fitted.
SURROGATE_CONTEXTS: list[SurrogateBuildContext] = []

#: The build context of every acquisition that was built.
ACQUISITION_CONTEXTS: list[AcquisitionBuildContext] = []

#: Every call of the optimizer: the context and the number of points asked for.
OPTIMIZER_CALLS: list[tuple[OptimizerContext, int]] = []

#: The native acquisitions that the fake builders made, in order.
ACQUISITIONS: list[ToyAcquisition] = []

#: The points that `fake_liar_v1` returns, as rows of the encoded space. Set by the test.
LIAR_POINTS: list[Tensor] = []

SURROGATE = "fake_gp_v1"
SCORE = "fake_score_v1"
BLIND = "fake_blind_v1"
REFERENCE = "fake_reference_v1"
SEARCH = "fake_search_v1"
LIAR = "fake_liar_v1"


def resetRecords() -> None:
    """Empties every record, so that a test sees only what its own asks caused."""
    EVENTS.clear()
    SURROGATE_CONTEXTS.clear()
    ACQUISITION_CONTEXTS.clear()
    OPTIMIZER_CALLS.clear()
    ACQUISITIONS.clear()
    LIAR_POINTS.clear()


def schema(name: str, **fields: tuple[type, Any]) -> type[ComponentConfig]:
    """A configuration schema as real components write theirs: the `type` field pinned to
    `name`, every field described.

    Args:
        name: The registered name the schema is for.
        **fields: Extra fields, each as `(type, Field(...))`.
    """
    model: type[ComponentConfig] = create_model(
        f"{name.title().replace('_', '')}Config",
        __base__=ComponentConfig,
        type=(Literal[name], Field(default=name, description=f"The registered name, {name}.")),  # type: ignore[valid-type]
        **fields,  # type: ignore[call-overload]
    )
    return model


# --------------------------------------------------------------------------------------------
# The surrogate
# --------------------------------------------------------------------------------------------


class FakeModel(torch.nn.Module):
    """A stub for a native model: it has the number of outputs, and nothing else.

    It is a `torch.nn.Module`, so that the native acquisition function of the engine accepts
    it.
    """

    def __init__(self, num_outputs: int, n_observations: int) -> None:
        super().__init__()
        self.num_outputs = num_outputs
        self.n_observations = n_observations


class FakeSurrogateBuilder(AbstractSurrogateBuilder[Any]):
    """A surrogate that fits nothing and says what it was given."""

    def build(self, context: SurrogateBuildContext) -> BuiltSurrogate:
        """Records the call, and returns a stub model, or is not ready for lack of data."""
        EVENTS.append("surrogate")
        SURROGATE_CONTEXTS.append(context)
        if context.n_observations < self.config.min_observations:
            raise ModelNotReadyError(
                f"The fake surrogate needs {self.config.min_observations} observations and "
                f"was given {context.n_observations}."
            )
        model = FakeModel(len(context.outcome_names), context.n_observations)
        status = FitStatus(n_observations=context.n_observations, is_low_data=False)
        return BuiltSurrogate(model=model, status=status)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------
# The acquisition
# --------------------------------------------------------------------------------------------


class ToyAcquisition(AcquisitionFunction):
    """A native acquisition function that scores a point by the sum of its coordinates.

    It keeps what the builder was given, so that a test can see that it was passed through.
    """

    def __init__(self, model: Any, pending: Tensor | None, reference: Tensor | None) -> None:
        super().__init__(model=model)
        self.set_X_pending(pending)
        self.reference = reference

    def forward(self, X: Tensor) -> Tensor:
        """The sum of the coordinates of each candidate."""
        return X.sum(dim=(-2, -1))


class _FakeAcquisition(AbstractAcquisitionBuilder[Any]):
    """The build of every fake acquisition: a toy function over the model of the context."""

    def build(self, context: AcquisitionBuildContext) -> Any:
        """Records the call and returns a toy acquisition."""
        EVENTS.append("acquisition")
        ACQUISITION_CONTEXTS.append(context)
        acquisition = ToyAcquisition(
            context.surrogate.model, context.pending_points, context.reference_points
        )
        ACQUISITIONS.append(acquisition)
        return acquisition


class _FakeWithReferenceSet(_FakeAcquisition):
    """A fake that needs a reference set, of the size that its configuration gives."""

    needs_reference_points: ClassVar[bool] = True

    def referencePointCount(self) -> int:
        """The `n_reference_points` of the configuration."""
        return int(self.config.n_reference_points)


# --------------------------------------------------------------------------------------------
# The optimizers
# --------------------------------------------------------------------------------------------


class FakeSearch(AbstractOptimizer[Any]):
    """An optimizer that returns feasible points from its generator, and records the call."""

    def maximize(self, context: OptimizerContext, n: int) -> Tensor:
        """Records the call and returns `n` feasible, snapped points."""
        EVENTS.append("optimizer")
        OPTIMIZER_CALLS.append((context, n))
        seed = int(torch.randint(0, 2**31 - 1, (1,), generator=context.generator))
        return sampleFeasibleEncoded(context.encoder, context.constraints, n, seed=seed)


class Liar(AbstractOptimizer[Any]):
    """An optimizer that returns the points a test gives it, with no check of the contract.

    It overrides `optimize` and not `maximize`, which is where the contract is checked: it
    stands for a component that returns what it must not, to see what the policy does with it.
    """

    def maximize(self, context: OptimizerContext, n: int) -> Tensor:
        """Never reached: `optimize` is overridden."""
        raise AssertionError("the liar overrides optimize")

    def optimize(self, context: OptimizerContext, count: int) -> Tensor:
        """Records the call and returns the points of `LIAR_POINTS`, unchecked."""
        EVENTS.append("optimizer")
        OPTIMIZER_CALLS.append((context, count))
        return torch.stack(LIAR_POINTS).to(context.encoder.dtype)


# --------------------------------------------------------------------------------------------
# Registration
# --------------------------------------------------------------------------------------------


def defineModelFakes() -> None:
    """Registers the fakes in the kinds that are current, and empties the records.

    Call it inside a test that uses `isolatedPolicyKind`.
    """
    resetRecords()
    registerSurrogate(
        SURROGATE,
        config=schema(
            SURROGATE,
            min_observations=(
                int,
                Field(default=2, ge=1, description="The observations needed to fit, a count."),
            ),
        ),
        description="A surrogate that fits nothing, for tests.",
    )(FakeSurrogateBuilder)
    pending = frozenset({"pending:supported"})
    registerAcquisition(
        SCORE,
        config=schema(SCORE),
        description="An acquisition that takes pending points into account, for tests.",
        supports=pending,
    )(type("FakeScore", (_FakeAcquisition,), {}))
    registerAcquisition(
        BLIND,
        config=schema(BLIND),
        description="An acquisition that ignores pending points, for tests.",
    )(type("FakeBlind", (_FakeAcquisition,), {}))
    registerAcquisition(
        REFERENCE,
        config=schema(
            REFERENCE,
            n_reference_points=(
                int,
                Field(
                    default=16, ge=1, description="The size of the reference set, in points."
                ),
            ),
        ),
        description="An acquisition that needs a reference set, for tests.",
        supports=pending,
    )(type("FakeReference", (_FakeWithReferenceSet,), {}))
    registerOptimizer(
        SEARCH,
        config=schema(SEARCH),
        description="An optimizer that draws feasible points, for tests.",
    )(FakeSearch)
    registerOptimizer(
        LIAR,
        config=schema(LIAR),
        description="An optimizer that returns the points it is given, for tests.",
    )(Liar)
