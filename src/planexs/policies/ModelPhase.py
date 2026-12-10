"""The model phase of the composed policy: a surrogate, an acquisition and an optimizer."""

from __future__ import annotations

import logging
from typing import Any, Self

import torch
from torch import Tensor

from planexs.acquisition.AbstractAcquisitionBuilder import AbstractAcquisitionBuilder
from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.acquisitionRegistry import acquisitionRegistry
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.ParameterizationError import ParameterizationError
from planexs.domain.TrialState import TrialState
from planexs.encoding.EncodedConstraints import EncodedConstraints
from planexs.encoding.sampleFeasibleEncoded import sampleFeasibleEncoded
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.encoding.torch_runtime import torchDevice, torchGenerator
from planexs.optimizers.AbstractOptimizer import AbstractOptimizer
from planexs.optimizers.OptimizerContext import OptimizerContext
from planexs.optimizers.OptimizerError import OptimizerError
from planexs.optimizers.optimizerRegistry import optimizerRegistry
from planexs.policies.ComposedPolicyConfig import ComposedPolicyConfig
from planexs.policies.StudyStateView import StudyStateView
from planexs.policies.Suggestion import Suggestion
from planexs.surrogates.fitSurrogate import fitSurrogate
from planexs.surrogates.Surrogate import Surrogate
from planexs.surrogates.SurrogateCache import SurrogateCache

logger = logging.getLogger(__name__)

#: The paths of the streams that the components of the phase draw from, as the specification
#: names a component (specification 5.11): the path of the policy, then of the component. The
#: reference points have a stream of their own, so that the acquisition and the set it
#: normalizes over do not share one.
_SURROGATE_PATH = "policy.surrogate"
_REFERENCE_PATH = "policy.acquisition.reference_points"
_ACQUISITION_PATH = "policy.acquisition"
_OPTIMIZER_PATH = "policy.acquisition_optimizer"

#: The capability tag with which an acquisition declares that it takes pending points into
#: account (specification 5.12).
_PENDING_TAG = "pending:supported"


class ModelPhase:
    """The model-based phase of the composed policy: it fits the surrogate to the history,
    builds the acquisition, and optimizes it for the next points (specification 5.9, FR10).

    The composed policy decides *when* this phase applies (it holds the switching rule, and
    the fallback to the design when the surrogate cannot be fitted yet) and this class does
    what the phase does, in the order the specification gives:

    1. `surrogate` obtains the fitted surrogate **through the cache**: the history version and
       the resolved configuration of the surrogate are the key, so asking again for an
       unchanged history does not refit (specification 5.6, 8), and what the caller of the
       policy reads (`ComposedPolicy.surrogate`) is the very model the policy used. A history
       that has too few completed trials raises `ModelNotReadyError`, which is not stored.
    2. `suggest` takes the pending points of the view (the trials suggested and not yet
       reported), encodes them, and draws the reference set when the acquisition asks for one
       (a builder says so by its class-level flag `needs_reference_points` and how many points
       by `referencePointCount`; the set is drawn with the feasible sampler, so that every
       point satisfies the constraints).
    3. It **builds the acquisition** from the surrogate, the goal of the study, the pending
       points and the reference set, and **optimizes it** under the constraints for `n` points.
       The optimizer is given the pending points as well, because it adds each point it chooses
       to them, so that the points of a batch complement each other (FR10).
    4. It **decodes every point and checks it against the problem**. The optimizer guarantees
       that its points satisfy the constraints on the encoding (specification 5.8), and the
       phase does not take that on trust: a point that decodes to a parameterization that the
       problem refuses is an `OptimizerError`, which names the optimizer, because a policy that
       returned it would leave the study to reject a point that its own component produced.
    5. It tags each suggestion with the phase `model` and the registered names of the
       surrogate, the acquisition and the optimizer.

    **Pending points the acquisition cannot use.** An acquisition declares whether it takes
    pending points into account with the tag `pending:supported` (read from its registry
    entry, the declaration that the compatibility check uses). If it does not, and trials are
    pending or more than one point is asked for, the phase logs a WARNING and goes on: the
    points that are being evaluated, or were chosen earlier in the batch, are not in the score
    of the next point, so the points may repeat each other's information. The pending points
    are passed to the builder all the same, which ignores them, so the decision is the
    builder's. Only pending trials are passed: a failed or an abandoned trial is not, and nor
    is a completed one, because the model has its observation already.

    **Duplicates.** The duplicate rule of the configuration is not applied here: it works on
    the design's draws, which are replaced by new ones, and what a "redraw" of an optimized
    batch should be (another optimization, with the repeats as pending points, a draw from the
    design) is a decision that the roadmap leaves open (task P6-02, note 5). The consequence is
    real: the model does not know of a failed or an abandoned trial, so the acquisition can
    propose that parameterization again.

    **Randomness.** Every number comes from the sources of the view (specification 3.7), on a
    stream of its own for the component: `policy.surrogate` (the fit), `policy.acquisition`
    (the build), `policy.acquisition.reference_points` (the reference set) and
    `policy.acquisition_optimizer` (the search), each derived for the ask. The same study seed,
    ask index and history give the same suggestions, and nothing touches a global random state.
    A fit that the cache reuses was made on the stream of the ask that built it.

    **Where the components come from.** The acquisition builder and the optimizer are obtained
    through their registries by the `type` of the nested configuration, and never imported
    (specification 3.3). They are made once, when the policy is built.

    Args:
        config: The validated configuration of the composed policy, which holds the nested
            components.
        runtime: The precision, the device and the determinism of the study.
        encoder: The encoder of the problem's search space.
        constraints: The constraints of the search space, rewritten on the encoded columns.
        acquisition: The builder of the acquisition.
        optimizer: The optimizer of the acquisition.
        supports_pending: Whether the acquisition declares `pending:supported`.
    """

    def __init__(
        self,
        config: ComposedPolicyConfig,
        *,
        runtime: RuntimeConfig,
        encoder: SearchSpaceEncoder,
        constraints: EncodedConstraints,
        acquisition: AbstractAcquisitionBuilder[Any],
        optimizer: AbstractOptimizer[Any],
        supports_pending: bool,
    ) -> None:
        """Keeps what the phase works with, and makes its surrogate cache."""
        self._config = config
        self._runtime = runtime
        self._encoder = encoder
        self._constraints = constraints
        self._acquisition = acquisition
        self._optimizer = optimizer
        self._supports_pending = supports_pending
        self._cache = SurrogateCache()
        # The same words as `AbstractPolicy.label`, which this class is not an instance of.
        self._label = f"policy {config.type!r}"

    @classmethod
    def fromConfig(
        cls,
        config: ComposedPolicyConfig,
        *,
        runtime: RuntimeConfig,
        encoder: SearchSpaceEncoder,
        constraints: EncodedConstraints,
    ) -> Self:
        """Builds the phase for a configuration: the acquisition builder and the optimizer,
        each obtained through its registry by name. Nothing is fitted, built or drawn here.

        Args:
            config: The validated configuration of the composed policy.
            runtime: The precision, the device and the determinism of the study.
            encoder: The encoder of the problem's search space.
            constraints: The constraints of the search space, on the encoded columns.

        Returns:
            The phase.

        Raises:
            ConfigError: if the nested acquisition or optimizer is not registered.
        """
        entry = acquisitionRegistry().lookup(config.acquisition.type)
        return cls(
            config,
            runtime=runtime,
            encoder=encoder,
            constraints=constraints,
            acquisition=entry.builder(config.acquisition),
            optimizer=optimizerRegistry()
            .lookup(config.acquisition_optimizer.type)
            .builder(config.acquisition_optimizer),
            supports_pending=_PENDING_TAG in entry.supports,
        )

    @property
    def surrogate_cache(self) -> SurrogateCache:
        """The cache that keeps the fitted surrogate (a stored object: cheap, snake_case). It
        belongs to this phase, and so to one study: share it with nothing else.
        """
        return self._cache

    def surrogate(self, view: StudyStateView) -> Surrogate:
        """The surrogate fitted to the history of the view, through the cache.

        The key is the history version of the view and the resolved configuration of the
        surrogate, so the same history is fitted once. The fit draws from the stream
        `policy.surrogate` of the ask that builds it.

        Args:
            view: The read-only state of the study.

        Returns:
            The fitted surrogate: the very same object for the same key.

        Raises:
            ModelNotReadyError: if the history has too few completed trials for the
                surrogate to fit. Nothing is stored, so the next call tries again.
            SurrogateContextError: if the history cannot be turned into the data of a fit.
        """

        def fit() -> Surrogate:
            return fitSurrogate(
                self._config.surrogate,
                problem=view.problem,
                encoder=self._encoder,
                trials=view.trials,
                runtime=self._runtime,
                generator=torchGenerator(view.seedFor(_SURROGATE_PATH), self._runtime),
                parameterization_check=view.parameterization_check,
            )

        return self._cache.getOrBuild(view.history_version, self._config.surrogate, fit)

    def suggest(self, view: StudyStateView, n: int, surrogate: Surrogate) -> list[Suggestion]:
        """Builds the acquisition on the surrogate, optimizes it, and decodes the points.

        Args:
            view: The read-only state of the study. Its goal, its pending trials, its ask index
                and its random sources are read.
            n: The number of suggestions, one or more.
            surrogate: The fitted surrogate, from `surrogate`.

        Returns:
            Exactly `n` suggestions, each legal for the problem and satisfying its constraints,
            tagged with the phase `model`.

        Raises:
            OptimizerError: if the optimizer breaks its contract, or returns a point that
                decodes to a parameterization the problem refuses.
            RuntimeError: if the constraints leave no point to return (from the optimizer).
        """
        pending = self._pendingPoints(view)
        self._warnIfPendingIsNotUsed(view, n, 0 if pending is None else int(pending.shape[0]))
        acquisition = self._acquisition.build(
            AcquisitionBuildContext(
                surrogate=surrogate,
                goal=view.goal,
                generator=torchGenerator(view.seedFor(_ACQUISITION_PATH), self._runtime),
                pending_points=pending,
                reference_points=self._referencePoints(view),
            )
        )
        points = self._optimizer.optimize(
            OptimizerContext(
                acquisition=acquisition,
                encoder=self._encoder,
                constraints=self._constraints,
                generator=torchGenerator(view.seedFor(_OPTIMIZER_PATH), self._runtime),
                pending_points=pending,
            ),
            n,
        )
        return self._decode(view, points)

    def _pendingPoints(self, view: StudyStateView) -> Tensor | None:
        """The pending trials of the view, encoded.

        Args:
            view: The read-only state of the study.

        Returns:
            A tensor of shape `(n, d)` with one row for each pending trial, in the order they
            were made, or `None` when none is pending.
        """
        pending = view.trialsIn(TrialState.pending)
        if not pending:
            return None
        rows = [self._encoder.encodeParameters(trial.parameters) for trial in pending]
        return torch.stack(rows).to(device=torchDevice(self._runtime))

    def _referencePoints(self, view: StudyStateView) -> Tensor | None:
        """The reference set, when the acquisition asks for one.

        Args:
            view: The read-only state of the study, for the stream of the draw.

        Returns:
            A tensor of shape `(n, d)` of feasible encoded points, `n` being what the
            acquisition's configuration says, or `None` for an acquisition that needs none.
        """
        if not self._acquisition.needs_reference_points:
            return None
        points = sampleFeasibleEncoded(
            self._encoder,
            self._constraints,
            self._acquisition.referencePointCount(),
            seed=view.seedFor(_REFERENCE_PATH),
        )
        return points.to(device=torchDevice(self._runtime))

    def _warnIfPendingIsNotUsed(self, view: StudyStateView, n: int, n_pending: int) -> None:
        """Warns when the acquisition cannot take into account the points that are being
        evaluated, or that were chosen earlier in the batch.

        Args:
            view: The read-only state of the study, for the index of the ask.
            n: The number of points asked for.
            n_pending: The number of pending trials.
        """
        if self._supports_pending or (n_pending == 0 and n == 1):
            return
        reasons = []
        if n_pending:
            reasons.append(f"{n_pending} trial(s) are pending")
        if n > 1:
            reasons.append(f"{n} points are asked for")
        logger.warning(
            "%s: ask %d: the acquisition %r does not support pending points, but %s, so the "
            "points that are being evaluated, or chosen earlier in the batch, are not taken "
            "into account when the next point is scored.",
            self._label,
            view.ask_index,
            self._config.acquisition.type,
            " and ".join(reasons),
        )

    def _decode(self, view: StudyStateView, points: Tensor) -> list[Suggestion]:
        """Decodes the points that the optimizer returned and checks each against the problem.

        Args:
            view: The read-only state of the study, for the problem.
            points: The encoded points, shape `(n, d)`.

        Returns:
            One suggestion for each point, tagged with the phase and the components.

        Raises:
            OptimizerError: if a point decodes to a parameterization that the problem refuses.
        """
        metadata = {
            "phase": "model",
            "surrogate": self._config.surrogate.type,
            "acquisition": self._config.acquisition.type,
            "acquisition_optimizer": self._config.acquisition_optimizer.type,
        }
        suggestions: list[Suggestion] = []
        for position, row in enumerate(points):
            parameters = self._encoder.decode(row)
            try:
                view.problem.validateParameterization(parameters)
            except ParameterizationError as error:
                optimizer = self._config.acquisition_optimizer.type
                raise OptimizerError(
                    f"The optimizer {optimizer!r} returned the point {position}, which "
                    f"decodes to {parameters!r}, and the problem refuses it: {error}",
                    component=f"acquisition_optimizer {optimizer!r}",
                    field_path="points",
                    suggestion="check that the constraints of the search space are the ones "
                    "the optimizer was given, and its tolerance",
                ) from error
            suggestions.append(Suggestion(parameters=parameters, metadata=metadata))
        return suggestions
