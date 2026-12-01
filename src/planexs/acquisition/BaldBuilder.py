"""The `bald_v1` acquisition: Bayesian active learning by disagreement."""

from __future__ import annotations

from typing import Any, cast

from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.bayesian_active_learning import qBayesianActiveLearningByDisagreement

from planexs.acquisition.AbstractAcquisitionBuilder import AbstractAcquisitionBuilder
from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.BaldConfig import BaldConfig
from planexs.acquisition.fullyBayesianExploreModel import fullyBayesianExploreModel
from planexs.acquisition.registerAcquisition import registerAcquisition
from planexs.acquisition.seededSampler import seededSampler

#: Who the errors of this module are about.
_COMPONENT = "acquisition 'bald_v1'"


@registerAcquisition(
    "bald_v1",
    config=BaldConfig,
    description=(
        "Bayesian active learning by disagreement for pure exploration with a fully Bayesian "
        "model: the information that the next observation gives about the hyperparameters."
    ),
    needs=frozenset({"posterior:gaussian_mixture", "goal:explore"}),
    supports=frozenset({"pending:supported", "acquisition:differentiable"}),
)
class BaldBuilder(AbstractAcquisitionBuilder[BaldConfig]):
    """Builds BoTorch's `qBayesianActiveLearningByDisagreement`: the mutual information between
    the next observation and the hyperparameters of the model (specification 5.8, FR21).

    It is active learning, with no direction. A fully Bayesian model keeps a sample of its
    hyperparameters (lengthscales, outputscale, noise), and each sample is a Gaussian process
    that predicts the candidate a little differently. The score is high where the samples
    disagree, because measuring there tells the hyperparameters apart: it is the entropy of the
    mixture of their predictions minus the mean entropy of each prediction, estimated by
    `n_samples` Monte Carlo draws (`BaldConfig`). It is the batch form of BALD, so a batch of
    `q` points is scored as a whole.

    **What it reads.** It needs a fitted surrogate whose posterior is a Gaussian mixture
    (`posterior:gaussian_mixture`: a fully Bayesian model, the engine's
    `SaasFullyBayesianSingleTaskGP`) and an explore goal (`goal:explore`) that names the one
    outcome the model learns. A model of another kind, a model with several outputs, an outcome
    that the model does not have and an explore goal of several outcomes are each an error that
    names the component and a fix, raised before the engine is called
    (`fullyBayesianExploreModel`). No surrogate of planexs is fully Bayesian yet, so the
    compatibility check of a study finds this need unmet until one is registered; the builder
    works with any such model that it is given.

    **Pending points and batches** (`pending:supported`, FR10). The pending points of the
    context are passed to the engine as `X_pending`: a candidate is scored together with them,
    so a policy that builds a batch one point at a time and passes the chosen ones back gets a
    batch whose points complement each other.

    **Gradients** (`acquisition:differentiable`). The engine's function is differentiable in
    the candidate and gives a finite gradient, which a test checks, so the gradient-based
    optimizers accept it.

    **Randomness.** The engine's default sampler takes its seed from the global random number
    generator, so the builder gives it a seeded one, drawn from the generator of the context
    (`seededSampler`). The engine warns (a `RuntimeWarning`) when the Monte Carlo estimate of
    the information gain comes out negative, which means that `n_samples` is too small for the
    model.

    A builder is configured once and builds as often as it is asked; it needs no reference
    set.
    """

    def build(self, context: AcquisitionBuildContext) -> AcquisitionFunction:
        """Builds the information gain about the hyperparameters for the surrogate and the goal
        of the context.

        Args:
            context: The surrogate, the goal, the pending points and the generator. Read-only.
                Its goal must be an explore goal that names the one outcome that the model of
                its surrogate learns, and that model must be fully Bayesian.

        Returns:
            A BoTorch `qBayesianActiveLearningByDisagreement` over the encoded space, scoring a
            batch of `q` candidate points (shape `batch x q x d`) by the information that
            observing them gives about the hyperparameters. It takes the pending points of the
            context into account.

        Raises:
            ConfigError: if the goal is not an explore goal, names an outcome that the problem
                does not have, or names more than one outcome.
            AcquisitionContextError: if the surrogate does not model exactly the explored
                outcome, or its model is not fully Bayesian.
        """
        model = fullyBayesianExploreModel(context, _COMPONENT)
        return qBayesianActiveLearningByDisagreement(
            # The engine annotates the narrower type of its default (a fully Bayesian GP of the
            # SAAS kind, or a list of them), and checks the model itself at run time.
            model=cast(Any, model),
            sampler=seededSampler(context.generator, self.config.n_samples),
            X_pending=context.pending_points,
        )
