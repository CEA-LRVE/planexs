"""The `bayesian_variance_reduction_v1` acquisition: the predictive variance of a mixture."""

from __future__ import annotations

from typing import cast

from botorch.acquisition.acquisition import AcquisitionFunction
from botorch_community.acquisition.bayesian_active_learning import qBayesianVarianceReduction

from planexs.acquisition.AbstractAcquisitionBuilder import AbstractAcquisitionBuilder
from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.BayesianVarianceReductionConfig import BayesianVarianceReductionConfig
from planexs.acquisition.fullyBayesianExploreModel import fullyBayesianExploreModel
from planexs.acquisition.registerAcquisition import registerAcquisition

#: Who the errors of this module are about.
_COMPONENT = "acquisition 'bayesian_variance_reduction_v1'"


@registerAcquisition(
    "bayesian_variance_reduction_v1",
    config=BayesianVarianceReductionConfig,
    description=(
        "Global variance reduction for pure exploration with a fully Bayesian model: the "
        "predictive variance of the candidate, over all samples of the hyperparameters."
    ),
    needs=frozenset({"posterior:gaussian_mixture", "goal:explore"}),
    supports=frozenset({"pending:supported", "acquisition:differentiable"}),
)
class BayesianVarianceReductionBuilder(
    AbstractAcquisitionBuilder[BayesianVarianceReductionConfig]
):
    """Builds `qBayesianVarianceReduction` of the BoTorch community package that ships with
    BoTorch: the predictive variance of the candidate under a fully Bayesian model, after
    MacKay's active data selection (specification 5.8, FR21).

    It is active learning, with no direction. The score of a candidate is the determinant of
    the covariance of the mixture of the predictions of all the samples of the hyperparameters,
    with the observation noise: for one point, its predictive variance. The model is least
    sure of the points that are far from the data, so they score highest, and the score never
    needs the observed values. Unlike `neg_integrated_variance_v1` it does not average over the
    space and does not look ahead to what the point would teach the model; it only asks where
    the model is most uncertain, and it needs no test set.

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
    context are passed to the engine as `X_pending`, and a batch is scored as the joint
    variance of its points together with them: a candidate next to a pending point adds
    little, so a policy that builds a batch one point at a time gets a spread-out batch.

    **Gradients** (`acquisition:differentiable`). The engine's function is differentiable in
    the candidate and gives a finite gradient, which a test checks.

    A builder is configured once and builds as often as it is asked; it draws no random number
    and needs no reference set. It has no setting (`BayesianVarianceReductionConfig`).
    """

    def build(self, context: AcquisitionBuildContext) -> AcquisitionFunction:
        """Builds the predictive variance for the surrogate and the goal of the context.

        Args:
            context: The surrogate, the goal, the pending points and the generator. Read-only.
                Its goal must be an explore goal that names the one outcome that the model of
                its surrogate learns, and that model must be fully Bayesian.

        Returns:
            A `qBayesianVarianceReduction` over the encoded space, scoring a batch of `q`
            candidate points (shape `batch x q x d`) by the determinant of the predictive
            covariance of the mixture. It takes the pending points of the context into
            account.

        Raises:
            ConfigError: if the goal is not an explore goal, names an outcome that the problem
                does not have, or names more than one outcome.
            AcquisitionContextError: if the surrogate does not model exactly the explored
                outcome, or its model is not fully Bayesian.
        """
        model = fullyBayesianExploreModel(context, _COMPONENT)
        return cast(
            AcquisitionFunction,
            qBayesianVarianceReduction(model=model, X_pending=context.pending_points),
        )
