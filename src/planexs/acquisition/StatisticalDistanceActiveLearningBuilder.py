"""The `statistical_distance_active_learning_v1` acquisition."""

from __future__ import annotations

from typing import cast

from botorch.acquisition.acquisition import AcquisitionFunction
from botorch_community.acquisition.bayesian_active_learning import (
    qStatisticalDistanceActiveLearning,
)

from planexs.acquisition.AbstractAcquisitionBuilder import AbstractAcquisitionBuilder
from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.fullyBayesianExploreModel import fullyBayesianExploreModel
from planexs.acquisition.registerAcquisition import registerAcquisition
from planexs.acquisition.StatisticalDistanceActiveLearningConfig import (
    StatisticalDistanceActiveLearningConfig,
)

#: Who the errors of this module are about.
_COMPONENT = "acquisition 'statistical_distance_active_learning_v1'"


@registerAcquisition(
    "statistical_distance_active_learning_v1",
    config=StatisticalDistanceActiveLearningConfig,
    description=(
        "Statistical distance active learning for pure exploration with a fully Bayesian "
        "model: how far the prediction of each hyperparameter sample is from the mixture."
    ),
    needs=frozenset({"posterior:gaussian_mixture", "goal:explore"}),
    supports=frozenset({"pending:supported", "acquisition:differentiable"}),
)
class StatisticalDistanceActiveLearningBuilder(
    AbstractAcquisitionBuilder[StatisticalDistanceActiveLearningConfig]
):
    """Builds `qStatisticalDistanceActiveLearning` (SAL) of the BoTorch community package that
    ships with BoTorch: the statistical distance between the prediction of each hyperparameter
    sample and the prediction of the mixture (specification 5.8, FR21).

    It is active learning, with no direction. Each sample of the hyperparameters of a fully
    Bayesian model predicts the candidate with its own Gaussian, and the mixture predicts it
    with their average. The score of a candidate is the mean over the samples of a distance
    between the two (`distance_metric` of `StatisticalDistanceActiveLearningConfig`: the
    Hellinger distance or the Kullback-Leibler divergence), computed in closed form for
    Gaussians: it is high where the samples disagree about the whole predictive distribution,
    the mean and the spread, and not only about the mean as `bayesian_query_by_committee_v1`
    does. It is the batch form, so a batch of `q` points is scored as a whole.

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
    context are passed to the engine as `X_pending`, and a batch is scored as a whole, so a
    policy that builds a batch one point at a time and passes the chosen ones back gets a
    batch whose points complement each other.

    **Gradients** (`acquisition:differentiable`). The engine's function is differentiable in
    the candidate and gives a finite gradient, which a test checks.

    A builder is configured once and builds as often as it is asked; it draws no random number
    and needs no reference set.
    """

    def build(self, context: AcquisitionBuildContext) -> AcquisitionFunction:
        """Builds the statistical distance score for the surrogate and the goal of the context.

        Args:
            context: The surrogate, the goal, the pending points and the generator. Read-only.
                Its goal must be an explore goal that names the one outcome that the model of
                its surrogate learns, and that model must be fully Bayesian.

        Returns:
            A `qStatisticalDistanceActiveLearning` over the encoded space, scoring a batch of
            `q` candidate points (shape `batch x q x d`) by the mean statistical distance
            between the prediction of each hyperparameter sample and the mixture. It takes the
            pending points of the context into account.

        Raises:
            ConfigError: if the goal is not an explore goal, names an outcome that the problem
                does not have, or names more than one outcome.
            AcquisitionContextError: if the surrogate does not model exactly the explored
                outcome, or its model is not fully Bayesian.
        """
        model = fullyBayesianExploreModel(context, _COMPONENT)
        engine = qStatisticalDistanceActiveLearning(
            model=model,
            X_pending=context.pending_points,
            distance_metric=self.config.distance_metric,
        )
        return cast(AcquisitionFunction, engine)
