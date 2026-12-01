"""The `expected_predictive_information_gain_v1` acquisition."""

from __future__ import annotations

from typing import cast

from botorch.acquisition.acquisition import AcquisitionFunction
from botorch_community.acquisition.bayesian_active_learning import (
    qExpectedPredictiveInformationGain,
)

from planexs.acquisition.AbstractAcquisitionBuilder import AbstractAcquisitionBuilder
from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.baselinePoints import baselinePoints
from planexs.acquisition.drawTestPoints import drawTestPoints
from planexs.acquisition.ExpectedPredictiveInformationGainConfig import (
    ExpectedPredictiveInformationGainConfig,
)
from planexs.acquisition.fullyBayesianExploreModel import fullyBayesianExploreModel
from planexs.acquisition.registerAcquisition import registerAcquisition

#: Who the errors of this module are about.
_COMPONENT = "acquisition 'expected_predictive_information_gain_v1'"


@registerAcquisition(
    "expected_predictive_information_gain_v1",
    config=ExpectedPredictiveInformationGainConfig,
    description=(
        "Expected predictive information gain for pure exploration with a fully Bayesian "
        "model: how much the next observation shrinks the predictive entropy over the space."
    ),
    needs=frozenset({"posterior:gaussian_mixture", "goal:explore"}),
    supports=frozenset({"pending:supported", "acquisition:differentiable"}),
)
class ExpectedPredictiveInformationGainBuilder(
    AbstractAcquisitionBuilder[ExpectedPredictiveInformationGainConfig]
):
    """Builds `qExpectedPredictiveInformationGain` (EPIG) of the BoTorch community package that
    ships with BoTorch: the mutual information between the next observation and the
    predictions of the model over a test set (specification 5.8, FR21).

    It is active learning, with no direction. The score of a candidate is how much the entropy
    of the predictions at the test points falls once the model is conditioned on an observation
    at the candidate, which is the prediction-oriented counterpart of `bald_v1`, that asks
    about the hyperparameters. The test set stands for the whole space: `n_points` points drawn
    by the encoder of the problem (`ExpectedPredictiveInformationGainConfig`,
    `drawTestPoints`), from a scrambled Sobol sequence seeded from the generator of the
    context, so that they are space-filling and are the same for every candidate of one build.
    The engine computes the gain in closed form from the predictive variances, so it draws no
    Monte Carlo samples and needs no sampler.


    **What it reads.** It needs a fitted surrogate whose posterior is a Gaussian mixture
    (`posterior:gaussian_mixture`: a fully Bayesian model, the engine's
    `SaasFullyBayesianSingleTaskGP`) and an explore goal (`goal:explore`) that names the one
    outcome the model learns. A model of another kind, a model with several outputs, an outcome
    that the model does not have and an explore goal of several outcomes are each an error that
    names the component and a fix, raised before the engine is called
    (`fullyBayesianExploreModel`). No surrogate of planexs is fully Bayesian yet, so the
    compatibility check of a study finds this need unmet until one is registered; the builder
    works with any such model that it is given. The engine class first appears in BoTorch 0.17,
    which is the lower bound that the project declares.

    **Pending points and batches** (`pending:supported`, FR10). The pending points of the
    context are passed to the engine as `X_pending`, and a batch is scored as a whole: the
    model is conditioned on the pending points and the candidates together, so a candidate
    next to a pending point adds little.

    **Gradients** (`acquisition:differentiable`). The engine's function is differentiable in
    the candidate and gives a finite gradient, which a test checks.

    A builder is configured once and builds as often as it is asked.
    """

    def build(self, context: AcquisitionBuildContext) -> AcquisitionFunction:
        """Builds the predictive information gain for the surrogate and the goal of the
        context.

        Args:
            context: The surrogate, the goal, the pending points and the generator. Read-only
                except that the build draws a seed from the generator. Its goal must be an
                explore goal that names the one outcome that the model of its surrogate
                learns, and that model must be fully Bayesian.

        Returns:
            A `qExpectedPredictiveInformationGain` over the encoded space, scoring a batch of
            `q` candidate points (shape `batch x q x d`) by how much observing them reduces
            the predictive entropy over a test set of `n_points` points. It takes the pending
            points of the context into account.

        Raises:
            ConfigError: if the goal is not an explore goal, names an outcome that the problem
                does not have, or names more than one outcome.
            AcquisitionContextError: if the surrogate does not model exactly the explored
                outcome, or its model is not fully Bayesian.
        """
        model = fullyBayesianExploreModel(context, _COMPONENT)
        test_points = drawTestPoints(context, self.config.n_points, baselinePoints(model))
        engine = qExpectedPredictiveInformationGain(
            model=model,
            mc_points=test_points,
            X_pending=context.pending_points,
        )
        return cast(AcquisitionFunction, engine)
