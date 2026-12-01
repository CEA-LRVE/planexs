"""The `conditional_hyperparameter_information_gain_v1` acquisition."""

from __future__ import annotations

from typing import cast

from botorch.acquisition.acquisition import AcquisitionFunction
from botorch_community.acquisition.bayesian_active_learning import (
    qConditionalHyperparameterInformationGain,
)

from planexs.acquisition.AbstractAcquisitionBuilder import AbstractAcquisitionBuilder
from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.baselinePoints import baselinePoints
from planexs.acquisition.ConditionalHyperparameterInformationGainConfig import (
    ConditionalHyperparameterInformationGainConfig,
)
from planexs.acquisition.drawTestPoints import drawTestPoints
from planexs.acquisition.fullyBayesianExploreModel import fullyBayesianExploreModel
from planexs.acquisition.registerAcquisition import registerAcquisition
from planexs.acquisition.seededSampler import seededSampler

#: Who the errors of this module are about.
_COMPONENT = "acquisition 'conditional_hyperparameter_information_gain_v1'"


@registerAcquisition(
    "conditional_hyperparameter_information_gain_v1",
    config=ConditionalHyperparameterInformationGainConfig,
    description=(
        "Conditional hyperparameter information gain for pure exploration with a fully "
        "Bayesian model: what a candidate teaches about the hyperparameters, over a test set."
    ),
    needs=frozenset({"posterior:gaussian_mixture", "goal:explore"}),
    supports=frozenset({"pending:supported", "acquisition:differentiable"}),
)
class ConditionalHyperparameterInformationGainBuilder(
    AbstractAcquisitionBuilder[ConditionalHyperparameterInformationGainConfig]
):
    """Builds `qConditionalHyperparameterInformationGain` (CHIG) of the BoTorch community
    package that ships with BoTorch: the mutual information between the hyperparameters of the
    model and its predictions at a test set, once the model has been conditioned on the
    candidate (specification 5.8, FR21).

    It is active learning, with no direction. It is close to `bald_v1`, but it measures the
    disagreement between the hyperparameter samples at the points of a test set, with the model
    conditioned on the candidate, instead of at the candidate itself. The test set stands for
    the whole space: `n_points` points drawn by the encoder of the problem
    (`ConditionalHyperparameterInformationGainConfig`, `drawTestPoints`), from a scrambled
    Sobol sequence seeded from the generator of the context. The entropy of the mixture is
    estimated by `n_samples` Monte Carlo draws from a seeded sampler (`seededSampler`).


    The engine documents this function as a helper that tunes
    `hyperparameter_informed_predictive_exploration_v1`, and says that it has no empirically
    demonstrated stand-alone utility. It is registered because it is a class of the installed
    package that the card asks for and because it is a legitimate acquisition of its own, not
    because it is recommended: prefer `bald_v1` or the predictive information gain unless the
    experiment calls for this one.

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
    context are passed to the engine as `X_pending`, and a batch is scored as a whole, with the
    model conditioned on the pending points and the candidates together.

    **Gradients** (`acquisition:differentiable`). The engine's function is differentiable in
    the candidate and gives a finite gradient, which a test checks.

    A builder is configured once and builds as often as it is asked.
    """

    def build(self, context: AcquisitionBuildContext) -> AcquisitionFunction:
        """Builds the conditional hyperparameter information gain for the surrogate and the
        goal of the context.

        Args:
            context: The surrogate, the goal, the pending points and the generator. Read-only
                except that the build draws two seeds from the generator. Its goal must be an
                explore goal that names the one outcome that the model of its surrogate
                learns, and that model must be fully Bayesian.

        Returns:
            A `qConditionalHyperparameterInformationGain` over the encoded space, scoring a
            batch of `q` candidate points (shape `batch x q x d`) by what observing them
            teaches about the hyperparameters over a test set of `n_points` points. It takes
            the pending points of the context into account.

        Raises:
            ConfigError: if the goal is not an explore goal, names an outcome that the problem
                does not have, or names more than one outcome.
            AcquisitionContextError: if the surrogate does not model exactly the explored
                outcome, or its model is not fully Bayesian.
        """
        model = fullyBayesianExploreModel(context, _COMPONENT)
        test_points = drawTestPoints(context, self.config.n_points, baselinePoints(model))
        engine = qConditionalHyperparameterInformationGain(
            model=model,
            mc_points=test_points,
            X_pending=context.pending_points,
            sampler=seededSampler(context.generator, self.config.n_samples),
        )
        return cast(AcquisitionFunction, engine)
