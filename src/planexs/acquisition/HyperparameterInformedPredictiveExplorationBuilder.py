"""The `hyperparameter_informed_predictive_exploration_v1` acquisition."""

from __future__ import annotations

from typing import cast

from botorch.acquisition.acquisition import AcquisitionFunction
from botorch_community.acquisition.bayesian_active_learning import (
    qHyperparameterInformedPredictiveExploration,
)

from planexs.acquisition.AbstractAcquisitionBuilder import AbstractAcquisitionBuilder
from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.baselinePoints import baselinePoints
from planexs.acquisition.drawTestPoints import drawTestPoints
from planexs.acquisition.fullyBayesianExploreModel import fullyBayesianExploreModel
from planexs.acquisition.HyperparameterInformedPredictiveExplorationConfig import (
    HyperparameterInformedPredictiveExplorationConfig,
)
from planexs.acquisition.registerAcquisition import registerAcquisition
from planexs.acquisition.seededSampler import seededSampler

#: Who the errors of this module are about.
_COMPONENT = "acquisition 'hyperparameter_informed_predictive_exploration_v1'"


@registerAcquisition(
    "hyperparameter_informed_predictive_exploration_v1",
    config=HyperparameterInformedPredictiveExplorationConfig,
    description=(
        "Hyperparameter-informed predictive exploration (HIPE) for pure exploration with a "
        "fully Bayesian model: predictive information gain plus a weighted BALD term."
    ),
    needs=frozenset({"posterior:gaussian_mixture", "goal:explore"}),
    supports=frozenset({"pending:supported", "acquisition:differentiable"}),
)
class HyperparameterInformedPredictiveExplorationBuilder(
    AbstractAcquisitionBuilder[HyperparameterInformedPredictiveExplorationConfig]
):
    """Builds `qHyperparameterInformedPredictiveExploration` (HIPE) of the BoTorch community
    package that ships with BoTorch: the expected predictive information gain plus the
    information gain about the hyperparameters, weighted by a factor that the engine tunes
    (specification 5.8, FR21).

    It is active learning, with no direction. The score of a candidate is `beta * BALD + EPIG`:
    the predictive information gain over a test set (`expected_predictive_information_gain_v1`)
    keeps the points that improve the model's predictions over the whole space, and the BALD
    term (`bald_v1`) keeps the points that tell the hyperparameter samples apart. `beta` puts
    the two on one scale: the engine sets it to the largest value of the conditional
    hyperparameter information gain over `beta_tuning_samples` Sobol points of the space. The
    test set stands for the whole space: `n_points` points drawn by the encoder of the problem
    (`HyperparameterInformedPredictiveExplorationConfig`, `drawTestPoints`), seeded from the
    generator of the context. The entropy of the mixture is estimated by `n_samples` Monte
    Carlo draws from a seeded sampler (`seededSampler`). The bounds of the tuning points are
    the unit bounds of the encoding.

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
    context are passed to the engine as `X_pending`, and a batch is scored as a whole.

    **Gradients** (`acquisition:differentiable`). The engine's function is differentiable in
    the candidate and gives a finite gradient, which a test checks.

    **The tuning factor.** The engine computes `beta` the first time the function is called
    and again whenever the batch size `q` changes, and the Sobol points that it tunes over come
    from torch's global random number generator, which the builder cannot seed: two builds from
    the same context can tune `beta` differently unless the global generator is seeded alike
    before the first call. The factor is also not refreshed when the model is refitted, so
    build a new acquisition after every fit, as the policies do.

    A builder is configured once and builds as often as it is asked.
    """

    def build(self, context: AcquisitionBuildContext) -> AcquisitionFunction:
        """Builds the hyperparameter-informed predictive exploration for the surrogate and the
        goal of the context.

        Args:
            context: The surrogate, the goal, the pending points and the generator. Read-only
                except that the build draws two seeds from the generator. Its goal must be an
                explore goal that names the one outcome that the model of its surrogate
                learns, and that model must be fully Bayesian.

        Returns:
            A `qHyperparameterInformedPredictiveExploration` over the encoded space, scoring a
            batch of `q` candidate points (shape `batch x q x d`). It takes the pending points
            of the context into account.

        Raises:
            ConfigError: if the goal is not an explore goal, names an outcome that the problem
                does not have, or names more than one outcome.
            AcquisitionContextError: if the surrogate does not model exactly the explored
                outcome, or its model is not fully Bayesian.
        """
        model = fullyBayesianExploreModel(context, _COMPONENT)
        test_points = drawTestPoints(context, self.config.n_points, baselinePoints(model))
        engine = qHyperparameterInformedPredictiveExploration(
            model=model,
            mc_points=test_points,
            # A surrogate checks that its encoder has the precision of its model.
            bounds=context.encoder.unit_bounds,
            sampler=seededSampler(context.generator, self.config.n_samples),
            X_pending=context.pending_points,
            beta_tuning_samples=self.config.beta_tuning_samples,
        )
        return cast(AcquisitionFunction, engine)
