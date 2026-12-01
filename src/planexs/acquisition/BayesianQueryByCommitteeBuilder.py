"""The `bayesian_query_by_committee_v1` acquisition: the disagreement between the means."""

from __future__ import annotations

from typing import cast

from botorch.acquisition.acquisition import AcquisitionFunction
from botorch_community.acquisition.bayesian_active_learning import qBayesianQueryByComittee

from planexs.acquisition.AbstractAcquisitionBuilder import AbstractAcquisitionBuilder
from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.BayesianQueryByCommitteeConfig import BayesianQueryByCommitteeConfig
from planexs.acquisition.fullyBayesianExploreModel import fullyBayesianExploreModel
from planexs.acquisition.registerAcquisition import registerAcquisition

#: Who the errors of this module are about.
_COMPONENT = "acquisition 'bayesian_query_by_committee_v1'"


@registerAcquisition(
    "bayesian_query_by_committee_v1",
    config=BayesianQueryByCommitteeConfig,
    description=(
        "Bayesian query by committee for pure exploration with a fully Bayesian model: how "
        "much the predicted means of the samples of the hyperparameters disagree."
    ),
    needs=frozenset({"posterior:gaussian_mixture", "goal:explore"}),
    supports=frozenset({"acquisition:differentiable"}),
)
class BayesianQueryByCommitteeBuilder(
    AbstractAcquisitionBuilder[BayesianQueryByCommitteeConfig]
):
    """Builds `qBayesianQueryByComittee` of the BoTorch community package that ships with
    BoTorch (the engine spells the name with two `t`s): the variance of the mean of a fully
    Bayesian model across its hyperparameter samples (specification 5.8, FR21).

    It is active learning, with no direction. Each sample of the hyperparameters is a Gaussian
    process, and together the samples are a committee: the score of a candidate is the mean,
    over the samples, of the squared distance between the predicted mean of the sample and the
    mean of the mixture, which for one point is the variance of the predicted means. It is high
    where the committee disagrees about the value of the function, and it ignores the noise of
    the observations, which `bayesian_variance_reduction_v1` counts.

    **What it reads.** It needs a fitted surrogate whose posterior is a Gaussian mixture
    (`posterior:gaussian_mixture`: a fully Bayesian model, the engine's
    `SaasFullyBayesianSingleTaskGP`) and an explore goal (`goal:explore`) that names the one
    outcome the model learns. A model of another kind, a model with several outputs, an outcome
    that the model does not have and an explore goal of several outcomes are each an error that
    names the component and a fix, raised before the engine is called
    (`fullyBayesianExploreModel`). No surrogate of planexs is fully Bayesian yet, so the
    compatibility check of a study finds this need unmet until one is registered; the builder
    works with any such model that it is given.

    **What it does not do.** It scores one point at a time, and it does not support
    `pending:supported`. For each sample the engine builds the matrix of the outer product of
    the deviations of the means of the `q` candidates, which has rank one, so its determinant
    is zero for any `q` of two or more: a batch of two points scores about `1e-24` and a batch
    of three about `1e-45`, which is rounding and not information. The pending points of the
    context are added to the candidates by the engine, so with a single pending point the score
    of a single candidate falls to the same rounding noise. The builder therefore does not pass
    them on, as `straddle_v1` does not, and its score is the one of the candidate alone. A
    batch is built by an optimizer that picks points one after the other, with `q = 1`.


    **Gradients** (`acquisition:differentiable`). The engine's function is differentiable in
    the candidate and gives a finite gradient for one point, which a test checks.

    A builder is configured once and builds as often as it is asked; it draws no random number
    and needs no reference set. It has no setting (`BayesianQueryByCommitteeConfig`).
    """

    def build(self, context: AcquisitionBuildContext) -> AcquisitionFunction:
        """Builds the disagreement between the means for the surrogate and the goal of the
        context.

        Args:
            context: The surrogate, the goal and the generator. Read-only. Its goal must be an
                explore goal that names the one outcome that the model of its surrogate
                learns, and that model must be fully Bayesian. The pending points are not
                used and the generator is not drawn from.

        Returns:
            A `qBayesianQueryByComittee` over the encoded space, scoring candidates of one
            point each (shape `batch x 1 x d`) by the variance of the predicted means of the
            hyperparameter samples.

        Raises:
            ConfigError: if the goal is not an explore goal, names an outcome that the problem
                does not have, or names more than one outcome.
            AcquisitionContextError: if the surrogate does not model exactly the explored
                outcome, or its model is not fully Bayesian.
        """
        model = fullyBayesianExploreModel(context, _COMPONENT)
        return cast(AcquisitionFunction, qBayesianQueryByComittee(model=model))
