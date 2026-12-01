"""The fully Bayesian model that an active-learning acquisition reads, from a build context."""

from __future__ import annotations

from botorch.models.model import Model
from botorch.utils.transforms import is_fully_bayesian

from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.AcquisitionContextError import AcquisitionContextError
from planexs.acquisition.requireExploreGoal import requireExploreGoal
from planexs.core.ConfigError import ConfigError


def fullyBayesianExploreModel(context: AcquisitionBuildContext, component: str) -> Model:
    """The native model of a build context, for an acquisition that learns one outcome with a
    fully Bayesian model.

    The active-learning acquisitions of the engine that planexs registers (`bald_v1` and the
    others of the same family) have no direction: they read an explore goal, and they are
    functions of a model whose hyperparameters are sampled (a mixture of Gaussian processes)
    and not fitted to one value. The engine refuses any other model, and refuses a model of
    several outputs, so this checks both before the engine is called, in words that name the
    component and a fix (specification 3.6). The compatibility check refuses the same
    combinations when a study is built (`goal:explore`, `posterior:gaussian_mixture`); this is
    the same refusal for a builder that is called directly.

    Args:
        context: The build context.
        component: Who is asking, for the message, in the form `"acquisition 'bald_v1'"`.

    Returns:
        The native model of the surrogate, which is fully Bayesian and has one output, which is
        the one outcome that the goal explores. The model of the surrogate itself, not a copy.

    Raises:
        ConfigError: if the goal is not an explore goal, names an outcome that the problem does
            not have, or names more than one outcome.
        AcquisitionContextError: if the surrogate does not model exactly the explored outcome,
            or its model is not fully Bayesian.
    """
    goal = requireExploreGoal(context, component)
    explored = goal.effectiveOutcomes(context.problem)
    if len(explored) != 1:  # structural: the engine's functions learn a single output
        raise ConfigError(
            f"The {component} learns a single outcome, and the explore goal names "
            f"{len(explored)}: {list(explored)!r}.",
            component=component,
            field_path="goal.outcomes",
            suggestion="name one outcome in the explore goal, or use an acquisition that "
            "learns several outcomes, such as 'neg_integrated_variance_v1'",
        )
    model = context.surrogate.model
    # A surrogate has one output of its model for each outcome name, so the model of a
    # surrogate of exactly the explored outcome has that one output.
    if context.surrogate.outcome_names != explored:
        raise AcquisitionContextError(
            f"The {component} learns the outcome {explored[0]!r}, and the surrogate models "
            f"{list(context.surrogate.outcome_names)!r}: its model must have that one outcome "
            "as its only output.",
            component=component,
            field_path="surrogate.outcome_names",
            suggestion=f"fit a surrogate on the outcome {explored[0]!r} alone",
        )
    if not is_fully_bayesian(model):
        raise AcquisitionContextError(
            f"The {component} needs a fully Bayesian model, a mixture of Gaussian processes "
            f"over samples of the hyperparameters, and the model of the surrogate is a "
            f"{type(model).__name__}.",
            component=component,
            field_path="surrogate.model",
            suggestion="use a surrogate whose posterior is a Gaussian mixture "
            "(`posterior:gaussian_mixture`, the engine's SaasFullyBayesianSingleTaskGP), or "
            "an acquisition for the posterior of this surrogate",
        )
    return model
