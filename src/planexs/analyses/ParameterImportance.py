"""The `parameter_importance_v1` analysis: variance-based sensitivity of the surrogate."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from torch import Tensor

from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.OutcomeImportance import OutcomeImportance
from planexs.analyses.ParameterImportanceConfig import ParameterImportanceConfig
from planexs.analyses.ParameterImportanceResult import ParameterImportanceResult
from planexs.analyses.registerAnalysis import registerAnalysis
from planexs.analyses.saltelliMatrices import saltelliMatrices
from planexs.analyses.sobolIndices import sobolIndices
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.core.ConfigError import ConfigError
from planexs.surrogates.PredictionSpace import PredictionSpace
from planexs.surrogates.Surrogate import Surrogate


@registerAnalysis(
    "parameter_importance_v1",
    config=ParameterImportanceConfig,
    description=(
        "Variance-based global sensitivity: the first-order and total-order Sobol indices of "
        "each searched parameter for each outcome, from the posterior mean of the surrogate."
    ),
    needs=frozenset({"posterior:marginal_normal"}),
)
class ParameterImportance(
    AbstractAnalysis[ParameterImportanceConfig, ParameterImportanceResult]
):
    """How much each searched parameter matters for each outcome, according to the surrogate
    (specification 5.10; FR6, 3.5).

    It is an analysis of the surrogate and not of the history: it needs no goal, runs with no
    loop (specification FR22) and answers the question "what does the model think the outcome
    depends on". It computes the variance-based global sensitivity (Sobol) indices of the
    posterior mean of the surrogate, written here and with no dependence on Ax or on any
    sensitivity library.

    **The method** is Saltelli's scheme. Two independent samples `A` and `B` of `N` points of
    the search space are drawn (`saltelliMatrices`), and, for each searched parameter `i`, the
    sample `AB_i` is `A` with the parameter `i` of every point replaced by that of the same
    row of `B`. The posterior mean of every outcome is evaluated at the `N * (d + 2)` points,
    and `sobolIndices` turns the values into the first-order index of each parameter (the
    share of the variance that it explains on its own) and its total-order index (the share
    that it explains together with its interactions). Only the mean is used, so the result
    says what the model's best guess depends on and not how sure the model is.

    **Every parameter varies independently** over the distribution that the space's sampler
    draws from: uniform in the encoding, so log-uniform for a log-scaled range, one level as
    likely as another for a choice, and the end values of a grid or of an ordered choice half
    as likely as the others, from the rounding. This is the assumption of the indices, and it
    is why a search space with parameter constraints is refused (below).

    **Categorical parameters are handled.** A parameter is one coordinate of the sample, and
    it fills all the columns that the encoder gives it, so an unordered choice is exchanged as
    a whole one-hot block between `A` and `B` and never as a column at a time. Its importance
    is that of the parameter, and not of a column of its encoding. Integer, stepped and
    ordered parameters are rounded onto their values like every point of the search space.

    **Conditional parameters.** A parameter that exists only when another has a given value is
    sampled like any other, and dropped from the parameterization when it is inactive, as the
    encoder does everywhere. It can only matter when it is active, so its importance is the
    importance of its effect over the points where it exists, weighted by how often that is.

    **What it refuses.** A search space with parameter constraints, because a constraint
    couples the parameters: exchanging one between two feasible points can give an infeasible
    one, outside the space that the surrogate is asked about. The indices of dependent inputs
    are a different method and a different analysis. Parameters that are fixed or derived are
    not searched, and are not in the result.

    **The result states what it describes** (specification 3.11): the space of the function
    (`latent`: the latent function with no observation noise, which for a classifier is on the
    scale of its link and not a probability), how many observations the surrogate was fitted
    on, and whether the builder flagged that as too few. An outcome that is constant over the
    sample has no variance to share out, and its indices are `None`.

    **Cost and randomness.** The surrogate is evaluated `N * (d + 2)` times, in `d + 2`
    batched calls, and every parameterization is checked, encoded and decoded one by one, so
    the cost is linear in `N` and in `d` and the large part of it is not the model. The
    sample comes from the random sources of the state, so the same state gives the same
    indices (specification 3.7). The goal of the state is not read, and the surrogate is asked
    for once, after the search space has been checked.

    Needs `posterior:marginal_normal`, which the surrogate declares (a normal marginal at each
    point, which gives the mean this analysis uses): the compatibility check refuses it for a
    surrogate without one, before it runs.
    """

    def compute(
        self, state: AnalysisState, provider: SurrogateProvider
    ) -> ParameterImportanceResult:
        """The importance of each searched parameter for each analysed outcome.

        Args:
            state: The read-only state of the study. Its search space must have no parameter
                constraint. Its goal is not read.
            provider: Gives the surrogate fitted to the history. It is asked once, after the
                search space has been checked.

        Returns:
            The result: the first-order and total-order index of each parameter, for each
            outcome, with the space they describe and what the surrogate was fitted on.

        Raises:
            ConfigError: if the search space has parameter constraints, or an outcome to
                analyse is not modelled by the surrogate. The message names the analysis.
            Exception: whatever the provider raises when it cannot give a surrogate, for
                example `ModelNotReadyError` for a history with too few completed trials.
        """
        self._requireIndependentParameters(state)
        surrogate = provider.surrogate()
        encoder = surrogate.encoder
        encodings = encoder.encodings
        names = self._analysedOutcomes(surrogate)
        generator = state.generatorFor(f"analysis.{self.config.type}")
        seed = int(generator.integers(np.iinfo(np.int32).max))
        a, b = saltelliMatrices(encoder, self.config.n_samples, seed)

        f_a, space = self._means(surrogate, a, names)
        f_b, _ = self._means(surrogate, b, names)
        f_ab = {name: np.empty((len(encodings), a.shape[0])) for name in names}
        for position, encoding in enumerate(encodings):
            columns = slice(encoding.column, encoding.column + encoding.n_columns)
            mixed = a.clone()
            mixed[:, columns] = b[:, columns]  # the whole group of columns of the parameter
            means, _ = self._means(surrogate, mixed, names)
            for name in names:
                f_ab[name][position] = means[name]

        parameters = [encoding.name for encoding in encodings]
        outcomes = []
        for name in names:
            variance, first, total = sobolIndices(f_a[name], f_b[name], f_ab[name])
            outcomes.append(
                OutcomeImportance(
                    outcome=name,
                    variance=variance,
                    first_order=_byParameter(parameters, first),
                    total_order=_byParameter(parameters, total),
                )
            )
        return ParameterImportanceResult(
            analysis=self.config.type,
            history_version=state.history_version,
            space=space,
            n_samples=self.config.n_samples,
            n_observations=surrogate.status.n_observations,
            is_low_data=surrogate.status.is_low_data,
            outcomes=tuple(outcomes),
        )

    def _requireIndependentParameters(self, state: AnalysisState) -> None:
        """Refuses a search space whose parameters are not free to vary independently.

        Args:
            state: The state of the study.

        Raises:
            ConfigError: if the search space has parameter constraints. The message names the
                analysis and the types of the constraints.
        """
        constraints = state.problem.search_space.constraints
        if constraints:
            kinds = sorted({str(constraint.toDict()["type"]) for constraint in constraints})
            raise ConfigError(
                f"The {self.label} exchanges one parameter at a time between two points of "
                "the search space, which assumes that the parameters vary independently, but "
                f"the search space has {len(constraints)} constraint(s) of type "
                f"{', '.join(kinds)} that couple them: a point with one parameter exchanged "
                "can break them and lie outside the search space.",
                component=self.label,
                field_path="problem.search_space.constraints",
                suggestion="analyse a search space without parameter constraints",
            )

    def _analysedOutcomes(self, surrogate: Surrogate) -> list[str]:
        """The outcomes to analyse: those that were asked for, or all that the model has.

        Args:
            surrogate: The surrogate.

        Returns:
            The names, in the order asked for, or in the order of the problem.

        Raises:
            ConfigError: if a name that was asked for is not modelled. The message lists those
                that are.
        """
        modelled = list(surrogate.outcome_names)
        wanted = modelled if self.config.outcomes is None else list(self.config.outcomes)
        missing = [name for name in wanted if name not in modelled]
        if missing:
            raise ConfigError(
                f"The {self.label} was asked to analyse {missing!r}, but the surrogate "
                f"models only {modelled!r}.",
                component=self.label,
                field_path="outcomes",
                suggestion="name outcomes that the surrogate models, or leave 'outcomes' "
                "unset",
            )
        return wanted

    @staticmethod
    def _means(
        surrogate: Surrogate, points: Tensor, names: list[str]
    ) -> tuple[dict[str, NDArray[np.float64]], PredictionSpace]:
        """The posterior mean of each analysed outcome at encoded points.

        Args:
            surrogate: The surrogate.
            points: Encoded points, shape `(n, d)`.
            names: The outcomes to read.

        Returns:
            The means, a vector of `n` values for each outcome, and the space they are in.
        """
        encoder = surrogate.encoder
        prediction = surrogate.predict([encoder.decode(row) for row in points])
        means = {name: np.asarray(prediction.mean[name], dtype=np.float64) for name in names}
        return means, prediction.space


def _byParameter(
    parameters: list[str], indices: NDArray[np.float64] | None
) -> dict[str, float | None]:
    """The indices of a kind, keyed by the parameter they belong to.

    Args:
        parameters: The searched parameters, in order.
        indices: One index for each, or `None` if there is no variance to share out.

    Returns:
        A mapping from parameter name to index (`None` for every parameter if `indices` is).
    """
    if indices is None:
        return dict.fromkeys(parameters)
    return {name: float(index) for name, index in zip(parameters, indices, strict=True)}
