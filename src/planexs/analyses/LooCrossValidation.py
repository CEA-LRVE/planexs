"""The `loo_cross_validation_v1` analysis: leave-one-out diagnostics of an exact GP."""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import Any

import torch
from botorch.cross_validation import efficient_loo_cv
from botorch.models.model import ModelList
from gpytorch.models import ExactGP
from torch import Tensor

from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.HeldOutPoint import HeldOutPoint
from planexs.analyses.LooCrossValidationConfig import LooCrossValidationConfig
from planexs.analyses.LooCrossValidationResult import LooCrossValidationResult
from planexs.analyses.OutcomeCrossValidation import OutcomeCrossValidation
from planexs.analyses.registerAnalysis import registerAnalysis
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.surrogates.SurrogateModelError import SurrogateModelError


@registerAnalysis(
    "loo_cross_validation_v1",
    config=LooCrossValidationConfig,
    description=(
        "Leave-one-out diagnostics of an exact surrogate: each completed trial predicted from "
        "the others, with its standardized residual and the empirical coverage."
    ),
    needs=frozenset({"posterior:gaussian"}),
)
class LooCrossValidation(AbstractAnalysis[LooCrossValidationConfig, LooCrossValidationResult]):
    """Predicts each observation from all the others, and compares (specification 5.10; FR8).

    It is a diagnostic of the surrogate: it needs no goal, runs with no loop (specification
    FR22) and answers "when the model is not told an observation, is it right about it, and
    does it know how sure it is". For each completed trial and each outcome it gives the
    predictive mean and standard deviation of the observation from the other observations, the
    standardized residual, and, for each configured level, the share of the observations that
    fell in their central predictive interval.

    **The method** is the closed form of leave-one-out for an exact Gaussian process
    (Rasmussen and Williams, section 5.4.2), taken from the engine (`efficient_loo_cv`,
    specification 3.5): one factorization of the covariance matrix gives all the held-out
    predictions, so the cost is cubic in the number of observations, once, and not once for
    each of them. A model of several independent outputs, batched or a list of models, is
    treated output by output.

    **It is not a refit, and it is optimistic.** The hyperparameters, and the statistics of
    the outcome transform (the mean and spread of a standardization), are those fitted to all
    the observations, the held-out one included. What is held out is the conditioning: each
    prediction is exactly what the same model gives when it is conditioned on the other
    observations. A model fitted afresh without the point has not seen it at all, and it
    predicts it less well. On noiseless toy functions with 6 to 16 points, the closed form
    had the smaller error than such refits in 29 cases of 30, and its 95 percent intervals
    never covered fewer points and often covered more (once all of them against half). So a
    bad result here is a reason to distrust a model, and a good one is weaker evidence for
    it, above all on few observations. The two agree when removing one observation hardly
    moves the fit.

    **Replicates.** One trial is held out at a time. If another trial evaluated the same
    parameterization, the model still sees it, so the point is easier to predict than a new
    place would be.

    **What the numbers describe** (specification 3.11): the distribution of the *observation*,
    noise included (the known noise of that trial, or the noise that the model inferred),
    which is what an observed value can be compared with. `mean` and `std` are in the units of
    the outcome. The standardized residual and the coverage are taken in the space in which
    the model is Gaussian. When the outcomes are rescaled linearly this makes no difference.
    Under a nonlinear transform (`log_v1`) the predictive distribution in the units of the
    outcome is not Gaussian: `mean` and `std` are then its moments (a log-normal's), and the
    residual is not `(observed - mean) / std`. The coverage still means what it says, because
    the interval in the model's space maps to an interval of the same probability.

    **What it needs.** A Gaussian posterior (`posterior:gaussian`), which the compatibility
    check asks of the surrogate before anything is computed, and a native model that is an
    exact GP, or a list of them: any other model is refused when the analysis runs. The
    surrogate must have been fitted to the completed trials of the state, in their order,
    which is checked against what the trials observed (`data_match_tolerance`).

    It draws no random number, and the goal of the state is not read.
    """

    def compute(
        self, state: AnalysisState, provider: SurrogateProvider
    ) -> LooCrossValidationResult:
        """The held-out prediction of every completed trial, and the coverage.

        Args:
            state: The read-only state of the study. Its completed trials are held out one at
                a time; the others are ignored. Its goal is not read.
            provider: Gives the surrogate fitted to the history. It is asked once.

        Returns:
            The result: for each outcome of the surrogate, one held-out point for each
            completed trial, in the order of the history, and the coverage at each level.

        Raises:
            SurrogateModelError: if the native model is not an exact GP or a list of them, it
                was not fitted to the completed trials of the state, or the closed form gives
                a number that is not finite.
            Exception: whatever the provider raises when it cannot give a surrogate, for
                example `ModelNotReadyError` for a history with too few completed trials.
        """
        surrogate = provider.surrogate()
        trials = state.trialsIn(TrialState.completed)
        names = surrogate.outcome_names
        tables = [self._leaveEachOut(model) for model in self._exactModels(surrogate.model)]
        self._requireOneRowPerTrial(tables, len(trials))
        # One matrix of shape (trials, outcomes) for each quantity, the outputs of the models
        # side by side in the order of the surrogate's outcomes.
        targets, means, stds, residuals = (
            torch.cat(parts, dim=1) for parts in zip(*tables, strict=True)
        )
        observed = self._observedValues(trials, names)
        self._requireTheSameData(trials, names, observed, targets)

        levels = tuple(self.config.coverage_levels)
        outcomes = []
        for column, name in enumerate(names):
            points = tuple(
                HeldOutPoint(
                    trial_id=trial.id,
                    observed=observed[row, column].item(),
                    mean=means[row, column].item(),
                    std=stds[row, column].item(),
                    standardized_residual=residuals[row, column].item(),
                )
                for row, trial in enumerate(trials)
            )
            coverage = tuple(
                OutcomeCrossValidation.empiricalCoverage(points, level) for level in levels
            )
            outcomes.append(
                OutcomeCrossValidation(outcome=name, points=points, coverage=coverage)
            )
        return LooCrossValidationResult(
            analysis=self.config.type,
            history_version=state.history_version,
            space="response",
            includes_observation_noise=True,
            n_observations=len(trials),
            is_low_data=surrogate.status.is_low_data,
            coverage_levels=levels,
            outcomes=tuple(outcomes),
        )

    def _exactModels(self, model: object) -> list[ExactGP]:
        """The exact GPs that the native model is made of.

        Args:
            model: The native model of the surrogate.

        Returns:
            The members of a list of models, in the order of their outputs, or the model
            itself.

        Raises:
            SurrogateModelError: if one of them is not an exact GP, or is an ensemble (a fully
                Bayesian model), whose predictions are a mixture and not one Gaussian.
        """
        members = list(model.models) if isinstance(model, ModelList) else [model]
        for member in members:
            if not isinstance(member, ExactGP) or getattr(member, "_is_ensemble", False):
                raise self._refusal(
                    f"The {self.label} uses the closed form of an exact Gaussian process, "
                    f"but the surrogate's model holds a {type(member).__name__}, which is "
                    "not one exact Gaussian process.",
                    "use a surrogate whose model is an exact GP, such as 'single_task_gp_v1'",
                )
        return members

    def _leaveEachOut(self, model: Any) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """The engine's closed form for one exact GP.

        Args:
            model: The exact GP, fitted and in evaluation mode, with `m` outputs and `n`
                training points.

        Returns:
            Four double-precision matrices of shape `(n, m)` on the CPU: the training targets
            and the held-out predictive means and standard deviations, noise included, in the
            units of the outcomes, and the standardized residuals, taken in the space of the
            model.

        Raises:
            SurrogateModelError: if a number is not finite.
        """
        options: dict[str, Any] = {"observation_noise": True}
        # BoTorch 0.18 gave `efficient_loo_cv` an `untransform` argument, True by default.
        # 0.17 has none and always answers in the model's own space, which is wanted here.
        if "untransform" in inspect.signature(efficient_loo_cv).parameters:
            options["untransform"] = False
        with torch.no_grad():
            held_out = efficient_loo_cv(model, **options)
            posterior: Any = held_out.posterior
            targets = held_out.observed_Y  # shape (n, 1, m): one point in each of n folds
            residuals = (targets - posterior.mean) / posterior.variance.sqrt()
            transform = getattr(model, "outcome_transform", None)
            if transform is not None:
                posterior = transform.untransform_posterior(posterior)
                targets = transform.untransform(targets.squeeze(1))[0].unsqueeze(1)
            parts = (targets, posterior.mean, posterior.variance.sqrt(), residuals)
        tables = [part.squeeze(1).to(dtype=torch.float64, device="cpu") for part in parts]
        if not all(bool(torch.isfinite(table).all()) for table in tables):
            raise self._refusal(
                f"The {self.label} got a held-out prediction that is not finite (nan or an "
                "infinity) from the surrogate's model.",
                "check the fit of the surrogate: a covariance matrix that is close to "
                "singular is a usual cause",
            )
        targets, means, stds, residuals = tables
        return targets, means, stds, residuals

    def _requireOneRowPerTrial(
        self, tables: Sequence[tuple[Tensor, ...]], n_trials: int
    ) -> None:
        """Checks that the model has one training point for each completed trial. (Its number
        of outputs is that of the outcomes already: `Surrogate` checks it when it is bound.)

        Args:
            tables: What `_leaveEachOut` gave for each member of the model.
            n_trials: The number of completed trials.

        Raises:
            SurrogateModelError: if the numbers do not agree.
        """
        rows = sorted({table[0].shape[0] for table in tables})
        if rows != [n_trials]:
            raise self._refusal(
                f"The {self.label} expected a model with {n_trials} training points, one "
                f"for each completed trial of the study, but it has "
                f"{', '.join(str(count) for count in rows)}.",
                "give the surrogate that was fitted to the completed trials of this history",
            )

    def _observedValues(self, trials: Sequence[Trial], names: Sequence[str]) -> Tensor:
        """What the trials observed, as a matrix.

        Args:
            trials: The completed trials.
            names: The outcomes of the surrogate.

        Returns:
            A double-precision matrix of shape `(trials, outcomes)`.

        Raises:
            SurrogateModelError: if a trial has no value for an outcome of the surrogate.
        """
        rows = []
        for trial in trials:
            observation = trial.observation
            assert observation is not None  # a completed trial always holds its observation
            missing = [name for name in names if name not in observation.values]
            if missing:
                raise self._refusal(
                    f"Trial {trial.id} observed no value for {missing!r}, which the "
                    "surrogate models.",
                    "give the surrogate that was fitted to the completed trials of this "
                    "history",
                )
            rows.append([observation.values[name] for name in names])
        return torch.tensor(rows, dtype=torch.float64)

    def _requireTheSameData(
        self,
        trials: Sequence[Trial],
        names: Sequence[str],
        observed: Tensor,
        targets: Tensor,
    ) -> None:
        """Checks that row `i` of the model's training data is the `i`-th completed trial.

        Args:
            trials: The completed trials.
            names: The outcomes of the surrogate.
            observed: What the trials observed, shape `(trials, outcomes)`.
            targets: What the model was trained on, in the same units and shape.

        Raises:
            SurrogateModelError: naming the first trial and outcome that disagree by more than
                `data_match_tolerance` of the largest magnitude of the outcome.
        """
        allowed = self.config.data_match_tolerance * observed.abs().max(dim=0).values
        matches = (targets - observed).abs() <= allowed
        if not bool(matches.all()):
            row, column = (~matches).nonzero()[0].tolist()
            raise self._refusal(
                f"The {self.label} found that training point {row} of the surrogate holds "
                f"{targets[row, column].item()!r} for {names[column]!r}, but trial "
                f"{trials[row].id} observed {observed[row, column].item()!r}: the surrogate "
                "was not fitted to the completed trials of this study, in their order.",
                "give the surrogate that was fitted to this history, or raise "
                "'data_match_tolerance' if only the rounding of an outcome transform "
                "separates the two",
            )

    def _refusal(self, message: str, suggestion: str) -> SurrogateModelError:
        """The error for a surrogate that this analysis cannot diagnose.

        Args:
            message: What is wrong.
            suggestion: How to fix it.

        Returns:
            The error, naming the analysis.
        """
        return SurrogateModelError(
            message, component=self.label, field_path="surrogate", suggestion=suggestion
        )
