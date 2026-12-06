"""Unit tests for the `loo_cross_validation_v1` analysis (roadmap task P7-07, spec 5.10, FR8).

What is tested: the card's first box, the closed form against explicit refits of a noiseless
toy function on a small dataset, for every shape of model that the exact GP surrogate builds;
the second box, coverage levels as configuration; the definitions of the numbers (what is held
out, the residual, the observation noise, nonlinear outcome transforms); and what is refused.

"Explicit refit" means two things here, tested apart because they are not the same claim.
Conditioning the fitted model on all the points but one, with its hyperparameters held, is what
the closed form computes, and they must agree to rounding. Fitting a new surrogate without the
point, hyperparameters included, is a different model, and agrees only roughly, and only when
one point hardly moves the fit.
"""

from __future__ import annotations

import inspect
import math
import sys
from typing import Any

import pytest
import torch
from level_set_fakes import (
    ProfileModel,
    buildRealSurrogate,
    makeLevelGoal,
    makeProfileSurrogate,
    providerOf,
)
from loo_fakes import (
    FUNCTIONS,
    buildLoo,
    conditionedOnTheOthers,
    evenly,
    fitSurrogate,
    inOutcomeUnits,
    makeHistory,
    makeProblem,
    makeState,
    runLoo,
)
from torch import Tensor

from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.LooCrossValidation import LooCrossValidation
from planexs.analyses.LooCrossValidationResult import LooCrossValidationResult
from planexs.analyses.OutcomeCrossValidation import OutcomeCrossValidation
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.surrogates.PredictionConfig import PredictionConfig
from planexs.surrogates.SurrogateModelError import SurrogateModelError

NAME = "loo_cross_validation_v1"

#: Closed form against conditioning on the other points, hyperparameters held: the relative
#: difference of a mean or a standard deviation, and the difference of a residual. Both are
#: exact computations, so only rounding separates them. The worst measured over the cases
#: below was below 2e-12 in double precision.
HELD_TOLERANCE = 1e-9

#: The same in single precision, where the worst measured was 5e-5.
HELD_TOLERANCE_SINGLE = 1e-3

#: Closed form against a new surrogate fitted without the point, for `sin(2 pi x)` at 20 evenly
#: spaced points: the difference of a mean, as a fraction of the standard deviation of the
#: observations (measured: at most 0.0005), and the relative difference of a standard
#: deviation (measured: at most 0.034). This holds because removing one point of twenty hardly
#: moves the hyperparameters; it does not hold for few points.
REFIT_MEAN_TOLERANCE = 0.002
REFIT_STD_TOLERANCE = 0.10

LOG_CHAIN = [{"type": "log_v1"}, {"type": "standardize_v1"}]

#: One case for each shape of model that `single_task_gp_v1` builds.
SHAPES: dict[str, dict[str, Any]] = {
    "one outcome": {},
    "two outcomes, one batched model": {"outcomes": ("y", "z")},
    "two outcomes, a list of models": {
        "outcomes": ("y", "z"),
        "surrogate": {"kernel": {"type": "rbf_v1"}},
    },
    "known noise": {"noisy": True},
    "known noise, batched": {"outcomes": ("y", "z"), "noisy": True},
    "log transform": {"surrogate": {"outcome_transform": LOG_CHAIN}},
    "log transform, batched": {
        "outcomes": ("y", "z"),
        "surrogate": {"outcome_transform": LOG_CHAIN},
    },
    "no outcome transform": {"surrogate": {"outcome_transform": []}},
}

#: The module of the analysis. The name `planexs.analyses.LooCrossValidation` is the class.
MODULE = sys.modules[LooCrossValidation.__module__]


def noiseFor(n: int) -> list[float]:
    """A known noise standard deviation for each of `n` trials, three sizes in turn."""
    return [0.05 * (i % 3 + 1) for i in range(n)]


def fitted(
    *,
    n: int = 8,
    outcomes: tuple[str, ...] = (),
    noisy: bool = False,
    surrogate: dict[str, Any] | None = None,
    runtime: RuntimeConfig | None = None,
) -> tuple[Any, list[Trial], Any]:
    """A problem, a history of the toy functions and a surrogate fitted to it."""
    problem = makeProblem(*outcomes)
    trials = makeHistory(problem, evenly(n), noise_std=noiseFor(n) if noisy else None)
    built = fitSurrogate(problem, trials, runtime=runtime, **(surrogate or {}))
    return problem, trials, built


def column(record: OutcomeCrossValidation, field: str) -> Tensor:
    """One field of the points of a record, as a double-precision vector."""
    return torch.tensor(
        [getattr(point, field) for point in record.points], dtype=torch.float64
    )


def assertMatchesTheReconditionedModel(
    result: LooCrossValidationResult, surrogate: Any, tolerance: float
) -> None:
    """Every mean, standard deviation and residual against the oracle."""
    members = list(getattr(surrogate.model, "models", [surrogate.model]))
    records = iter(result.outcomes)
    for member in members:
        means, variances = conditionedOnTheOthers(member)
        outcome_means, outcome_stds = inOutcomeUnits(member, means, variances)
        targets = member.train_targets.double()
        targets = targets.reshape(-1, targets.shape[-1]).T
        residuals = (targets - means) / variances.sqrt()
        for output in range(means.shape[1]):
            record = next(records)
            mean_error = (column(record, "mean") - outcome_means[:, output]).abs()
            std_error = (column(record, "std") - outcome_stds[:, output]).abs()
            residual_error = column(record, "standardized_residual") - residuals[:, output]
            assert float((mean_error / outcome_means[:, output].abs()).max()) < tolerance
            assert float((std_error / outcome_stds[:, output]).max()) < tolerance
            assert float(residual_error.abs().max()) < tolerance
    assert next(records, None) is None


class TestTheRegistration:
    def test_it_is_registered_under_its_name(self) -> None:
        entry = analysisRegistry().lookup(NAME)

        assert entry.builder == LooCrossValidation.fromConfig

    def test_it_declares_that_it_needs_a_gaussian_posterior(self) -> None:
        entry = analysisRegistry().lookup(NAME)

        assert entry.needs == {"posterior:gaussian"}
        assert entry.supports == frozenset()


class TestTheClosedFormAgainstExplicitRefits:
    """The first done-when box of the card."""

    @pytest.mark.parametrize("shape", SHAPES.values(), ids=SHAPES.keys())
    def test_it_is_the_model_conditioned_on_the_other_points(
        self, shape: dict[str, Any]
    ) -> None:
        problem, trials, surrogate = fitted(**shape)

        result = runLoo(problem, trials, surrogate)

        assert [record.outcome for record in result.outcomes] == list(surrogate.outcome_names)
        assertMatchesTheReconditionedModel(result, surrogate, HELD_TOLERANCE)

    def test_it_does_in_single_precision_too(self) -> None:
        problem, trials, surrogate = fitted(
            outcomes=("y", "z"), runtime=RuntimeConfig(dtype="float32")
        )
        assert surrogate.model.train_targets.dtype == torch.float32

        result = runLoo(problem, trials, surrogate)

        assertMatchesTheReconditionedModel(result, surrogate, HELD_TOLERANCE_SINGLE)

    def test_it_agrees_with_surrogates_fitted_without_each_point(self) -> None:
        problem = makeProblem()
        xs = [i / 19 for i in range(20)]
        trials = makeHistory(problem, xs, functions={"y": lambda x: math.sin(2 * math.pi * x)})
        result = runLoo(problem, trials, fitSurrogate(problem, trials))
        record = result.forOutcome("y")
        spread = float(column(record, "observed").std())

        for i, point in enumerate(record.points):
            without = fitSurrogate(problem, trials[:i] + trials[i + 1 :])
            refit = without.predict(
                [trials[i].parameters], PredictionConfig(include_observation_noise=True)
            )
            assert abs(point.mean - refit.mean["y"][0]) < REFIT_MEAN_TOLERANCE * spread
            assert point.std == pytest.approx(refit.std["y"][0], rel=REFIT_STD_TOLERANCE)


class TestWhatIsHeldOut:
    def test_each_completed_trial_once_in_the_order_of_the_history(self) -> None:
        problem, trials, surrogate = fitted()

        record = runLoo(problem, trials, surrogate).forOutcome("y")

        assert [point.trial_id for point in record.points] == list(range(8))
        assert [point.observed for point in record.points] == [
            FUNCTIONS["y"](x) for x in evenly(8)
        ]

    def test_a_trial_that_did_not_complete_is_not_held_out(self) -> None:
        problem = makeProblem()
        done = makeHistory(problem, evenly(6))
        parameters = {"x": 0.5}
        others = [
            Trial(id=0, parameters=parameters, state=TrialState.pending),
            Trial(id=1, parameters=parameters, state=TrialState.failed, reason="it broke"),
            Trial(id=2, parameters=parameters, state=TrialState.abandoned),
        ]
        history = [others[0]]
        for position, trial in enumerate(done):
            history.append(
                Trial(
                    id=10 + position,
                    parameters=trial.parameters,
                    state=TrialState.completed,
                    observation=trial.observation,
                )
            )
        history += others[1:]
        surrogate = fitSurrogate(problem, history)

        result = runLoo(problem, history, surrogate)

        assert result.n_observations == 6
        assert [point.trial_id for point in result.outcomes[0].points] == list(range(10, 16))

    def test_replicates_are_held_out_one_at_a_time(self) -> None:
        problem = makeProblem()
        trials = makeHistory(problem, [0.1, 0.4, 0.4, 0.7, 0.9])
        surrogate = fitSurrogate(problem, trials)

        result = runLoo(problem, trials, surrogate)

        points = result.outcomes[0].points
        assert len(points) == 5
        # The other replicate is still seen, so the model is sure of this place.
        assert points[1].std < points[0].std
        assertMatchesTheReconditionedModel(result, surrogate, HELD_TOLERANCE)


class TestTheNumbers:
    def test_the_residual_of_a_standardized_outcome_is_in_its_units(self) -> None:
        problem, trials, surrogate = fitted()

        for point in runLoo(problem, trials, surrogate).outcomes[0].points:
            assert point.standardized_residual == pytest.approx(
                (point.observed - point.mean) / point.std, rel=1e-9
            )

    def test_under_a_logarithm_the_residual_is_taken_where_the_model_is_gaussian(
        self,
    ) -> None:
        problem, trials, surrogate = fitted(surrogate={"outcome_transform": LOG_CHAIN})

        points = runLoo(problem, trials, surrogate).outcomes[0].points

        naive = [(point.observed - point.mean) / point.std for point in points]
        taken = [point.standardized_residual for point in points]
        # The two differ by up to 0.045 here; for a linear transform they are the same.
        assert max(abs(a - b) for a, b in zip(naive, taken, strict=True)) > 0.02
        # The mean is that of a log-normal: positive, and the oracle test fixes its value.
        assert all(point.mean > 0 for point in points)

    def test_the_standard_deviation_includes_the_noise_of_the_observation(self) -> None:
        problem = makeProblem()
        noise = [0.01] * 8
        noise[3] = 0.5
        trials = makeHistory(problem, evenly(8), noise_std=noise)
        surrogate = fitSurrogate(problem, trials)

        result = runLoo(problem, trials, surrogate)

        assert result.space == "response"
        assert result.includes_observation_noise is True
        stds = [point.std for point in result.outcomes[0].points]
        assert stds[3] > 0.5
        assert all(std >= 0.01 for std in stds)

    def test_the_result_says_what_it_was_computed_from(self) -> None:
        problem, trials, surrogate = fitted()

        result = buildLoo(problem).compute(
            makeState(problem, trials, history_version=42), providerOf(surrogate)
        )

        assert result.analysis == NAME
        assert result.history_version == 42
        assert result.n_observations == 8
        assert result.is_low_data is False

    def test_a_low_data_fit_is_flagged(self) -> None:
        problem, trials, surrogate = fitted(n=3)

        result = runLoo(problem, trials, surrogate)

        assert result.is_low_data is True
        assert result.n_observations == 3


class TestTheCoverageLevelsAreConfiguration:
    """Part of the second done-when box of the card."""

    def test_the_default_levels(self) -> None:
        problem, trials, surrogate = fitted()

        result = runLoo(problem, trials, surrogate)

        assert result.coverage_levels == (0.5, 0.9, 0.95)
        assert len(result.outcomes[0].coverage) == 3

    def test_the_configured_levels_are_reported_in_their_order(self) -> None:
        problem, trials, surrogate = fitted(n=20, outcomes=("y", "z"))
        levels = [0.999, 0.1, 0.5]

        result = runLoo(problem, trials, surrogate, coverage_levels=levels)

        assert result.coverage_levels == tuple(levels)
        normal = torch.distributions.Normal(0.0, 1.0)
        for record in result.outcomes:
            magnitudes = column(record, "standardized_residual").abs()
            expected = []
            for level in levels:
                half_width = normal.icdf(torch.tensor((1 + level) / 2, dtype=torch.float64))
                expected.append(int((magnitudes <= half_width).sum()) / 20)
            assert record.coverage == pytest.approx(expected)
            wide, narrow, middle = record.coverage
            assert narrow < middle <= wide


class TestItOnlyReads:
    def test_the_surrogate_is_asked_for_once(self) -> None:
        problem, trials, surrogate = fitted()
        provider = providerOf(surrogate)

        buildLoo(problem).compute(makeState(problem, trials), provider)

        assert provider.calls == 1

    @pytest.mark.parametrize("shape", [{}, {"noisy": True}], ids=["inferred", "known"])
    def test_the_fitted_model_is_left_as_it_was(self, shape: dict[str, Any]) -> None:
        problem, trials, surrogate = fitted(**shape)
        model = surrogate.model
        state = {key: value.clone() for key, value in model.state_dict().items()}
        targets = model.train_targets.clone()
        before = surrogate.predict([{"x": 0.3}])

        runLoo(problem, trials, surrogate)

        assert not model.training
        assert torch.equal(model.train_targets, targets)
        for key, value in model.state_dict().items():
            assert torch.equal(value, state[key]), key
        assert surrogate.predict([{"x": 0.3}]) == before

    def test_it_draws_no_random_number_and_repeats_itself(self) -> None:
        problem, trials, surrogate = fitted()
        torch.manual_seed(1)
        before = torch.get_rng_state()

        first = runLoo(problem, trials, surrogate)
        second = runLoo(problem, trials, surrogate)

        assert torch.equal(torch.get_rng_state(), before)
        assert first == second

    def test_the_goal_is_not_read(self) -> None:
        problem, trials, surrogate = fitted()
        explore = makeState(problem, trials)
        level = type(explore)(
            problem=problem,
            goal=makeLevelGoal("y", 2.0),
            trials=trials,
            history_version=0,
            ask_index=0,
            random_sources=explore.random_sources,
        )
        analysis = buildLoo(problem)

        assert analysis.compute(level, providerOf(surrogate)) == analysis.compute(
            explore, providerOf(surrogate)
        )


class TestAnOlderEngine:
    def test_without_the_untransform_argument_the_result_is_the_same(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # BoTorch 0.17 has `efficient_loo_cv` without `untransform`, and answers in the
        # space of the model. This stands for it on a newer version.
        problem, trials, surrogate = fitted(outcomes=("y", "z"))
        expected = runLoo(problem, trials, surrogate)
        installed = MODULE.efficient_loo_cv
        newer = "untransform" in inspect.signature(installed).parameters
        in_model_space = {"untransform": False} if newer else {}
        calls = []

        def older(model: Any, observation_noise: bool = True) -> Any:
            calls.append(model)
            return installed(model, observation_noise=observation_noise, **in_model_space)

        monkeypatch.setattr(MODULE, "efficient_loo_cv", older)

        assert runLoo(problem, trials, surrogate) == expected
        assert calls == [surrogate.model]


class TestASurrogateThatIsNotAnExactGP:
    def test_a_variational_classifier(self) -> None:
        problem = makeProblem()
        binary = type(problem)(
            search_space=problem.search_space,
            outcomes=[type(problem.outcomes[0])(name="y", type="binary")],
        )
        inputs = torch.tensor(evenly(8), dtype=torch.float64).unsqueeze(-1)
        surrogate = buildRealSurrogate(
            binary, inputs, (inputs > 0.5).double(), "variational_gp_classifier_v1"
        )

        with pytest.raises(SurrogateModelError, match="not one exact Gaussian process"):
            buildLoo(binary).compute(makeState(binary, []), providerOf(surrogate))

    def test_a_model_of_another_kind_is_named(self) -> None:
        problem = makeProblem()
        surrogate = makeProfileSurrogate(problem, ProfileModel(lambda X: X[..., 0]))

        with pytest.raises(SurrogateModelError) as caught:
            buildLoo(problem).compute(makeState(problem, []), providerOf(surrogate))

        assert "ProfileModel" in caught.value.message
        assert "single_task_gp_v1" in str(caught.value)

    @pytest.mark.parametrize(
        "shape", ["one outcome", "two outcomes, a list of models"], ids=["single", "member"]
    )
    def test_an_ensemble_is_refused(self, shape: str, monkeypatch: pytest.MonkeyPatch) -> None:
        # What a fully Bayesian model says of itself: its prediction is a mixture.
        problem, trials, surrogate = fitted(**SHAPES[shape])
        last = list(getattr(surrogate.model, "models", [surrogate.model]))[-1]
        monkeypatch.setattr(last, "_is_ensemble", True, raising=False)

        with pytest.raises(SurrogateModelError, match="not one exact Gaussian process"):
            runLoo(problem, trials, surrogate)

    def test_a_prediction_that_is_not_finite_is_refused(self) -> None:
        problem, trials, surrogate = fitted()
        targets = surrogate.model.train_targets
        surrogate.model.set_train_data(targets=targets * float("nan"), strict=False)

        with pytest.raises(SurrogateModelError, match="not finite"):
            runLoo(problem, trials, surrogate)


class TestASurrogateOfAnotherHistory:
    def test_one_trial_more_in_the_history(self) -> None:
        problem = makeProblem()
        trials = makeHistory(problem, evenly(8))
        surrogate = fitSurrogate(problem, trials[:-1])

        with pytest.raises(SurrogateModelError, match=r"8 training points.*it has 7"):
            runLoo(problem, trials, surrogate)

    def test_every_member_of_a_list_of_models_has_one_point_for_each_trial(self) -> None:
        problem, trials, surrogate = fitted(**SHAPES["two outcomes, a list of models"])
        last = surrogate.model.models[-1]
        last.set_train_data(
            inputs=last.train_inputs[0][:-1], targets=last.train_targets[:-1], strict=False
        )

        with pytest.raises(SurrogateModelError, match=r"8 training points.*it has 7, 8"):
            runLoo(problem, trials, surrogate)

    def test_no_completed_trial_at_all(self) -> None:
        problem, _, surrogate = fitted()

        with pytest.raises(SurrogateModelError, match="0 training points"):
            runLoo(problem, [], surrogate)

    def test_the_same_trials_in_another_order(self) -> None:
        problem, trials, surrogate = fitted()

        with pytest.raises(SurrogateModelError, match="in their order"):
            runLoo(problem, trials[::-1], surrogate)

    def test_one_other_value_is_named(self) -> None:
        problem, _, surrogate = fitted(outcomes=("y", "z"))
        other = makeHistory(
            problem,
            evenly(8),
            functions={**FUNCTIONS, "z": lambda x: FUNCTIONS["z"](x) + (x == evenly(8)[5])},
        )

        with pytest.raises(SurrogateModelError) as caught:
            runLoo(problem, other, surrogate)

        message = caught.value.message
        assert "training point 5" in message
        assert "'z'" in message
        assert "trial 5 observed" in message

    @pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
    def test_the_tolerance_follows_the_size_of_the_outcome(self, scale: float) -> None:
        problem = makeProblem()
        trials = makeHistory(
            problem, evenly(8), functions={"y": lambda x: scale * FUNCTIONS["y"](x)}
        )
        surrogate = fitSurrogate(problem, trials)

        def shifted(by: float) -> list[Trial]:
            return makeHistory(
                problem,
                evenly(8),
                functions={"y": lambda x: scale * FUNCTIONS["y"](x) * (1 + by)},
            )

        runLoo(problem, trials, surrogate)
        runLoo(problem, shifted(1e-7), surrogate)
        with pytest.raises(SurrogateModelError, match="in their order"):
            runLoo(problem, shifted(1e-3), surrogate)

    def test_each_outcome_has_a_tolerance_of_its_own(self) -> None:
        # `z` is a million times larger than `y`, and must not loosen the check of `y`.
        functions = {"y": FUNCTIONS["y"], "z": lambda x: 1e6 * FUNCTIONS["z"](x)}
        problem = makeProblem("y", "z")
        trials = makeHistory(problem, evenly(8), functions=functions)
        surrogate = fitSurrogate(problem, trials)
        other = makeHistory(
            problem,
            evenly(8),
            functions={**functions, "y": lambda x: FUNCTIONS["y"](x) + 0.5},
        )

        with pytest.raises(SurrogateModelError, match="'y'"):
            runLoo(problem, other, surrogate)

    def test_the_tolerance_is_configuration(self) -> None:
        problem, _, surrogate = fitted()
        other = makeHistory(
            problem, evenly(8), functions={"y": lambda x: FUNCTIONS["y"](x) * 1.001}
        )

        result = runLoo(problem, other, surrogate, data_match_tolerance=0.01)

        # What is reported as observed is what the trial observed.
        assert result.outcomes[0].points[0].observed == other[0].observation.values["y"]
        with pytest.raises(SurrogateModelError):
            runLoo(problem, other, surrogate)

    def test_a_tolerance_of_zero_accepts_exact_values_only(self) -> None:
        # With no outcome transform, in double precision, the model holds the observations.
        problem, trials, surrogate = fitted(surrogate={"outcome_transform": []})
        other = makeHistory(
            problem, evenly(8), functions={"y": lambda x: FUNCTIONS["y"](x) * (1 + 1e-12)}
        )

        runLoo(problem, trials, surrogate, data_match_tolerance=0.0)

        with pytest.raises(SurrogateModelError, match="in their order"):
            runLoo(problem, other, surrogate, data_match_tolerance=0.0)

    def test_an_outcome_that_the_trials_did_not_observe(self) -> None:
        _, _, surrogate = fitted(outcomes=("y", "z"))
        only_y = makeProblem("y")
        trials = makeHistory(only_y, evenly(8))

        with pytest.raises(SurrogateModelError, match=r"no value for \['z'\]"):
            runLoo(only_y, trials, surrogate)

    def test_what_the_provider_raises_is_passed_on(self) -> None:
        problem = makeProblem()

        class Refusing:
            def surrogate(self) -> Any:
                raise ModelNotReadyError("too few trials", component="surrogate")

        with pytest.raises(ModelNotReadyError, match="too few trials"):
            buildLoo(problem).compute(makeState(problem, []), Refusing())
