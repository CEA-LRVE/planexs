"""Unit tests for the `log_ei_v1` acquisition builder (roadmap task P5-02, specification 5.8,
FR4).

The acquisition is checked against BoTorch's own `LogExpectedImprovement`, built by hand on the
same model and with an incumbent that the test computes from the data it wrote down, so that
what is tested is what the builder decides (the objective, the direction, the incumbent) and
not the engine's arithmetic.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.acquisition.analytic import LogExpectedImprovement
from botorch.acquisition.objective import ScalarizedPosteriorTransform
from botorch.exceptions.errors import UnsupportedError
from objective_fakes import (
    NOISE_VARIANCE,
    OBSERVED,
    TRAIN_X,
    candidates,
    makeContextOf,
    makeGoalOf,
    makeSurrogateOf,
)
from torch import Tensor

import planexs.acquisition  # noqa: F401  (registers the acquisition)
from planexs.acquisition.AcquisitionContextError import AcquisitionContextError
from planexs.acquisition.acquisitionRegistry import acquisitionRegistry
from planexs.acquisition.LogEIBuilder import LogEIBuilder, _incumbent
from planexs.acquisition.LogEIConfig import LogEIConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.goals.LevelSetGoal import LevelSetGoal
from planexs.goals.LevelSetGoalConfig import LevelSetGoalConfig
from planexs.surrogates.BuiltSurrogate import BuiltSurrogate
from planexs.surrogates.FitStatus import FitStatus
from planexs.surrogates.Surrogate import Surrogate

DOUBLE = torch.float64


def build(
    surrogate: Surrogate, goal: Any, rule: str | None = None, **overrides: Any
) -> LogExpectedImprovement:
    """Builds `log_ei_v1` through the registry, as a study does, for a surrogate and a goal.

    Args:
        surrogate: The surrogate.
        goal: The goal.
        rule: The incumbent rule. `None` leaves it to the default of the schema.
        **overrides: Fields of the build context to replace.
    """
    mapping: dict[str, Any] = {"type": "log_ei_v1"}
    if rule is not None:
        mapping["incumbent"] = rule
    resolved = resolveComponent(acquisitionRegistry(), mapping)
    acquisition = resolved.entry.builder(resolved.config).build(
        makeContextOf(surrogate, goal, **overrides)
    )
    assert isinstance(acquisition, LogExpectedImprovement)
    return acquisition


def trainX() -> Tensor:
    """The training inputs of the surrogates of `makeSurrogateOf`."""
    return torch.tensor(TRAIN_X, dtype=DOUBLE)


def posteriorMean(surrogate: Surrogate) -> Tensor:
    """The posterior mean of the model at its training inputs, `(6, m)`, in the units of the
    outcomes, one batch of one point each so that every point is its own marginal.
    """
    with torch.no_grad():
        mean = surrogate.model.posterior(trainX().unsqueeze(-2)).mean  # type: ignore[attr-defined]
    return mean.reshape(6, -1)


def native(
    surrogate: Surrogate,
    best_f: float,
    weights: list[float] | None = None,
    maximize: bool = True,
) -> LogExpectedImprovement:
    """BoTorch's own function on the same model, as a user of the engine would write it."""
    transform = (
        None
        if weights is None
        else ScalarizedPosteriorTransform(torch.tensor(weights, dtype=DOUBLE))
    )
    return LogExpectedImprovement(
        surrogate.model,
        best_f=torch.tensor(best_f, dtype=DOUBLE),
        posterior_transform=transform,
        maximize=maximize,
    )


class TestWhatItBuilds:
    def test_it_builds_a_native_log_expected_improvement(self) -> None:
        acquisition = build(makeSurrogateOf(("y",)), makeGoalOf({"y": "maximize"}))

        assert isinstance(acquisition, LogExpectedImprovement)
        assert isinstance(acquisition, AcquisitionFunction)

    def test_it_is_built_on_the_native_model_of_the_surrogate(self) -> None:
        surrogate = makeSurrogateOf(("y",))

        acquisition = build(surrogate, makeGoalOf({"y": "maximize"}))

        assert acquisition.model is surrogate.model

    def test_it_always_maximizes_through_a_scalarizing_transform(self) -> None:
        acquisition = build(makeSurrogateOf(("y",)), makeGoalOf({"y": "minimize"}))

        assert acquisition.maximize is True
        assert isinstance(acquisition.posterior_transform, ScalarizedPosteriorTransform)
        assert acquisition.posterior_transform.weights.tolist() == [-1.0]

    def test_it_scores_each_candidate_with_a_finite_number(self) -> None:
        acquisition = build(makeSurrogateOf(("y",)), makeGoalOf({"y": "maximize"}))

        values = acquisition(candidates())

        assert values.shape == (6,)
        assert bool(torch.isfinite(values).all())

    def test_the_builder_of_the_entry_is_the_class_made_from_the_configuration(self) -> None:
        entry = acquisitionRegistry().lookup("log_ei_v1")
        config = LogEIConfig(incumbent="best_posterior_mean")

        builder = entry.builder(config)

        assert isinstance(builder, LogEIBuilder)
        assert builder.config is config

    def test_it_needs_no_reference_set(self) -> None:
        assert LogEIBuilder.needs_reference_points is False
        assert LogEIBuilder(LogEIConfig()).referencePointCount() == 0


class TestTheIncumbentBestObserved:
    def test_a_maximized_outcome_has_its_largest_observed_value_as_incumbent(self) -> None:
        acquisition = build(
            makeSurrogateOf(("y",)), makeGoalOf({"y": "maximize"}), "best_observed"
        )

        assert float(acquisition.best_f) == max(OBSERVED["y"]) == 4.0

    def test_a_minimized_outcome_has_its_smallest_observed_value_as_incumbent_negated(
        self,
    ) -> None:
        # The acquisition maximizes the objective, so a minimized outcome is negated.
        acquisition = build(
            makeSurrogateOf(("y",)), makeGoalOf({"y": "minimize"}), "best_observed"
        )

        assert float(acquisition.best_f) == -min(OBSERVED["y"]) == -1.0

    def test_it_is_the_default_rule(self) -> None:
        surrogate = makeSurrogateOf(("y",))
        goal = makeGoalOf({"y": "maximize"})

        default = build(surrogate, goal)
        explicit = build(surrogate, goal, "best_observed")

        assert float(default.best_f) == float(explicit.best_f)
        assert torch.equal(default(candidates()), explicit(candidates()))

    def test_it_is_in_the_units_of_the_outcome_and_not_those_of_the_model(self) -> None:
        # The model standardizes its outcomes: its own targets are around zero, the incumbent
        # is a value that was observed.
        surrogate = makeSurrogateOf(("y",))
        assert float(surrogate.model.train_targets.max()) < 3.0  # type: ignore[attr-defined]

        acquisition = build(surrogate, makeGoalOf({"y": "maximize"}), "best_observed")

        assert float(acquisition.best_f) == 4.0

    def test_with_several_outcomes_it_is_the_best_of_the_selected_one(self) -> None:
        surrogate = makeSurrogateOf(("y", "c", "t"))

        acquisition = build(surrogate, makeGoalOf({"c": "minimize"}), "best_observed")

        assert float(acquisition.best_f) == -min(OBSERVED["c"]) == -1.0

    def test_with_weights_it_is_the_best_of_the_weighted_sum(self) -> None:
        surrogate = makeSurrogateOf(("y", "c", "t"))
        goal = makeGoalOf({"y": "maximize", "c": "minimize"}, weights={"y": 2.0, "c": 0.5})

        acquisition = build(surrogate, goal, "best_observed")

        expected = max(
            2.0 * y - 0.5 * c for y, c in zip(OBSERVED["y"], OBSERVED["c"], strict=True)
        )
        assert float(acquisition.best_f) == pytest.approx(expected) == pytest.approx(7.5)


class TestTheIncumbentBestPosteriorMean:
    def test_a_maximized_outcome_has_the_largest_posterior_mean_as_incumbent(self) -> None:
        surrogate = makeSurrogateOf(("y",))

        acquisition = build(surrogate, makeGoalOf({"y": "maximize"}), "best_posterior_mean")

        assert float(acquisition.best_f) == pytest.approx(
            float(posteriorMean(surrogate).max())
        )

    def test_a_minimized_outcome_has_the_smallest_posterior_mean_as_incumbent_negated(
        self,
    ) -> None:
        surrogate = makeSurrogateOf(("y",))

        acquisition = build(surrogate, makeGoalOf({"y": "minimize"}), "best_posterior_mean")

        assert float(acquisition.best_f) == pytest.approx(
            -float(posteriorMean(surrogate).min())
        )

    @pytest.mark.parametrize("direction", ["maximize", "minimize"])
    def test_with_noisy_data_it_is_a_less_optimistic_incumbent_than_the_best_observed(
        self, direction: str
    ) -> None:
        # The model smooths the noise away: the best observation is partly a lucky one.
        surrogate = makeSurrogateOf(("y",), noise_variance=NOISE_VARIANCE)
        goal = makeGoalOf({"y": direction})

        observed = build(surrogate, goal, "best_observed")
        denoised = build(surrogate, goal, "best_posterior_mean")

        assert float(denoised.best_f) < float(observed.best_f)

    def test_the_two_rules_differ_in_what_they_score(self) -> None:
        surrogate = makeSurrogateOf(("y",))
        goal = makeGoalOf({"y": "maximize"})

        observed = build(surrogate, goal, "best_observed")
        denoised = build(surrogate, goal, "best_posterior_mean")

        # A lower incumbent is easier to improve on: every candidate scores higher.
        assert bool((denoised(candidates()) > observed(candidates())).all())

    @pytest.mark.filterwarnings("ignore::gpytorch.utils.warnings.NumericalWarning")
    def test_when_the_noise_vanishes_the_two_rules_agree(self) -> None:
        surrogate = makeSurrogateOf(("y",), noise_variance=1e-6)
        goal = makeGoalOf({"y": "maximize"})

        observed = build(surrogate, goal, "best_observed")
        denoised = build(surrogate, goal, "best_posterior_mean")

        assert float(denoised.best_f) == pytest.approx(float(observed.best_f), abs=1e-4)

    def test_it_works_with_an_inferred_noise(self) -> None:
        surrogate = makeSurrogateOf(("y",), noise_variance=None)

        acquisition = build(surrogate, makeGoalOf({"y": "maximize"}), "best_posterior_mean")

        assert float(acquisition.best_f) == pytest.approx(
            float(posteriorMean(surrogate).max())
        )

    def test_with_weights_it_is_the_best_posterior_mean_of_the_weighted_sum(self) -> None:
        surrogate = makeSurrogateOf(("y", "c", "t"))
        goal = makeGoalOf({"y": "maximize", "c": "minimize"}, weights={"y": 2.0, "c": 0.5})

        acquisition = build(surrogate, goal, "best_posterior_mean")

        mean = posteriorMean(surrogate)
        expected = float((2.0 * mean[:, 0] - 0.5 * mean[:, 1]).max())
        assert float(acquisition.best_f) == pytest.approx(expected)

    def test_with_several_outcomes_it_is_the_best_of_the_selected_one(self) -> None:
        surrogate = makeSurrogateOf(("y", "c", "t"))

        acquisition = build(surrogate, makeGoalOf({"t": "maximize"}), "best_posterior_mean")

        assert float(acquisition.best_f) == pytest.approx(
            float(posteriorMean(surrogate)[:, 2].max())
        )


class TestTheDirection:
    def test_a_maximized_outcome_favours_a_candidate_near_its_best_observation(self) -> None:
        acquisition = build(makeSurrogateOf(("y",)), makeGoalOf({"y": "maximize"}))
        near_best, near_worst = [0.9, 0.8], [0.1, 0.2]  # observed y of 4.0 and of 1.0

        values = acquisition(torch.tensor([near_best, near_worst], dtype=DOUBLE).unsqueeze(-2))

        assert values[0] > values[1]

    def test_a_minimized_outcome_favours_a_candidate_near_its_worst_observation(self) -> None:
        acquisition = build(makeSurrogateOf(("y",)), makeGoalOf({"y": "minimize"}))
        near_best, near_worst = [0.9, 0.8], [0.1, 0.2]  # observed y of 4.0 and of 1.0

        values = acquisition(torch.tensor([near_best, near_worst], dtype=DOUBLE).unsqueeze(-2))

        assert values[1] > values[0]  # the small observed value is the good one

    def test_a_maximized_outcome_matches_the_native_function_that_maximizes(self) -> None:
        surrogate = makeSurrogateOf(("y",))

        ours = build(surrogate, makeGoalOf({"y": "maximize"}), "best_observed")
        reference = native(surrogate, best_f=max(OBSERVED["y"]), maximize=True)

        assert torch.allclose(ours(candidates()), reference(candidates()), atol=1e-12)

    def test_a_minimized_outcome_matches_the_native_function_that_minimizes(self) -> None:
        surrogate = makeSurrogateOf(("y",))

        ours = build(surrogate, makeGoalOf({"y": "minimize"}), "best_observed")
        reference = native(surrogate, best_f=min(OBSERVED["y"]), maximize=False)

        assert torch.allclose(ours(candidates()), reference(candidates()), atol=1e-12)

    def test_the_two_directions_score_the_candidates_differently(self) -> None:
        surrogate = makeSurrogateOf(("y",))

        up = build(surrogate, makeGoalOf({"y": "maximize"}))(candidates())
        down = build(surrogate, makeGoalOf({"y": "minimize"}))(candidates())

        assert not torch.allclose(up, down)


class TestSelectingTheObjectiveOfSeveralOutcomes:
    def test_it_matches_the_native_function_with_a_transform_that_selects_the_outcome(
        self,
    ) -> None:
        surrogate = makeSurrogateOf(("y", "c", "t"))

        ours = build(surrogate, makeGoalOf({"c": "minimize"}), "best_observed")
        reference = native(surrogate, best_f=-min(OBSERVED["c"]), weights=[0.0, -1.0, 0.0])

        assert torch.allclose(ours(candidates()), reference(candidates()), atol=1e-12)

    def test_it_matches_the_function_of_a_model_that_has_only_the_selected_outcome(
        self,
    ) -> None:
        # The outputs of the model are independent given the hyperparameters, which an unfitted
        # model sets alike: the selected output of a model of three outcomes is the model of
        # that outcome alone.
        several = makeSurrogateOf(("y", "c", "t"))
        alone = makeSurrogateOf(("c",))

        ours = build(several, makeGoalOf({"c": "minimize"}))
        reference = build(alone, makeGoalOf({"c": "minimize"}))

        assert torch.allclose(ours(candidates()), reference(candidates()), atol=1e-9)

    def test_the_outcomes_that_are_not_selected_do_not_change_the_score(self) -> None:
        small = makeSurrogateOf(("y", "c"))
        large = makeSurrogateOf(("y", "c", "t"))
        goal = makeGoalOf({"y": "maximize"})

        assert torch.allclose(
            build(small, goal)(candidates()), build(large, goal)(candidates()), atol=1e-9
        )

    def test_weights_match_the_native_function_with_the_weighted_transform(self) -> None:
        surrogate = makeSurrogateOf(("y", "c", "t"))
        goal = makeGoalOf({"y": "maximize", "c": "minimize"}, weights={"y": 2.0, "c": 0.5})

        ours = build(surrogate, goal, "best_observed")
        reference = native(surrogate, best_f=7.5, weights=[2.0, -0.5, 0.0])

        assert torch.allclose(ours(candidates()), reference(candidates()), atol=1e-12)


class TestPendingPoints:
    """An analytic acquisition cannot take the pending points into account (BoTorch refuses
    `X_pending` for it), so the entry does not declare `pending:supported` and the builder
    ignores them: the policy, which reads the tags, is the one that says so.
    """

    PENDING = torch.tensor([[0.3, 0.3], [0.6, 0.2]], dtype=DOUBLE)

    def test_pending_points_do_not_change_the_acquisition(self) -> None:
        surrogate = makeSurrogateOf(("y",))
        goal = makeGoalOf({"y": "maximize"})

        without = build(surrogate, goal)
        with_pending = build(surrogate, goal, pending_points=self.PENDING)

        assert float(with_pending.best_f) == float(without.best_f)
        assert torch.equal(with_pending(candidates()), without(candidates()))

    def test_the_engine_refuses_pending_points_for_this_function(self) -> None:
        # This is why the entry does not declare `pending:supported`, and why the builder must
        # not hand the pending points to the function: the engine would raise.
        acquisition = build(makeSurrogateOf(("y",)), makeGoalOf({"y": "maximize"}))

        with pytest.raises(UnsupportedError):
            acquisition.set_X_pending(self.PENDING)

    def test_building_with_pending_points_does_not_raise_what_the_engine_would(self) -> None:
        build(
            makeSurrogateOf(("y",)), makeGoalOf({"y": "maximize"}), pending_points=self.PENDING
        )


class TestWhatItDoesNotUseOfTheContext:
    def test_a_reference_set_is_ignored(self) -> None:
        surrogate = makeSurrogateOf(("y",))
        goal = makeGoalOf({"y": "maximize"})
        reference = torch.tensor([[0.2, 0.2], [0.8, 0.8]], dtype=DOUBLE)

        plain = build(surrogate, goal)
        with_reference = build(surrogate, goal, reference_points=reference)

        assert torch.equal(plain(candidates()), with_reference(candidates()))

    def test_it_draws_no_random_number(self) -> None:
        surrogate = makeSurrogateOf(("y",))
        context = makeContextOf(surrogate, makeGoalOf({"y": "maximize"}))
        before = context.generator.get_state()

        LogEIBuilder(LogEIConfig()).build(context)

        assert torch.equal(context.generator.get_state(), before)

    def test_it_is_deterministic(self) -> None:
        surrogate = makeSurrogateOf(("y", "c"))
        goal = makeGoalOf({"y": "maximize"})

        first = build(surrogate, goal, "best_posterior_mean")
        second = build(surrogate, goal, "best_posterior_mean")

        assert float(first.best_f) == float(second.best_f)
        assert torch.equal(first(candidates()), second(candidates()))

    def test_it_does_not_change_the_model_or_the_goal(self) -> None:
        surrogate = makeSurrogateOf(("y",))
        goal = makeGoalOf({"y": "maximize"})
        targets = surrogate.model.train_targets.clone()  # type: ignore[attr-defined]
        config = goal.config.model_copy(deep=True)

        build(surrogate, goal, "best_posterior_mean")

        assert torch.equal(surrogate.model.train_targets, targets)  # type: ignore[attr-defined]
        assert goal.config == config


class TestDifferentiability:
    """The entry declares `acquisition:differentiable`: an optimizer that follows gradients
    must be able to climb it (specification 10.6: a declared tag is a promise).
    """

    @pytest.mark.parametrize("direction", ["maximize", "minimize"])
    def test_the_gradient_in_the_candidate_is_finite_and_not_zero(
        self, direction: str
    ) -> None:
        acquisition = build(makeSurrogateOf(("y",)), makeGoalOf({"y": direction}))
        points = candidates().clone().requires_grad_(True)

        acquisition(points).sum().backward()

        assert points.grad is not None
        assert bool(torch.isfinite(points.grad).all())
        assert bool((points.grad != 0).any())

    def test_the_gradient_survives_where_the_improvement_is_almost_impossible(self) -> None:
        # Far below the incumbent the plain expected improvement is a flat zero; the logarithm
        # keeps a value and a slope there.
        surrogate = makeSurrogateOf(("y",))
        acquisition = build(surrogate, makeGoalOf({"y": "maximize"}), "best_observed")
        poor = torch.tensor([[[0.1, 0.2]]], dtype=DOUBLE, requires_grad=True)

        value = acquisition(poor)
        value.sum().backward()

        assert bool(torch.isfinite(value).all())
        assert poor.grad is not None
        assert float(poor.grad.abs().sum()) > 0.0

    def test_the_acquisition_is_a_q_equal_one_function(self) -> None:
        acquisition = build(makeSurrogateOf(("y",)), makeGoalOf({"y": "maximize"}))
        pairs = torch.rand(3, 2, 2, dtype=DOUBLE)  # three batches of q = 2 points

        with pytest.raises((AssertionError, ValueError, RuntimeError)):
            acquisition(pairs)


class TestPrecision:
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_the_incumbent_and_the_scores_have_the_precision_of_the_runtime(
        self, dtype: str
    ) -> None:
        runtime = RuntimeConfig(dtype=dtype)  # type: ignore[arg-type]
        surrogate = makeSurrogateOf(("y",), runtime=runtime)
        expected = getattr(torch, dtype)

        for rule in ("best_observed", "best_posterior_mean"):
            acquisition = build(
                surrogate, makeGoalOf({"y": "maximize"}), rule, runtime=runtime
            )
            values = acquisition(candidates(expected))

            assert acquisition.best_f.dtype == expected
            assert values.dtype == expected
            assert bool(torch.isfinite(values).all())


class TestTheRuleDispatch:
    def test_a_rule_that_the_schema_does_not_allow_is_a_defect_and_is_not_guessed(
        self,
    ) -> None:
        # The schema only lets the two rules through, so this cannot happen from a
        # configuration: it guards a rule that is added to the schema and not to the builder.
        surrogate = makeSurrogateOf(("y",))
        transform = ScalarizedPosteriorTransform(torch.tensor([1.0], dtype=DOUBLE))

        with pytest.raises(AssertionError):
            _incumbent("best_guess", surrogate.model, transform)  # type: ignore[arg-type]


class TestWhatIsRefused:
    def test_a_goal_that_is_not_an_optimize_goal_is_refused(self) -> None:
        goal = LevelSetGoal(LevelSetGoalConfig(outcome="y", level=2.0))

        with pytest.raises(ConfigError, match="not an optimize goal") as caught:
            build(makeSurrogateOf(("y",)), goal)

        assert caught.value.field_path == "goal"
        assert caught.value.component == "acquisition 'log_ei_v1'"

    def test_a_pareto_goal_is_refused(self) -> None:
        goal = makeGoalOf({"y": "maximize", "c": "minimize"})

        with pytest.raises(ConfigError, match="Pareto") as caught:
            build(makeSurrogateOf(("y", "c")), goal)

        assert caught.value.field_path == "goal.weights"
        assert caught.value.component == "acquisition 'log_ei_v1'"

    def test_an_outcome_the_surrogate_does_not_model_is_refused(self) -> None:
        with pytest.raises(AcquisitionContextError, match="does not model") as caught:
            build(makeSurrogateOf(("y",)), makeGoalOf({"c": "maximize"}))

        assert caught.value.field_path == "goal.outcomes.c"

    def test_a_model_that_holds_no_training_inputs_is_refused(self) -> None:
        surrogate = surrogateAround(SimpleNamespace(num_outputs=1))

        with pytest.raises(AcquisitionContextError, match="no training inputs") as caught:
            build(surrogate, makeGoalOf({"y": "maximize"}))

        assert caught.value.field_path == "surrogate.model"

    def test_the_best_observed_value_needs_the_training_targets(self) -> None:
        # The points are there and the values are not: the incumbent cannot be read.
        model = SimpleNamespace(num_outputs=1, train_inputs=(trainX(),))
        surrogate = surrogateAround(model)

        with pytest.raises(AcquisitionContextError, match="no training targets") as caught:
            build(surrogate, makeGoalOf({"y": "maximize"}), "best_observed")

        assert caught.value.field_path == "surrogate.model"

    def test_an_incumbent_that_is_not_finite_is_refused_with_the_rule_that_chose_it(
        self,
    ) -> None:
        def posterior(points: Tensor, posterior_transform: Any = None) -> Any:
            return SimpleNamespace(mean=torch.full((points.shape[0], 1, 1), float("inf")))

        model = SimpleNamespace(
            num_outputs=1,
            train_inputs=(trainX(),),
            train_targets=torch.tensor(OBSERVED["y"], dtype=DOUBLE),
            posterior=posterior,
        )
        surrogate = surrogateAround(model)

        with pytest.raises(AcquisitionContextError, match="best_posterior_mean") as caught:
            build(surrogate, makeGoalOf({"y": "maximize"}), "best_posterior_mean")

        assert caught.value.field_path == "incumbent"
        assert caught.value.component == "acquisition 'log_ei_v1'"


def surrogateAround(model: Any) -> Surrogate:
    """A surrogate whose native model is `model`, which only has to answer `num_outputs`: a
    `Surrogate` never imports a model class, so a fake binds like a real one.
    """
    real = makeSurrogateOf(("y",))
    return Surrogate(
        BuiltSurrogate(model=model, status=FitStatus(n_observations=6, is_low_data=False)),
        problem=real.problem,
        encoder=real.encoder,
        runtime=RuntimeConfig(),
        outcome_names=("y",),
    )
