"""Unit tests for `fullyBayesianExploreModel` and for the toy fully Bayesian surrogate that the
tests of the active-learning acquisitions are built on (roadmap task P5-10, specification 5.8,
3.6)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from botorch.models import SingleTaskGP
from botorch.utils.transforms import is_fully_bayesian
from toy_fully_bayesian_surrogates import (
    N_HYPERPARAMETER_SAMPLES,
    makeFullyBayesianModel,
    makeFullyBayesianSurrogate,
)
from toy_surrogates import (
    CONSTRAINED,
    OBJECTIVE,
    makeExploreContext,
    makeSurrogateOf,
    makeToyContext,
    makeToySurrogate,
)

import planexs.acquisition
import planexs.goals
import planexs.surrogates  # noqa: F401
from planexs.acquisition.AcquisitionContextError import AcquisitionContextError
from planexs.acquisition.fullyBayesianExploreModel import fullyBayesianExploreModel
from planexs.core.ConfigError import ConfigError

COMPONENT = "acquisition 'toy_v1'"


class TestTheToyFullyBayesianSurrogate:
    """The fixture that the tests of the seven acquisitions stand on."""

    def test_its_model_is_fully_bayesian_with_the_samples_it_was_given(self) -> None:
        model = makeFullyBayesianModel()

        assert is_fully_bayesian(model)
        assert model.num_outputs == 1
        assert model.covar_module.base_kernel.lengthscale.shape[0] == N_HYPERPARAMETER_SAMPLES

    def test_its_posterior_is_a_mixture_over_the_samples(self) -> None:
        model = makeFullyBayesianModel()

        posterior = model.posterior(torch.tensor([[0.2], [0.8]], dtype=torch.double))

        assert posterior.mean.shape == (N_HYPERPARAMETER_SAMPLES, 2, 1)
        assert posterior.mixture_mean.shape == (2, 1)

    def test_the_samples_disagree_with_one_another(self) -> None:
        # The acquisitions measure the disagreement of the committee, so a committee that
        # agrees would make them all zero.
        model = makeFullyBayesianModel()

        posterior = model.posterior(torch.tensor([[0.2], [0.8]], dtype=torch.double))

        assert float(posterior.mean.detach().var(dim=0).max()) > 1e-6

    def test_it_is_built_the_same_every_time(self) -> None:
        first = makeFullyBayesianModel()
        second = makeFullyBayesianModel()
        x = torch.tensor([[0.3], [0.6]], dtype=torch.double)

        assert torch.equal(first.posterior(x).mixture_mean, second.posterior(x).mixture_mean)

    def test_the_stand_ins_are_gone_once_the_model_is_built(self) -> None:
        # The model is used with the real engine code: after it is built, the check for JAX
        # and the constructor of the inputs are the engine's again.
        from botorch.models import fully_bayesian

        makeFullyBayesianModel()

        assert fully_bayesian._check_jax_available.__module__ == fully_bayesian.__name__
        assert fully_bayesian.PyroModel.set_inputs.__module__ == fully_bayesian.__name__

    def test_it_is_a_surrogate_of_the_one_outcome(self) -> None:
        surrogate = makeFullyBayesianSurrogate()

        assert surrogate.outcome_names == (OBJECTIVE,)
        assert is_fully_bayesian(surrogate.model)


class TestTheModelOfAnExploreGoal:
    def test_it_is_the_model_of_the_surrogate_itself(self) -> None:
        surrogate = makeFullyBayesianSurrogate()

        model = fullyBayesianExploreModel(makeExploreContext(surrogate), COMPONENT)

        assert model is surrogate.model

    def test_an_explore_goal_that_names_the_outcome_is_accepted(self) -> None:
        context = makeExploreContext(makeFullyBayesianSurrogate(), [OBJECTIVE])

        assert is_fully_bayesian(fullyBayesianExploreModel(context, COMPONENT))

    def test_a_goal_that_does_not_explore_is_refused(self) -> None:
        context = makeToyContext(
            makeFullyBayesianSurrogate(), {"outcomes": {OBJECTIVE: "maximize"}}
        )

        with pytest.raises(ConfigError, match="explore") as caught:
            fullyBayesianExploreModel(context, COMPONENT)

        assert COMPONENT in str(caught.value)

    def test_an_explore_goal_of_several_outcomes_is_refused_and_says_how_to_fix_it(
        self,
    ) -> None:
        context = makeExploreContext(makeToySurrogate())

        with pytest.raises(ConfigError, match="single outcome") as caught:
            fullyBayesianExploreModel(context, COMPONENT)

        assert caught.value.field_path == "goal.outcomes"
        assert f"['{OBJECTIVE}', '{CONSTRAINED}']" in str(caught.value)
        assert COMPONENT in str(caught.value)
        assert caught.value.suggestion

    def test_a_surrogate_of_several_outcomes_is_refused(self) -> None:
        # The goal names the one outcome, and the surrogate models two.
        context = makeExploreContext(makeToySurrogate(), [OBJECTIVE])

        with pytest.raises(AcquisitionContextError, match="only output") as caught:
            fullyBayesianExploreModel(context, COMPONENT)

        assert caught.value.field_path == "surrogate.outcome_names"
        assert f"[{OBJECTIVE!r}, {CONSTRAINED!r}]" in str(caught.value)

    def test_a_surrogate_of_another_outcome_than_the_explored_one_is_refused(self) -> None:
        surrogate = makeSurrogateOf(
            {OBJECTIVE: lambda x: torch.sin(3.0 * x)},
            problem_outcomes=(OBJECTIVE, CONSTRAINED),
        )
        context = makeExploreContext(surrogate, [CONSTRAINED])

        with pytest.raises(AcquisitionContextError, match="only output") as caught:
            fullyBayesianExploreModel(context, COMPONENT)

        assert caught.value.field_path == "surrogate.outcome_names"
        assert repr(CONSTRAINED) in str(caught.value)
        assert caught.value.suggestion is not None
        assert repr(CONSTRAINED) in caught.value.suggestion

    def test_a_model_that_is_not_fully_bayesian_is_refused_and_says_what_it_is(self) -> None:
        surrogate = makeSurrogateOf({OBJECTIVE: lambda x: torch.sin(3.0 * x)})
        assert isinstance(surrogate.model, SingleTaskGP)

        with pytest.raises(AcquisitionContextError, match="fully Bayesian") as caught:
            fullyBayesianExploreModel(makeExploreContext(surrogate), COMPONENT)

        error: Any = caught.value
        assert error.field_path == "surrogate.model"
        assert "SingleTaskGP" in str(error)
        assert COMPONENT in str(error)
        assert "posterior:gaussian_mixture" in error.suggestion

    def test_the_goal_is_checked_before_the_surrogate(self) -> None:
        # A plain GP and an optimize goal: the goal is what is refused first.
        surrogate = makeSurrogateOf({OBJECTIVE: lambda x: torch.sin(3.0 * x)})
        context = makeToyContext(surrogate, {"outcomes": {OBJECTIVE: "maximize"}})

        with pytest.raises(ConfigError):
            fullyBayesianExploreModel(context, COMPONENT)
