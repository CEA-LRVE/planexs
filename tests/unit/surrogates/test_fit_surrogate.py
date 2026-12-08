"""Unit tests for `fitSurrogate` (roadmap task P6-04, specification 5.6, 3.3).

The function does the whole job that the pieces of the surrogates layer divide between them: it
looks the builder up in the registry by the `type` of the configuration, turns the completed
trials into the tensors of a build context, has the builder fit the model, and binds the result
to the problem. It is tested on the real exact GP and the real classifier, whose answers are
known in closed form, and on a recording fake registered in the test, which shows that the
builder is chosen by name and handed what it should be.

The one number that is asserted was measured: the exact GP fitted to `x ** 2` at seven evenly
spaced points is off by 0.0084 at worst at five points in between, and 0.02 is about 2.4 times
that.
"""

from __future__ import annotations

import logging
from typing import Any, Literal

import pytest
import torch
from pydantic import Field

import planexs.surrogates  # noqa: F401
from planexs import Real, SearchSpace
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.KindTable import KindTable
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.core.RegistryError import RegistryError
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Observation import Observation
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.encoding.torch_runtime import torchGenerator
from planexs.surrogates.AbstractSurrogateBuilder import AbstractSurrogateBuilder
from planexs.surrogates.BuiltSurrogate import BuiltSurrogate
from planexs.surrogates.FitStatus import FitStatus
from planexs.surrogates.fitSurrogate import fitSurrogate
from planexs.surrogates.NoisePolicyConfig import NoisePolicyConfig
from planexs.surrogates.registerSurrogate import registerSurrogate
from planexs.surrogates.SingleTaskGPConfig import SingleTaskGPConfig
from planexs.surrogates.Surrogate import Surrogate
from planexs.surrogates.SurrogateBuildContext import SurrogateBuildContext
from planexs.surrogates.SurrogateContextError import SurrogateContextError
from planexs.surrogates.surrogateRegistry import surrogateRegistry
from planexs.surrogates.VariationalGPClassifierConfig import VariationalGPClassifierConfig

#: How far the exact GP may be from `x ** 2` between its seven training points. Measured:
#: 0.0084 at worst over five points; 0.02 is about 2.4 times.
GP_ERROR = 0.02

RUNTIME = RuntimeConfig()
LOGGER = "planexs.surrogates.trialsToTensors"


def lineProblem(
    outcome: str = "y", kind: Literal["continuous", "binary"] = "continuous"
) -> Problem:
    """One real `x` in `[0, 1]` and one outcome."""
    return Problem(
        search_space=SearchSpace([Real("x", 0.0, 1.0)]),
        outcomes=[Outcome(name=outcome, type=kind)],
    )


def trialAt(
    trial_id: int,
    x: float,
    state: TrialState = TrialState.completed,
    value: float | None = None,
    noise: float | None = None,
    outcome: str = "y",
) -> Trial:
    """A trial at `x`: completed with `value` (`x ** 2` by default), or in another state."""
    if state is TrialState.completed:
        observed = x * x if value is None else value
        noise_std = {} if noise is None else {outcome: noise}
        return Trial(
            id=trial_id,
            parameters={"x": x},
            state=state,
            observation=Observation(values={outcome: observed}, noise_std=noise_std),
        )
    if state is TrialState.failed:
        return Trial(id=trial_id, parameters={"x": x}, state=state, reason="it broke")
    return Trial(id=trial_id, parameters={"x": x}, state=state)


def squares(count: int = 7) -> list[Trial]:
    """`count` completed trials of `x ** 2` at evenly spaced points of `[0, 1]`."""
    return [trialAt(i, i / (count - 1)) for i in range(count)]


def fit(
    config: ComponentConfig,
    trials: list[Trial],
    problem: Problem | None = None,
    seed: int = 3,
    runtime: RuntimeConfig = RUNTIME,
) -> Surrogate:
    """Fits `config` to `trials` the way the composed policy does."""
    bound = problem or lineProblem()
    return fitSurrogate(
        config,
        problem=bound,
        encoder=SearchSpaceEncoder(bound.search_space, runtime),
        trials=trials,
        runtime=runtime,
        generator=torchGenerator(seed, runtime),
    )


class TestTheSurrogateItReturns:
    def test_it_is_a_surrogate_bound_to_the_problem_and_the_encoder_it_was_given(self) -> None:
        problem = lineProblem()
        encoder = SearchSpaceEncoder(problem.search_space, RUNTIME)

        surrogate = fitSurrogate(
            SingleTaskGPConfig(),
            problem=problem,
            encoder=encoder,
            trials=squares(),
            runtime=RUNTIME,
            generator=torchGenerator(3, RUNTIME),
        )

        assert isinstance(surrogate, Surrogate)
        assert surrogate.problem is problem
        assert surrogate.encoder is encoder

    def test_it_models_every_outcome_of_the_problem_in_its_order(self) -> None:
        problem = Problem(
            search_space=SearchSpace([Real("x", 0.0, 1.0)]),
            outcomes=[
                Outcome(name="b", type="continuous"),
                Outcome(name="a", type="continuous"),
            ],
        )
        trials = [
            Trial(
                id=i,
                parameters={"x": i / 6},
                state=TrialState.completed,
                observation=Observation(values={"a": 1.0 + i, "b": 10.0 * i}),
            )
            for i in range(7)
        ]

        surrogate = fit(SingleTaskGPConfig(), trials, problem)

        assert list(surrogate.outcome_names) == ["b", "a"]

    def test_it_is_fitted_to_the_observations_and_recovers_the_function(self) -> None:
        surrogate = fit(SingleTaskGPConfig(), squares())

        between = [0.05, 0.25, 0.5, 0.75, 0.95]
        predicted = surrogate.predict([{"x": x} for x in between]).mean["y"]

        assert max(abs(m - x * x) for m, x in zip(predicted, between, strict=True)) < GP_ERROR

    def test_the_status_says_how_many_observations_it_was_fitted_on(self) -> None:
        assert fit(SingleTaskGPConfig(), squares(7)).status.n_observations == 7

    def test_the_fit_is_reproducible_from_the_seed_of_the_generator(self) -> None:
        points = [{"x": 0.1}, {"x": 0.6}]

        first = fit(SingleTaskGPConfig(), squares(), seed=3).predict(points).mean["y"]
        again = fit(SingleTaskGPConfig(), squares(), seed=3).predict(points).mean["y"]

        assert list(first) == list(again)


class TestOnlyCompletedTrialsAreFitted:
    def test_pending_failed_and_abandoned_trials_are_left_out(self) -> None:
        trials = [
            *squares(5),
            trialAt(50, 0.12, TrialState.pending),
            trialAt(51, 0.34, TrialState.failed),
            trialAt(52, 0.56, TrialState.abandoned),
        ]

        surrogate = fit(SingleTaskGPConfig(), trials)

        assert surrogate.status.n_observations == 5

    def test_the_order_of_the_history_does_not_change_which_trials_count(self) -> None:
        trials = [trialAt(50, 0.12, TrialState.pending), *squares(5)]

        assert fit(SingleTaskGPConfig(), trials).status.n_observations == 5


class TestAHistoryThatIsTooShort:
    def test_fewer_completed_trials_than_the_surrogate_needs_is_model_not_ready(self) -> None:
        config = SingleTaskGPConfig(min_observations=3)

        with pytest.raises(ModelNotReadyError):
            fit(config, squares(2))

    def test_trials_that_are_not_completed_do_not_make_up_the_difference(self) -> None:
        config = SingleTaskGPConfig(min_observations=3)
        trials = [
            *squares(2),
            trialAt(50, 0.4, TrialState.pending),
            trialAt(51, 0.6, TrialState.failed),
        ]

        with pytest.raises(ModelNotReadyError):
            fit(config, trials)

    def test_an_empty_history_is_model_not_ready_too(self) -> None:
        with pytest.raises(ModelNotReadyError):
            fit(SingleTaskGPConfig(), [])

    def test_enough_trials_fit(self) -> None:
        config = SingleTaskGPConfig(min_observations=3)

        assert fit(config, squares(3)).status.n_observations == 3


class TestTheNoisePolicyIsReadFromTheConfiguration:
    """Partial noise information: some observations give a standard deviation, some do not."""

    def partial(self) -> list[Trial]:
        return [trialAt(i, i / 6, noise=0.05 if i % 2 else None) for i in range(7)]

    def test_the_default_policy_ignores_the_noise_and_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            surrogate = fit(SingleTaskGPConfig(), self.partial())

        assert surrogate.status.n_observations == 7
        assert any(r.levelno == logging.WARNING for r in caplog.records)

    def test_the_policy_of_the_configuration_is_the_one_that_acts(self) -> None:
        config = SingleTaskGPConfig(noise_policy=NoisePolicyConfig(partial="error"))

        with pytest.raises(SurrogateContextError):
            fit(config, self.partial())

    def test_full_noise_information_is_used_and_is_not_a_partial_case(self) -> None:
        trials = [trialAt(i, i / 6, noise=0.05) for i in range(7)]
        config = SingleTaskGPConfig(noise_policy=NoisePolicyConfig(partial="error"))

        assert fit(config, trials).status.n_observations == 7


class TestASurrogateWithNoNoisePolicy:
    """The classifier of a binary outcome has no `noise_policy`: the default applies."""

    def labelled(self) -> list[Trial]:
        return [
            trialAt(i, i / 11, value=1.0 if i / 11 > 0.5 else 0.0, outcome="phase")
            for i in range(12)
        ]

    def test_it_is_fitted_and_has_a_link(self) -> None:
        problem = lineProblem("phase", "binary")

        surrogate = fit(VariationalGPClassifierConfig(), self.labelled(), problem)

        assert isinstance(surrogate, Surrogate)
        assert surrogate.link is not None
        assert surrogate.status.n_observations == 12

    def test_the_classifier_is_the_one_that_the_configuration_names(self) -> None:
        problem = lineProblem("phase", "binary")

        surrogate = fit(VariationalGPClassifierConfig(), self.labelled(), problem)

        low = surrogate.predict([{"x": 0.05}]).mean["phase"][0]
        high = surrogate.predict([{"x": 0.95}]).mean["phase"][0]
        assert low < high  # the latent function rises across the boundary at 0.5


# --------------------------------------------------------------------------------------------
# The builder is chosen by the registry, by name
# --------------------------------------------------------------------------------------------

SEEN: list[SurrogateBuildContext] = []


def defineRecordingSurrogate(name: str = "recording_v1", *, noise_field: bool = False) -> None:
    """Registers a surrogate that records the context it is built with, in the kind that is
    current. Call it inside a test that uses `isolatedSurrogateKind`.
    """
    SEEN.clear()
    fields: dict[str, Any] = {
        "type": (
            Literal[name],
            Field(default=name, description=f"The registered name, {name}."),
        )
    }
    if noise_field:
        fields["noise_policy"] = (
            NoisePolicyConfig,
            Field(default_factory=NoisePolicyConfig, description="The noise policy."),
        )
    from pydantic import create_model

    schema: type[ComponentConfig] = create_model(  # type: ignore[call-overload]
        "RecordingConfig", __base__=ComponentConfig, **fields
    )

    @registerSurrogate(name, config=schema, description="Records its context, for tests.")
    class Recording(AbstractSurrogateBuilder[Any]):
        def build(self, context: SurrogateBuildContext) -> BuiltSurrogate:
            SEEN.append(context)
            model = torch.nn.Module()
            model.num_outputs = len(context.outcome_names)  # type: ignore[assignment]
            return BuiltSurrogate(
                model=model,  # type: ignore[arg-type]
                status=FitStatus(n_observations=context.n_observations, is_low_data=False),
            )


class TestTheBuilderIsChosenByName:
    def test_the_registered_builder_of_the_type_is_the_one_that_runs(
        self, isolatedSurrogateKind: KindTable
    ) -> None:
        defineRecordingSurrogate()
        config = surrogateRegistry().lookup("recording_v1").config_schema()

        surrogate = fit(config, squares(4))

        assert len(SEEN) == 1
        assert surrogate.status.n_observations == 4

    def test_the_builder_is_given_the_problem_the_encoder_the_runtime_and_the_generator(
        self, isolatedSurrogateKind: KindTable
    ) -> None:
        defineRecordingSurrogate()
        config = surrogateRegistry().lookup("recording_v1").config_schema()
        problem = lineProblem()
        encoder = SearchSpaceEncoder(problem.search_space, RUNTIME)
        generator = torchGenerator(11, RUNTIME)

        fitSurrogate(
            config,
            problem=problem,
            encoder=encoder,
            trials=squares(4),
            runtime=RUNTIME,
            generator=generator,
        )

        (context,) = SEEN
        assert context.problem is problem
        assert context.encoder is encoder
        assert context.runtime is RUNTIME
        assert context.generator is generator

    def test_the_inputs_are_the_encoded_completed_trials_in_order(
        self, isolatedSurrogateKind: KindTable
    ) -> None:
        defineRecordingSurrogate()
        config = surrogateRegistry().lookup("recording_v1").config_schema()
        trials = [trialAt(0, 0.2), trialAt(1, 0.9, TrialState.failed), trialAt(2, 0.6)]

        fit(config, trials)

        (context,) = SEEN
        assert context.train_inputs.flatten().tolist() == pytest.approx([0.2, 0.6])
        assert context.train_outcomes.flatten().tolist() == pytest.approx([0.04, 0.36])

    def test_the_tensors_follow_the_precision_of_the_runtime(
        self, isolatedSurrogateKind: KindTable
    ) -> None:
        defineRecordingSurrogate()
        config = surrogateRegistry().lookup("recording_v1").config_schema()
        runtime = RuntimeConfig(dtype="float32")

        fit(config, squares(4), runtime=runtime)

        (context,) = SEEN
        assert context.train_inputs.dtype == torch.float32
        assert context.train_outcomes.dtype == torch.float32

    def test_a_configuration_with_no_noise_policy_gets_the_default_one(
        self, isolatedSurrogateKind: KindTable, caplog: pytest.LogCaptureFixture
    ) -> None:
        defineRecordingSurrogate()
        config = surrogateRegistry().lookup("recording_v1").config_schema()
        trials = [trialAt(i, i / 6, noise=0.05 if i % 2 else None) for i in range(7)]

        with caplog.at_level(logging.WARNING, logger=LOGGER):
            fit(config, trials)  # the default policy warns and goes on: it does not raise

        assert len(SEEN) == 1

    def test_a_configuration_that_has_a_noise_policy_has_it_read(
        self, isolatedSurrogateKind: KindTable
    ) -> None:
        defineRecordingSurrogate(noise_field=True)
        entry = surrogateRegistry().lookup("recording_v1")
        config = entry.config_schema(noise_policy=NoisePolicyConfig(partial="error"))
        trials = [trialAt(i, i / 6, noise=0.05 if i % 2 else None) for i in range(7)]

        with pytest.raises(SurrogateContextError):
            fit(config, trials)

        assert SEEN == []  # it failed before the builder was reached

    def test_a_name_that_is_not_registered_is_an_error_that_lists_those_that_are(self) -> None:
        class GhostConfig(ComponentConfig):
            type: Literal["ghost_v1"] = Field(default="ghost_v1", description="The name.")

        with pytest.raises(RegistryError, match="ghost_v1"):
            fit(GhostConfig(), squares())
