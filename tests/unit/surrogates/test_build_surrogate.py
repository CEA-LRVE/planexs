"""Unit tests for `buildSurrogate` (roadmap task P6-14, specification 5.6, FR22).

`buildSurrogate` fits a surrogate from a problem, a configuration and a list of observed
trials, with no study. It is tested on the real exact GP and the real classifier, whose
answers are known in closed form, and on the inputs it must refuse before any fit.

The numbers that are asserted were measured: the exact GP fitted to `x ** 2` at seven evenly
spaced points is off by 0.0084 at worst at five points in between (the same figure as the
`fitSurrogate` tests, which this function must agree with), and 0.02 is about 2.4 times that.
The classifier is fitted to 60 labels of a disc; its test is on the side of 0.5 and is
described where it is made.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import textwrap
from typing import Any, Literal

import pytest
import torch

import planexs.surrogates  # noqa: F401
from planexs import Real, SearchSpace
from planexs.core.ConfigError import ConfigError
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Observation import Observation
from planexs.domain.Outcome import Outcome
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.ParameterizationError import ParameterizationError
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.study.Study import Study
from planexs.surrogates.buildSurrogate import buildSurrogate
from planexs.surrogates.BuildSurrogateConfig import BuildSurrogateConfig
from planexs.surrogates.BuiltSurrogate import BuiltSurrogate
from planexs.surrogates.fitSurrogate import fitSurrogate
from planexs.surrogates.PredictionConfig import PredictionConfig
from planexs.surrogates.SingleTaskGPConfig import SingleTaskGPConfig
from planexs.surrogates.Surrogate import Surrogate
from planexs.surrogates.SurrogateContextError import SurrogateContextError

#: How far the exact GP may be from `x ** 2` between its seven training points. Measured:
#: 0.0084 at worst over five points; 0.02 is about 2.4 times.
GP_ERROR = 0.02

LOGGER = "planexs.surrogates.buildSurrogate"
GP = {"type": "single_task_gp_v1"}


def lineProblem(kind: Literal["continuous", "binary"] = "continuous") -> Problem:
    """One real `x` in `[0, 1]` and one outcome `y`."""
    return Problem(
        search_space=SearchSpace([Real("x", 0.0, 1.0)]),
        outcomes=[Outcome(name="y", type=kind)],
    )


def trialAt(trial_id: int, x: float, state: TrialState = TrialState.completed) -> Trial:
    """A trial at `x`: completed with the value `x ** 2`, or in another state."""
    if state is TrialState.completed:
        return Trial(
            id=trial_id,
            parameters={"x": x},
            state=state,
            observation=Observation(values={"y": x * x}),
        )
    if state is TrialState.failed:
        return Trial(id=trial_id, parameters={"x": x}, state=state, reason="it broke")
    return Trial(id=trial_id, parameters={"x": x}, state=state)


def squares(count: int = 7) -> list[Trial]:
    """`count` completed trials of `x ** 2` at evenly spaced points of `[0, 1]`."""
    return [trialAt(i, i / max(count - 1, 1)) for i in range(count)]


def meanAt(surrogate: Surrogate, xs: list[float]) -> list[float]:
    """The predicted mean of `y` at the given values of `x`."""
    return list(surrogate.predict([{"x": x} for x in xs]).mean["y"])


class TestTheSurrogateItBuilds:
    def test_it_predicts_on_a_toy_dataset_with_no_study(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A study that was created anywhere in this call would fail the test.
        def forbidden(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("buildSurrogate must not create a Study")

        monkeypatch.setattr(Study, "__init__", forbidden)

        surrogate = buildSurrogate(lineProblem(), GP, squares(), {"seed": 3})

        probes = [0.1, 0.25, 0.4, 0.6, 0.9]
        means = meanAt(surrogate, probes)
        for x, mean in zip(probes, means, strict=True):
            assert mean == pytest.approx(x * x, abs=GP_ERROR)

    def test_the_surrogates_layer_does_not_import_the_study(self) -> None:
        # In a fresh interpreter, so that what other tests imported does not count.
        script = textwrap.dedent(
            """
            import sys
            from planexs import Real, SearchSpace
            from planexs.domain.Outcome import Outcome
            from planexs.domain.Problem import Problem
            from planexs.domain.Observation import Observation
            from planexs.domain.Trial import Trial
            from planexs.domain.TrialState import TrialState
            from planexs.surrogates.buildSurrogate import buildSurrogate

            problem = Problem(
                search_space=SearchSpace([Real("x", 0.0, 1.0)]),
                outcomes=[Outcome(name="y", type="continuous")],
            )
            trials = [
                Trial(id=i, parameters={"x": i / 3}, state=TrialState.completed,
                      observation=Observation(values={"y": i / 3}))
                for i in range(4)
            ]
            buildSurrogate(problem, {"type": "single_task_gp_v1"}, trials, {"seed": 1})
            print("planexs.study" in sys.modules)
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True
        )
        assert result.stdout.strip().splitlines()[-1] == "False"

    def test_it_is_a_surrogate_bound_to_the_problem_with_a_native_model(self) -> None:
        problem = lineProblem()

        surrogate = buildSurrogate(problem, GP, squares(), {"seed": 3})

        assert isinstance(surrogate, Surrogate)
        assert surrogate.problem is problem
        assert surrogate.outcome_names == ("y",)
        assert surrogate.status.n_observations == 7
        assert surrogate.model.num_outputs == 1

    def test_it_agrees_with_fitSurrogate_on_the_same_stream(self) -> None:
        # `buildSurrogate` derives its stream from the seed as `RngTree` does, ask 0, path
        # `surrogate`. The same fit through `fitSurrogate` on that stream is the same model.
        from planexs.core.RngTree import RngTree
        from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
        from planexs.encoding.torch_runtime import torchGenerator

        problem = lineProblem()
        runtime = RuntimeConfig()
        direct = fitSurrogate(
            SingleTaskGPConfig(),
            problem=problem,
            encoder=SearchSpaceEncoder(problem.search_space, runtime),
            trials=squares(),
            runtime=runtime,
            generator=torchGenerator(RngTree(5).seed(0, "surrogate"), runtime),
        )

        built = buildSurrogate(problem, GP, squares(), {"seed": 5})

        probes = [0.05, 0.3, 0.55, 0.8]
        assert meanAt(built, probes) == meanAt(direct, probes)

    def test_the_same_seed_data_and_configuration_give_the_same_surrogate(self) -> None:
        first = buildSurrogate(lineProblem(), GP, squares(), {"seed": 11})
        second = buildSurrogate(lineProblem(), GP, squares(), {"seed": 11})

        probes = [0.05, 0.3, 0.55, 0.8]
        assert meanAt(first, probes) == meanAt(second, probes)

    def test_a_mapping_and_a_configuration_object_are_the_same_configuration(self) -> None:
        as_mapping = buildSurrogate(lineProblem(), GP, squares(), {"seed": 2})
        as_object = buildSurrogate(lineProblem(), SingleTaskGPConfig(), squares(), {"seed": 2})

        probes = [0.2, 0.7]
        assert meanAt(as_mapping, probes) == meanAt(as_object, probes)

    def test_options_as_an_object_and_as_a_mapping_are_the_same(self) -> None:
        as_mapping = buildSurrogate(lineProblem(), GP, squares(), {"seed": 4})
        as_object = buildSurrogate(lineProblem(), GP, squares(), BuildSurrogateConfig(seed=4))

        assert meanAt(as_mapping, [0.35]) == meanAt(as_object, [0.35])

    def test_it_leaves_global_random_state_alone(self) -> None:
        before = torch.get_rng_state()

        buildSurrogate(lineProblem(), GP, squares(), {"seed": 3})

        assert torch.equal(torch.get_rng_state(), before)

    @pytest.mark.filterwarnings("ignore:The model inputs are of type torch.float32")
    @pytest.mark.filterwarnings("ignore:.*scipy_minimize.* terminated")
    def test_a_runtime_setting_reaches_the_model(self) -> None:
        surrogate = buildSurrogate(
            lineProblem(), GP, squares(), {"seed": 3, "runtime": {"dtype": "float32"}}
        )

        assert surrogate.model.train_inputs[0].dtype == torch.float32


class TestWhichTrialsAreFitted:
    def test_only_completed_trials_are_fitted(self) -> None:
        mixed = [
            *squares(),
            trialAt(7, 0.5, TrialState.pending),
            trialAt(8, 0.6, TrialState.failed),
            trialAt(9, 0.7, TrialState.abandoned),
        ]

        surrogate = buildSurrogate(lineProblem(), GP, mixed, {"seed": 3})
        reference = buildSurrogate(lineProblem(), GP, squares(), {"seed": 3})

        assert surrogate.status.n_observations == 7
        assert meanAt(surrogate, [0.45]) == meanAt(reference, [0.45])

    def test_the_trials_of_a_tuple_are_accepted_as_a_list_is(self) -> None:
        surrogate = buildSurrogate(lineProblem(), GP, tuple(squares()), {"seed": 3})

        assert surrogate.status.n_observations == 7

    def test_too_few_completed_trials_is_a_model_not_ready_error(self) -> None:
        with pytest.raises(ModelNotReadyError, match="at least 2"):
            buildSurrogate(lineProblem(), GP, squares(1), {"seed": 3})

    def test_no_trial_at_all_is_a_model_not_ready_error(self) -> None:
        with pytest.raises(ModelNotReadyError):
            buildSurrogate(lineProblem(), GP, [], {"seed": 3})

    def test_only_trials_that_are_not_completed_is_a_model_not_ready_error(self) -> None:
        trials = [trialAt(0, 0.1, TrialState.failed), trialAt(1, 0.2, TrialState.pending)]

        with pytest.raises(ModelNotReadyError):
            buildSurrogate(lineProblem(), GP, trials, {"seed": 3})


class TestWhatItRefusesBeforeFitting:
    def test_a_point_outside_the_search_space_is_reported_with_its_trial(self) -> None:
        trials = [*squares(), trialAt(7, 1.5)]

        with pytest.raises(SurrogateContextError) as caught:
            buildSurrogate(lineProblem(), GP, trials, {"seed": 3})

        assert "Trial 7" in str(caught.value)
        assert caught.value.field_path == "parameters"

    def test_a_point_that_is_not_completed_is_not_checked(self) -> None:
        # A failed trial at an illegal point is not part of the data, so it is not judged.
        trials = [*squares(), trialAt(7, 1.5, TrialState.failed)]

        surrogate = buildSurrogate(lineProblem(), GP, trials, {"seed": 3})

        assert surrogate.status.n_observations == 7

    def test_a_trial_with_no_value_for_an_outcome_is_refused(self) -> None:
        problem = Problem(
            search_space=SearchSpace([Real("x", 0.0, 1.0)]),
            outcomes=[
                Outcome(name="y", type="continuous"),
                Outcome(name="z", type="continuous"),
            ],
        )

        with pytest.raises(SurrogateContextError, match=r"no value for the outcome"):
            buildSurrogate(problem, GP, squares(), {"seed": 3})

    def test_an_unknown_surrogate_type_lists_the_registered_names(self) -> None:
        with pytest.raises(ConfigError) as caught:
            buildSurrogate(lineProblem(), {"type": "no_such_gp_v1"}, squares())

        assert "single_task_gp_v1" in str(caught.value)

    def test_a_bad_field_of_the_configuration_carries_its_path(self) -> None:
        with pytest.raises(ConfigError) as caught:
            buildSurrogate(lineProblem(), {**GP, "min_observations": 0}, squares())

        assert caught.value.field_path == "min_observations"

    def test_a_bad_field_of_the_options_carries_its_path(self) -> None:
        with pytest.raises(ConfigError) as caught:
            buildSurrogate(lineProblem(), GP, squares(), {"runtime": {"dtype": "float16"}})

        assert caught.value.field_path == "runtime.dtype"

    def test_an_unknown_option_is_refused(self) -> None:
        with pytest.raises(ConfigError):
            buildSurrogate(lineProblem(), GP, squares(), {"sead": 3})

    def test_options_of_the_wrong_type_are_refused(self) -> None:
        with pytest.raises(ConfigError) as caught:
            buildSurrogate(lineProblem(), GP, squares(), 3)  # type: ignore[arg-type]

        assert caught.value.field_path == "options"

    def test_a_problem_that_is_not_a_problem_is_refused(self) -> None:
        with pytest.raises(ConfigError) as caught:
            buildSurrogate({"x": 1}, GP, squares())  # type: ignore[arg-type]

        assert caught.value.field_path == "problem"

    @pytest.mark.parametrize(
        "trials", ["abc", trialAt(0, 0.5), [trialAt(0, 0.5), {"x": 1}], None]
    )
    def test_observations_that_are_not_a_sequence_of_trials_are_refused(
        self, trials: Any
    ) -> None:
        with pytest.raises(ConfigError) as caught:
            buildSurrogate(lineProblem(), GP, trials)

        assert caught.value.field_path == "trials"


class TestTheSeed:
    def test_with_no_seed_the_entropy_is_logged_and_rebuilds_the_fit(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger=LOGGER):
            unseeded = buildSurrogate(lineProblem(), GP, squares())

        record = next(r for r in caplog.records if r.name == LOGGER)
        entropy = int(record.args[0])  # type: ignore[index, arg-type]
        rebuilt = buildSurrogate(lineProblem(), GP, squares(), {"seed": entropy})
        probes = [0.15, 0.5, 0.85]
        assert meanAt(unseeded, probes) == meanAt(rebuilt, probes)

    def test_with_a_seed_nothing_is_logged_about_entropy(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger=LOGGER):
            buildSurrogate(lineProblem(), GP, squares(), {"seed": 3})

        assert [r for r in caplog.records if r.name == LOGGER] == []


class TestAnotherSurrogateByName:
    def test_the_classifier_of_a_binary_outcome_is_built_the_same_way(self) -> None:
        # Sixty labels of the half-line `x > 0.5`; the classifier must put a point well inside
        # each side on the right side of 0.5 and say that it describes the response space.
        problem = lineProblem("binary")
        trials = [
            Trial(
                id=i,
                parameters={"x": (i + 0.5) / 60},
                state=TrialState.completed,
                observation=Observation.create(problem.outcomes, {"y": (i + 0.5) / 60 > 0.5}),
            )
            for i in range(60)
        ]

        surrogate = buildSurrogate(
            problem, {"type": "variational_gp_classifier_v1"}, trials, {"seed": 3}
        )

        probabilities = surrogate.predict(
            [{"x": 0.1}, {"x": 0.9}], PredictionConfig(through_link=True)
        )
        assert probabilities.space == "response"
        assert probabilities.mean["y"][0] < 0.5 < probabilities.mean["y"][1]
        assert surrogate.link is not None


def labelledLine(count: int = 60) -> tuple[Problem, list[Trial]]:
    """`count` labels of the half-line `x > 0.5` at evenly spaced points, and their problem."""
    problem = lineProblem("binary")
    trials = [
        Trial(
            id=i,
            parameters={"x": (i + 0.5) / count},
            state=TrialState.completed,
            observation=Observation.create(problem.outcomes, {"y": (i + 0.5) / count > 0.5}),
        )
        for i in range(count)
    ]
    return problem, trials


CLASSIFIER = {"type": "variational_gp_classifier_v1"}
CLASSIFIER_PROBES = [{"x": 0.3}, {"x": 0.52}]


class TestTheSeedDecidesAFitThatDrawsRandomNumbers:
    """The exact GP's fit does not depend on the seed (measured: the same mean to the last
    bit for three seeds), so the seed is tested where it matters: the classifier's variational
    fit starts from a draw (measured: seeds 1 and 2 differ by 0.005 in the latent mean at
    0.3)."""

    def latent(self, seed: int | None) -> list[float]:
        problem, trials = labelledLine()
        options = {} if seed is None else {"seed": seed}
        surrogate = buildSurrogate(problem, CLASSIFIER, trials, options)
        return list(surrogate.predict(CLASSIFIER_PROBES).mean["y"])

    def test_the_same_seed_gives_the_same_surrogate_to_the_last_bit(self) -> None:
        assert self.latent(1) == self.latent(1)

    def test_another_seed_gives_another_surrogate(self) -> None:
        assert self.latent(1) != self.latent(2)

    def test_the_logged_entropy_rebuilds_an_unseeded_fit_exactly(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger=LOGGER):
            unseeded = self.latent(None)

        record = next(r for r in caplog.records if r.name == LOGGER)
        assert self.latent(int(record.args[0])) == unseeded  # type: ignore[index, arg-type]

    def test_it_draws_from_the_stream_that_a_study_derives_for_the_path_surrogate(
        self,
    ) -> None:
        from planexs.core.RngTree import RngTree
        from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
        from planexs.encoding.torch_runtime import torchGenerator
        from planexs.surrogates.VariationalGPClassifierConfig import (
            VariationalGPClassifierConfig,
        )

        problem, trials = labelledLine()
        runtime = RuntimeConfig()
        direct = fitSurrogate(
            VariationalGPClassifierConfig(),
            problem=problem,
            encoder=SearchSpaceEncoder(problem.search_space, runtime),
            trials=trials,
            runtime=runtime,
            generator=torchGenerator(RngTree(1).seed(0, "surrogate"), runtime),
        )

        assert list(direct.predict(CLASSIFIER_PROBES).mean["y"]) == self.latent(1)


OFF_GRID = 0.3 + 3e-5
"""A point 3e-4 steps from the grid `0, 0.1, ..., 1`: refused by the default tolerance of 1e-9
steps, accepted by a tolerance of 1e-3 steps."""


def steppedProblem() -> Problem:
    """One real `x` in `[0, 1]` on a grid of 0.1, and one outcome `y`."""
    return Problem(
        search_space=SearchSpace([Real("x", 0.0, 1.0, step_size=0.1)]),
        outcomes=[Outcome(name="y", type="continuous")],
    )


class TestTheTolerancesTheSurrogateKeeps:
    """The tolerances that check the observations are the ones the surrogate keeps for the
    points it is asked about, so a point that was accepted as an observation can be predicted.
    """

    def surrogate(self, options: dict[str, Any]) -> Surrogate:
        trials = [trialAt(i, i / 10) for i in range(1, 9)] + [trialAt(9, OFF_GRID)]
        return buildSurrogate(steppedProblem(), GP, trials, {"seed": 3, **options})

    def test_with_the_default_tolerances_an_off_grid_observation_is_refused(self) -> None:
        with pytest.raises(SurrogateContextError, match="Trial 9"):
            self.surrogate({})

    def test_a_looser_tolerance_accepts_the_observation_and_the_prediction_at_it(self) -> None:
        surrogate = self.surrogate({"parameterization_check": {"grid_tolerance": 1e-3}})

        mean = surrogate.predict([{"x": OFF_GRID}]).mean["y"][0]

        assert mean == pytest.approx(0.3**2, abs=GP_ERROR)

    def test_a_surrogate_built_with_the_defaults_refuses_that_point_when_asked(self) -> None:
        on_grid = [trialAt(i, i / 10) for i in range(1, 9)]
        surrogate = buildSurrogate(steppedProblem(), GP, on_grid, {"seed": 3})

        with pytest.raises(ParameterizationError, match="grid"):
            surrogate.predict([{"x": OFF_GRID}])

    def test_the_constructor_takes_the_tolerances_and_defaults_to_the_defaults(self) -> None:
        loose = self.surrogate({"parameterization_check": {"grid_tolerance": 1e-3}})
        problem = steppedProblem()
        rebuilt_default = Surrogate(
            BuiltSurrogate(model=loose.model, status=loose.status),
            problem=problem,
            encoder=loose.encoder,
            runtime=RuntimeConfig(),
            outcome_names=loose.outcome_names,
        )
        rebuilt_loose = Surrogate(
            BuiltSurrogate(model=loose.model, status=loose.status),
            problem=problem,
            encoder=loose.encoder,
            runtime=RuntimeConfig(),
            outcome_names=loose.outcome_names,
            parameterization_check=ParameterizationCheckConfig(grid_tolerance=1e-3),
        )

        with pytest.raises(ParameterizationError):
            rebuilt_default.predict([{"x": OFF_GRID}])
        assert rebuilt_loose.predict([{"x": OFF_GRID}]).mean["y"]
