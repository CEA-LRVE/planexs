"""Unit tests for `sampleCandidateParameterizations` (roadmap task P7-04).

The function moved out of `best_posterior_mean_v1`, where it was private, now that a second
analysis draws candidates the same way (the tests of that analysis still cover it through its
own entry, and pass untouched). What is tested: the points are feasible and legal, they come
from the random sources of the state and from nowhere else, the sampling settings reach the
sampler, and the two ways the sampler fails become one error that names the analysis.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from level_set_fakes import (
    makeLevelState,
    makePlane,
    makeProfileSurrogate,
    rising,
)

from planexs import LinearConstraint, NonlinearConstraint
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.sampleCandidateParameterizations import sampleCandidateParameterizations
from planexs.core.ConfigError import ConfigError
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig
from planexs.surrogates.Surrogate import Surrogate

COMPONENT = "analysis 'some_analysis_v1'"
PATH = "analysis.some_analysis_v1"
SUGGESTION = "do the thing that fixes it"


def sample(
    state: AnalysisState,
    surrogate: Surrogate,
    *,
    count: int = 16,
    sampling: FeasibleSamplingConfig | None = None,
    path: str = PATH,
) -> list[dict[str, Any]]:
    """The helper called the way an analysis calls it."""
    return sampleCandidateParameterizations(  # type: ignore[return-value]
        state,
        surrogate,
        count=count,
        sampling=FeasibleSamplingConfig() if sampling is None else sampling,
        component=COMPONENT,
        path=path,
        field_path="n_candidates",
        suggestion=SUGGESTION,
    )


def plane(*constraints: Any) -> tuple[AnalysisState, Surrogate]:
    """A state and a surrogate over the unit square with the given constraints."""
    problem = makePlane(constraints=constraints)
    return makeLevelState(problem), makeProfileSurrogate(problem, rising())


class TestThePoints:
    def test_it_draws_the_number_asked_for(self) -> None:
        state, surrogate = plane()

        assert len(sample(state, surrogate, count=24)) == 24

    def test_every_point_is_legal_for_the_problem(self) -> None:
        state, surrogate = plane()

        for parameters in sample(state, surrogate):
            # It returns nothing and raises for a parameterization that is not legal.
            state.problem.validateParameterization(parameters)
            assert set(parameters) == {"x0", "x1"}
            assert all(0.0 <= value <= 1.0 for value in parameters.values())

    def test_a_point_that_is_not_legal_would_be_noticed_by_that_check(self) -> None:
        # The check above can fail: it refuses a value outside the bounds.
        state, _ = plane()

        with pytest.raises(Exception, match="x0"):
            state.problem.validateParameterization({"x0": 1.5, "x1": 0.5})

    def test_every_point_satisfies_a_linear_and_a_nonlinear_constraint(self) -> None:
        linear = LinearConstraint({"x0": 1.0, "x1": 1.0}, 1.0, "<=")
        nonlinear = NonlinearConstraint("x0 * x1", ">=", 0.05)
        state, surrogate = plane(linear, nonlinear)

        for parameters in sample(state, surrogate, count=24):
            assert parameters["x0"] + parameters["x1"] <= 1.0 + 1e-5
            assert parameters["x0"] * parameters["x1"] >= 0.05 * (1 - 1e-5)

    def test_the_points_are_decoded_onto_natural_values(self) -> None:
        state, surrogate = plane()

        parameters = sample(state, surrogate, count=4)[0]

        assert all(isinstance(value, float) for value in parameters.values())


class TestRandomness:
    def test_the_same_state_gives_the_same_points(self) -> None:
        state, surrogate = plane()
        again, _ = plane()

        assert sample(state, surrogate) == sample(again, surrogate)

    def test_another_seed_gives_other_points(self) -> None:
        problem = makePlane()
        surrogate = makeProfileSurrogate(problem, rising())

        first = sample(makeLevelState(problem, seed=1), surrogate)
        second = sample(makeLevelState(problem, seed=2), surrogate)

        assert first != second

    def test_another_path_gives_another_stream(self) -> None:
        state, surrogate = plane()

        assert sample(state, surrogate, path="analysis.a_v1") != sample(
            state, surrogate, path="analysis.b_v1"
        )

    def test_the_global_random_state_neither_matters_nor_changes(self) -> None:
        state, surrogate = plane()

        torch.manual_seed(0)
        first = sample(state, surrogate)
        torch.manual_seed(999)
        before = torch.get_rng_state()
        second = sample(state, surrogate)

        assert first == second
        assert torch.equal(before, torch.get_rng_state())


class TestTheSamplingSettings:
    def test_they_reach_the_constraints_that_the_sampler_reads_them_from(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[FeasibleSamplingConfig] = []
        from planexs.encoding.EncodedConstraints import EncodedConstraints

        class Recording(EncodedConstraints):
            def __init__(
                self, space: Any, encoder: Any, config: FeasibleSamplingConfig
            ) -> None:
                seen.append(config)
                super().__init__(space, encoder, config)

        monkeypatch.setattr(
            "planexs.analyses.sampleCandidateParameterizations.EncodedConstraints", Recording
        )
        state, surrogate = plane()
        settings = FeasibleSamplingConfig(polytope_burn_in=7, max_rounds=3)

        sample(state, surrogate, sampling=settings)

        assert seen == [settings]


class TestWhenTheSamplerFails:
    """The sampler reports an empty region in two ways: a `RuntimeError` when its rounds find
    nothing, and the engine's `InfeasibilityError` (a `ValueError`) when the linear constraints
    are an empty polytope. Both become the same `ConfigError`, which names the analysis.
    """

    @staticmethod
    def failures() -> list[tuple[str, Callable[[], tuple[AnalysisState, Surrogate]]]]:
        return [
            (
                "rounds find nothing",
                lambda: plane(NonlinearConstraint("x0 * x1", "<=", -1.0)),
            ),
            (
                "empty polytope",
                lambda: plane(LinearConstraint({"x0": 1.0, "x1": 1.0}, -1.0, "<=")),
            ),
        ]

    @pytest.mark.parametrize("index", [0, 1], ids=["rounds-find-nothing", "empty-polytope"])
    def test_it_is_a_config_error_that_names_the_analysis_the_field_and_a_way_out(
        self, index: int
    ) -> None:
        state, surrogate = self.failures()[index][1]()

        with pytest.raises(ConfigError, match="could not draw a candidate point") as caught:
            sample(state, surrogate)

        assert caught.value.component == COMPONENT
        assert caught.value.field_path == "n_candidates"
        assert caught.value.suggestion == SUGGESTION
        assert COMPONENT in str(caught.value)

    @pytest.mark.parametrize("index", [0, 1], ids=["rounds-find-nothing", "empty-polytope"])
    def test_the_error_of_the_sampler_is_kept_as_the_cause(self, index: int) -> None:
        state, surrogate = self.failures()[index][1]()

        with pytest.raises(ConfigError) as caught:
            sample(state, surrogate)

        assert isinstance(caught.value.__cause__, (RuntimeError, ValueError))
