"""Unit tests for the `prediction_grid_v1` analysis (roadmap task P7-06, specification 5.10,
FR7, FR8).

What is tested, in the words of the card: slice shapes; fixed values honoured; defaults used
when none are given; the space flag propagated. Also: the order of the points against an
independent oracle, that every value is worked out from a known function and never read back
from the code under test, points that break a constraint, conditional parameters (and the
midpoint that the encoder would invent for one), every kind of parameter on an axis, several
outcomes, what the result says about the fit, that the configuration is checked before a model
is fitted, the cap on the size, and determinism.
"""

from __future__ import annotations

import math
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch
from best_point_fakes import FunctionModel, makeSurrogate
from prediction_grid_fakes import (
    KINDS,
    ProfileModel,
    axis,
    buildGrid,
    makeConditionalProblem,
    makeCube,
    makeLevelState,
    makeMixedProblem,
    makeProfileSurrogate,
    providerOf,
    runGrid,
)

import planexs.analyses  # noqa: F401
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.PredictionGrid import PredictionGrid
from planexs.analyses.PredictionGridResult import PredictionGridResult
from planexs.core.ConfigError import ConfigError
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.constraints.LinearConstraint import LinearConstraint
from planexs.domain.Problem import Problem
from planexs.surrogates.PredictionConfig import PredictionConfig
from planexs.surrogates.Surrogate import Surrogate

LABEL = "analysis 'prediction_grid_v1'"


def linear(*coefficients: float, std: float = 0.1) -> ProfileModel:
    """A model whose mean is `coefficients[0] * c0 + coefficients[1] * c1 + ...`, in the
    encoded coordinates, so on the cube problems also in the natural values.
    """

    def mean(X: torch.Tensor) -> torch.Tensor:
        return sum(k * X[..., j] for j, k in enumerate(coefficients))  # type: ignore[no-any-return]

    return ProfileModel(mean, std)


def cube(
    *names: str, coefficients: tuple[float, ...], **kwargs: Any
) -> tuple[Problem, Surrogate]:
    """A cube problem and a surrogate over a linear model on it."""
    problem = makeCube(*names, **kwargs)
    return problem, makeProfileSurrogate(problem, linear(*coefficients))


def means(result: PredictionGridResult, outcome: str = "y") -> list[float | None]:
    return list(result.forOutcome(outcome).mean)


class TestRegistration:
    def test_the_entry_holds_the_name_the_schema_and_the_tags(self) -> None:
        entry = analysisRegistry().lookup("prediction_grid_v1")

        assert entry.name == "prediction_grid_v1"
        assert entry.needs == {"posterior:marginal_normal"}
        assert entry.supports == frozenset()

    def test_it_needs_no_goal(self) -> None:
        entry = analysisRegistry().lookup("prediction_grid_v1")

        assert not {tag for tag in entry.needs if tag.startswith(("goal:", "objectives:"))}

    def test_the_description_is_one_line(self) -> None:
        description = analysisRegistry().lookup("prediction_grid_v1").description

        assert description and "\n" not in description

    def test_the_builder_makes_the_analysis_a_study_asks_for(self) -> None:
        analysis = buildGrid(makeCube("a"), axes=[axis("a")], n_axis_points=7)

        assert isinstance(analysis, PredictionGrid)
        assert analysis.config.n_axis_points == 7
        assert analysis.label == LABEL

    def test_importing_the_package_in_a_fresh_interpreter_registers_it(self) -> None:
        program = (
            "import planexs.analyses\n"
            "from planexs.analyses.analysisRegistry import analysisRegistry\n"
            "print('prediction_grid_v1' in analysisRegistry())\n"
        )

        result = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, check=True
        )

        assert result.stdout.strip() == "True"

    def test_the_analysis_can_be_built_without_a_runtime(self) -> None:
        resolved = analysisRegistry().lookup("prediction_grid_v1")

        analysis = PredictionGrid(resolved.config_schema(axes=[axis("a")]))

        assert isinstance(analysis, PredictionGrid)


class TestSliceShapes:
    def test_one_axis_is_a_slice_along_a_line(self) -> None:
        problem, surrogate = cube("a", "b", coefficients=(1.0, 10.0), defaults={"b": 0.0})

        result = runGrid(problem, surrogate, axes=[axis("a", n_points=5)])

        assert result.shape == (5,)
        assert result.n_points == 5
        assert len(result.forOutcome("y").mean) == 5

    def test_two_axes_are_a_slice_through_a_plane(self) -> None:
        problem, surrogate = cube("a", "b", "c", coefficients=(1.0, 10.0), defaults={"c": 0.0})

        result = runGrid(
            problem, surrogate, axes=[axis("a", n_points=3), axis("b", n_points=4)]
        )

        assert result.shape == (3, 4)
        assert result.n_points == 12
        assert len(result.forOutcome("y").std) == 12

    def test_three_axes_are_a_grid_in_three_dimensions(self) -> None:
        problem, surrogate = cube("a", "b", "c", coefficients=(1.0, 10.0, 100.0))

        result = runGrid(
            problem,
            surrogate,
            axes=[axis("a", n_points=2), axis("b", n_points=3), axis("c", n_points=4)],
        )

        assert result.shape == (2, 3, 4)
        assert result.n_points == 24
        assert result.fixed == ()

    def test_an_axis_without_a_count_takes_the_default_resolution(self) -> None:
        problem, surrogate = cube("a", coefficients=(1.0,))

        result = runGrid(problem, surrogate, axes=[axis("a")], n_axis_points=9)

        assert result.shape == (9,)

    def test_the_default_resolution_is_twenty_five_points(self) -> None:
        problem, surrogate = cube("a", coefficients=(1.0,))

        assert runGrid(problem, surrogate, axes=[axis("a")]).shape == (25,)

    def test_the_count_of_an_axis_wins_over_the_default_resolution(self) -> None:
        problem, surrogate = cube("a", "b", coefficients=(1.0,), defaults={"b": 0.0})

        result = runGrid(
            problem, surrogate, axes=[axis("a", n_points=3), axis("b")], n_axis_points=6
        )

        assert result.shape == (3, 6)

    def test_a_choice_takes_all_its_levels(self) -> None:
        problem = makeConditionalProblem()
        surrogate = makeProfileSurrogate(problem, linear(0.0))

        result = runGrid(
            problem, surrogate, axes=[axis("kind")], fixed={"x": 0.5, "extra": 0.5}
        )

        assert result.shape == (3,)
        assert result.axes[0].values == tuple(KINDS)

    def test_given_values_make_the_axis_and_keep_their_order(self) -> None:
        problem, surrogate = cube("a", coefficients=(1.0,))

        result = runGrid(problem, surrogate, axes=[axis("a", values=[0.9, 0.2, 0.4])])

        assert result.axes[0].values == (0.9, 0.2, 0.4)
        assert means(result) == pytest.approx([0.9, 0.2, 0.4])

    def test_the_axes_are_reported_in_the_order_they_were_configured(self) -> None:
        problem, surrogate = cube("a", "b", coefficients=(1.0,))

        result = runGrid(
            problem, surrogate, axes=[axis("b", n_points=2), axis("a", n_points=3)]
        )

        assert [a.parameter for a in result.axes] == ["b", "a"]
        assert result.shape == (2, 3)

    def test_a_single_value_axis_is_a_dimension_of_size_one(self) -> None:
        problem, surrogate = cube("a", "b", coefficients=(1.0, 10.0), defaults={"b": 0.0})

        result = runGrid(
            problem, surrogate, axes=[axis("a", n_points=3), axis("b", values=[0.5])]
        )

        assert result.shape == (3, 1)
        assert means(result) == pytest.approx([5.0, 5.5, 6.0])


class TestEveryValueIsWorkedOutFromTheFunctionNotFromTheCode:
    def test_a_slice_along_a_line_gives_the_function_at_the_points_of_the_line(self) -> None:
        problem, surrogate = cube(
            "a", "b", "c", coefficients=(1.0, 10.0, 100.0), defaults={"b": 0.2, "c": 0.3}
        )

        result = runGrid(problem, surrogate, axes=[axis("a", n_points=5)])

        # a + 10 * 0.2 + 100 * 0.3 at a = 0, 0.25, 0.5, 0.75, 1.
        assert means(result) == pytest.approx([32.0, 32.25, 32.5, 32.75, 33.0])
        assert result.forOutcome("y").std == pytest.approx((0.1,) * 5)

    def test_the_last_axis_varies_fastest(self) -> None:
        problem, surrogate = cube("a", "b", "c", coefficients=(1.0, 10.0), defaults={"c": 0.5})
        a = [0.0, 0.5, 1.0]
        b = [0.0, 1 / 3, 2 / 3, 1.0]

        result = runGrid(problem, surrogate, axes=[axis("a", values=a), axis("b", n_points=4)])

        expected = np.add.outer(a, 10 * np.array(b)).ravel()  # numpy's order: last fastest
        assert means(result) == pytest.approx(expected.tolist())
        assert np.asarray(means(result)).reshape(result.shape)[2, 1] == pytest.approx(
            1.0 + 10 / 3
        )

    def test_the_order_of_the_axes_decides_the_order_of_the_points(self) -> None:
        problem, surrogate = cube("a", "b", coefficients=(1.0, 10.0))
        a, b = [0.0, 1.0], [0.0, 0.25, 0.5]

        first = runGrid(problem, surrogate, axes=[axis("a", values=a), axis("b", values=b)])
        second = runGrid(problem, surrogate, axes=[axis("b", values=b), axis("a", values=a)])

        assert means(first) == pytest.approx(
            np.add.outer(a, 10 * np.array(b)).ravel().tolist()
        )
        assert means(second) == pytest.approx(
            np.add.outer(10 * np.array(b), a).ravel().tolist()
        )

    def test_the_standard_deviation_is_placed_at_its_own_point(self) -> None:
        problem = makeCube("a", "b")
        model = ProfileModel(lambda X: X[..., 0], lambda X: 0.1 + X[..., 1])
        surrogate = makeProfileSurrogate(problem, model)

        result = runGrid(
            problem,
            surrogate,
            axes=[axis("a", values=[0.0, 1.0]), axis("b", values=[0.0, 0.5])],
        )

        assert result.forOutcome("y").std == pytest.approx([0.1, 0.6, 0.1, 0.6])

    def test_the_result_is_what_the_surrogate_predicts_at_the_same_points(self) -> None:
        problem = makeCube("a", "b", "c", defaults={"c": 0.25})
        model = ProfileModel(
            lambda X: torch.sin(3 * X[..., 0]) + X[..., 1] * X[..., 2],
            lambda X: 0.05 + 0.2 * X[..., 0] * X[..., 1],
        )
        surrogate = makeProfileSurrogate(problem, model)
        a, b = [0.1, 0.7, 0.9], [0.0, 0.3]

        result = runGrid(problem, surrogate, axes=[axis("a", values=a), axis("b", values=b)])

        direct = surrogate.predict([{"a": u, "b": v, "c": 0.25} for u in a for v in b])
        assert means(result) == pytest.approx(list(direct.mean["y"]))
        assert list(result.forOutcome("y").std) == pytest.approx(list(direct.std["y"]))


class TestFixedValuesAreHonoured:
    def test_the_value_held_is_the_value_the_surrogate_is_asked_about(self) -> None:
        problem, surrogate = cube("a", "b", coefficients=(1.0, 100.0))

        low = runGrid(problem, surrogate, axes=[axis("a", n_points=2)], fixed={"b": 0.1})
        high = runGrid(problem, surrogate, axes=[axis("a", n_points=2)], fixed={"b": 0.9})

        assert means(low) == pytest.approx([10.0, 11.0])
        assert means(high) == pytest.approx([90.0, 91.0])

    def test_every_fixed_value_is_used(self) -> None:
        problem, surrogate = cube("a", "b", "c", coefficients=(1.0, 10.0, 100.0))

        result = runGrid(
            problem, surrogate, axes=[axis("a", n_points=2)], fixed={"b": 0.5, "c": 0.25}
        )

        assert means(result) == pytest.approx([30.0, 31.0])  # 10 * 0.5 + 100 * 0.25 + a

    def test_the_result_lists_what_was_held_and_that_it_was_configured(self) -> None:
        problem, surrogate = cube("a", "b", "c", coefficients=(1.0, 10.0, 100.0))

        result = runGrid(
            problem, surrogate, axes=[axis("a", n_points=2)], fixed={"c": 0.25, "b": 0.5}
        )

        # In the order of the search space, not of the mapping.
        assert [(f.parameter, f.value, f.source) for f in result.fixed] == [
            ("b", 0.5, "configured"),
            ("c", 0.25, "configured"),
        ]

    def test_a_fixed_value_that_is_not_a_grid_point_of_any_axis_is_still_what_was_asked(
        self,
    ) -> None:
        problem, surrogate = cube("a", "b", coefficients=(1.0, 1.0))

        result = runGrid(
            problem, surrogate, axes=[axis("a", values=[0.0])], fixed={"b": 0.123}
        )

        assert means(result) == pytest.approx([0.123])

    def test_the_model_is_asked_about_the_held_value_at_every_point(self) -> None:
        problem = makeCube("a", "b")
        model = linear(1.0, 1.0)
        surrogate = makeProfileSurrogate(problem, model)

        runGrid(problem, surrogate, axes=[axis("a", n_points=4)], fixed={"b": 0.375})

        asked = torch.cat(model.inputs).reshape(-1, 2)
        assert asked[:, 1].tolist() == [0.375] * 4


class TestDefaultsAreUsedWhenNoneAreGiven:
    def test_a_parameter_that_does_not_vary_is_held_at_its_default(self) -> None:
        problem, surrogate = cube(
            "a", "b", "c", coefficients=(1.0, 10.0, 100.0), defaults={"b": 0.5, "c": 0.25}
        )

        result = runGrid(problem, surrogate, axes=[axis("a", n_points=2)])

        assert means(result) == pytest.approx([30.0, 31.0])

    def test_the_result_says_the_values_are_defaults(self) -> None:
        problem, surrogate = cube(
            "a", "b", "c", coefficients=(1.0,), defaults={"b": 0.5, "c": 0.25}
        )

        result = runGrid(problem, surrogate, axes=[axis("a", n_points=2)])

        assert [(f.parameter, f.value, f.source) for f in result.fixed] == [
            ("b", 0.5, "default"),
            ("c", 0.25, "default"),
        ]

    def test_a_configured_value_wins_over_the_default_for_that_parameter_only(self) -> None:
        problem, surrogate = cube(
            "a", "b", "c", coefficients=(1.0, 10.0, 100.0), defaults={"b": 0.5, "c": 0.25}
        )

        result = runGrid(problem, surrogate, axes=[axis("a", n_points=2)], fixed={"b": 0.0})

        assert means(result) == pytest.approx([25.0, 26.0])
        assert [(f.parameter, f.source) for f in result.fixed] == [
            ("b", "configured"),
            ("c", "default"),
        ]

    def test_a_default_of_zero_is_used_and_is_not_taken_for_no_default(self) -> None:
        problem, surrogate = cube("a", "b", coefficients=(1.0, 10.0), defaults={"b": 0.0})

        result = runGrid(problem, surrogate, axes=[axis("a", n_points=2)])

        assert means(result) == pytest.approx([0.0, 1.0])

    def test_a_parameter_with_no_value_at_all_is_an_error_and_is_not_given_the_midpoint(
        self,
    ) -> None:
        problem, surrogate = cube("a", "b", "c", coefficients=(1.0,), defaults={"b": 0.5})
        model = surrogate.model  # type: ignore[attr-defined]

        with pytest.raises(ConfigError) as caught:
            runGrid(problem, surrogate, axes=[axis("a", n_points=2)])

        assert "['c']" in caught.value.message
        assert caught.value.component == LABEL
        assert caught.value.field_path == "fixed"
        assert model.inputs == []  # nothing was evaluated

    def test_every_parameter_with_no_value_is_in_the_one_error(self) -> None:
        problem, surrogate = cube("a", "b", "c", coefficients=(1.0,))

        with pytest.raises(ConfigError, match=r"\['b', 'c'\]"):
            runGrid(problem, surrogate, axes=[axis("a", n_points=2)])

    def test_every_kind_of_parameter_supplies_its_default(self) -> None:
        problem = makeMixedProblem()
        surrogate = makeProfileSurrogate(problem, ProfileModel(lambda X: X[..., 0]))

        result = runGrid(problem, surrogate, axes=[axis("rate", n_points=3)])

        assert {f.parameter: f.value for f in result.fixed} == {
            "depth": 2,
            "share": 0.5,
            "solver": "adam",
        }


class TestTheSpaceFlagIsPropagated:
    def test_by_default_the_numbers_describe_the_latent_function_with_no_noise(self) -> None:
        problem, surrogate = cube("a", coefficients=(1.0,))

        result = runGrid(problem, surrogate, axes=[axis("a", n_points=3)])

        assert result.space == "latent"
        assert result.includes_observation_noise is False

    def test_observation_noise_is_passed_on_and_said(self) -> None:
        problem, surrogate = cube("a", coefficients=(1.0,))

        result = runGrid(
            problem,
            surrogate,
            axes=[axis("a", n_points=3)],
            prediction={"include_observation_noise": True},
        )

        assert result.includes_observation_noise is True
        assert result.space == "response"

    def test_the_prediction_options_are_those_of_predict(self) -> None:
        # The grid passes `prediction` to `Surrogate.predict` as it is: the same options,
        # asked of the surrogate directly at the same points, give the same numbers and space.
        problem = makeCube("a")
        surrogate = makeProfileSurrogate(problem, linear(1.0), with_link=True)
        values = [0.0, 0.5, 1.0]
        options = PredictionConfig(through_link=True)

        result = runGrid(
            problem,
            surrogate,
            axes=[axis("a", values=values)],
            prediction=options.model_dump(),
        )

        direct = surrogate.predict([{"a": value} for value in values], options)
        assert (result.space, result.includes_observation_noise) == (
            direct.space,
            direct.includes_observation_noise,
        )
        assert means(result) == pytest.approx(list(direct.mean["y"]))
        assert list(result.forOutcome("y").std) == pytest.approx(list(direct.std["y"]))

    def test_a_surrogate_with_a_link_is_read_in_the_latent_space_by_default(self) -> None:
        problem = makeCube("a")
        surrogate = makeProfileSurrogate(problem, linear(1.0), with_link=True)

        result = runGrid(problem, surrogate, axes=[axis("a", values=[0.0, 1.0])])

        assert result.space == "latent"
        assert means(result) == pytest.approx([0.0, 1.0])

    def test_read_through_the_link_the_numbers_are_probabilities_and_the_space_is_response(
        self,
    ) -> None:
        problem = makeCube("a")
        surrogate = makeProfileSurrogate(problem, linear(2.0, std=0.5), with_link=True)
        values = [0.0, 0.25, 0.75]

        result = runGrid(
            problem,
            surrogate,
            axes=[axis("a", values=values)],
            prediction={"through_link": True},
        )

        assert result.space == "response"
        assert result.includes_observation_noise is False
        # The latent mean is 2 a and the latent variance 0.5 ** 2. The predictive probability
        # of a probit link is Phi(m / sqrt(1 + v)), worked out here from the error function.
        expected = [
            0.5 * (1.0 + math.erf(2.0 * a / math.sqrt(1.0 + 0.25) / math.sqrt(2.0)))
            for a in values
        ]
        assert means(result) == pytest.approx(expected)
        assert all(m is not None and 0.0 <= m <= 1.0 for m in means(result))

    def test_reading_through_a_link_that_the_surrogate_does_not_have_is_refused(self) -> None:
        problem, surrogate = cube("a", coefficients=(1.0,))

        with pytest.raises(ConfigError) as caught:
            runGrid(
                problem,
                surrogate,
                axes=[axis("a", n_points=3)],
                prediction={"through_link": True},
            )

        assert caught.value.field_path == "through_link"

    def test_noise_through_a_link_is_refused_by_predict_with_its_own_error(self) -> None:
        problem = makeCube("a")
        surrogate = makeProfileSurrogate(problem, linear(1.0), with_link=True)

        with pytest.raises(ConfigError):
            runGrid(
                problem,
                surrogate,
                axes=[axis("a", n_points=3)],
                prediction={"through_link": True, "include_observation_noise": True},
            )

    def test_the_two_spaces_are_two_results_that_differ(self) -> None:
        problem = makeCube("a")
        surrogate = makeProfileSurrogate(problem, linear(3.0), with_link=True)

        latent = runGrid(problem, surrogate, axes=[axis("a", values=[0.5])])
        response = runGrid(
            problem,
            surrogate,
            axes=[axis("a", values=[0.5])],
            prediction={"through_link": True},
        )

        assert latent != response
        assert (latent.space, response.space) == ("latent", "response")


class TestPointsThatBreakAConstraint:
    def constrained(self) -> tuple[Problem, ProfileModel, Surrogate]:
        problem = makeCube(
            "a", "b", constraints=[LinearConstraint({"a": 1.0, "b": 1.0}, 1.0, "<=")]
        )
        model = linear(1.0, 10.0)
        return problem, model, makeProfileSurrogate(problem, model)

    def test_they_are_not_evaluated_and_say_so(self) -> None:
        problem, _, surrogate = self.constrained()

        result = runGrid(
            problem,
            surrogate,
            axes=[axis("a", values=[0.0, 0.5, 1.0]), axis("b", values=[0.0, 0.5, 1.0])],
        )

        # a + b <= 1 on the points (a, b) in the order a-major.
        assert result.is_feasible == (True, True, True, True, True, False, True, False, False)
        assert result.n_feasible == 6
        assert result.n_points == 9

    def test_their_entries_are_none_and_the_others_are_the_function(self) -> None:
        problem, _, surrogate = self.constrained()

        result = runGrid(
            problem,
            surrogate,
            axes=[axis("a", values=[0.0, 0.5, 1.0]), axis("b", values=[0.0, 0.5, 1.0])],
        )

        assert means(result) == pytest.approx(
            [0.0, 5.0, 10.0, 0.5, 5.5, None, 1.0, None, None]  # type: ignore[list-item]
        )
        assert result.forOutcome("y").std == pytest.approx(
            [0.1] * 5 + [None] + [0.1] + [None] * 2  # type: ignore[list-item]
        )

    def test_the_surrogate_is_asked_only_about_the_points_that_are_legal(self) -> None:
        problem, model, surrogate = self.constrained()

        runGrid(
            problem,
            surrogate,
            axes=[axis("a", values=[0.0, 0.5, 1.0]), axis("b", values=[0.0, 0.5, 1.0])],
        )

        assert len(model.inputs) == 1  # one batched call
        assert model.inputs[0].shape[0] == 6

    def test_a_point_on_the_boundary_of_a_constraint_is_legal(self) -> None:
        problem, _, surrogate = self.constrained()

        result = runGrid(
            problem, surrogate, axes=[axis("a", values=[0.25]), axis("b", values=[0.75])]
        )

        assert result.is_feasible == (True,)

    def test_a_grid_with_no_legal_point_is_an_error_that_gives_the_first_violation(
        self,
    ) -> None:
        problem, model, surrogate = self.constrained()

        with pytest.raises(ConfigError) as caught:
            runGrid(
                problem,
                surrogate,
                axes=[axis("a", values=[0.9, 1.0]), axis("b", values=[0.5, 1.0])],
            )

        assert "No point of the grid of 4 satisfies the constraints" in caught.value.message
        assert "first point fails" in caught.value.message
        assert caught.value.component == LABEL
        assert model.inputs == []

    def test_a_nonlinear_constraint_is_judged_too(self) -> None:
        from planexs.domain.constraints.NonlinearConstraint import NonlinearConstraint

        problem = makeCube("a", "b", constraints=[NonlinearConstraint("a * b", "<=", 0.25)])
        surrogate = makeProfileSurrogate(problem, linear(1.0))

        result = runGrid(
            problem,
            surrogate,
            axes=[axis("a", values=[0.2, 1.0]), axis("b", values=[0.5, 1.0])],
        )

        # a * b: 0.1, 0.2 (both legal), 0.5, 1.0 (both too large).
        assert result.is_feasible == (True, True, False, False)

    def test_a_grid_with_no_constraint_is_all_feasible(self) -> None:
        problem, surrogate = cube("a", coefficients=(1.0,))

        result = runGrid(problem, surrogate, axes=[axis("a", n_points=4)])

        assert result.is_feasible == (True,) * 4
        assert result.n_feasible == result.n_points


class TestConditionalParameters:
    def model(self) -> ProfileModel:
        # Columns: kind is one-hot in 0..2 ('b' is column 1), extra is 3, x is 4.
        return ProfileModel(lambda X: X[..., 4] + 10 * X[..., 1] * X[..., 3])

    def test_the_value_of_a_conditional_parameter_matters_only_where_it_exists(self) -> None:
        problem = makeConditionalProblem()
        surrogate = makeProfileSurrogate(problem, self.model())

        result = runGrid(
            problem, surrogate, axes=[axis("kind")], fixed={"x": 0.3, "extra": 0.4}
        )

        # a and c: x. b: x + 10 * extra.
        assert means(result) == pytest.approx([0.3, 4.3, 0.3])

    def test_a_conditional_axis_is_swept_and_is_ignored_where_it_does_not_exist(self) -> None:
        problem = makeConditionalProblem()
        surrogate = makeProfileSurrogate(problem, self.model())

        result = runGrid(
            problem,
            surrogate,
            axes=[axis("kind", values=["a", "b"]), axis("extra", n_points=3)],
            fixed={"x": 0.3},
        )

        assert result.shape == (2, 3)
        assert result.axes[1].values == pytest.approx((0.0, 0.5, 1.0))
        assert means(result) == pytest.approx([0.3, 0.3, 0.3, 0.3, 5.3, 10.3])

    def test_a_conditional_parameter_with_no_value_is_an_error_where_it_exists(self) -> None:
        problem = makeConditionalProblem()
        model = self.model()
        surrogate = makeProfileSurrogate(problem, model)

        with pytest.raises(ConfigError) as caught:
            runGrid(problem, surrogate, axes=[axis("kind")], fixed={"x": 0.3})

        assert "'extra' exists at the grid point {'kind': 'b'}" in caught.value.message
        assert "midpoint" in caught.value.message
        assert model.inputs == []

    def test_it_is_not_needed_where_it_never_exists(self) -> None:
        problem = makeConditionalProblem()
        surrogate = makeProfileSurrogate(problem, self.model())

        result = runGrid(
            problem, surrogate, axes=[axis("kind", values=["a", "c"])], fixed={"x": 0.3}
        )

        assert means(result) == pytest.approx([0.3, 0.3])
        assert [f.parameter for f in result.fixed] == ["x"]

    def test_the_default_of_a_conditional_parameter_is_used_where_it_exists(self) -> None:
        from planexs import Categorical, Real, SearchSpace
        from planexs.domain.Outcome import Outcome

        problem = Problem(
            search_space=SearchSpace(
                [
                    Categorical("kind", KINDS, dependent_parameters={"b": ["extra"]}),
                    Real("extra", 0.0, 1.0, default=0.2),
                    Real("x", 0.0, 1.0),
                ]
            ),
            outcomes=[Outcome(name="y", type="continuous")],
        )
        surrogate = makeProfileSurrogate(problem, self.model())

        result = runGrid(problem, surrogate, axes=[axis("kind")], fixed={"x": 0.3})

        assert means(result) == pytest.approx([0.3, 2.3, 0.3])
        assert ("extra", "default") in [(f.parameter, f.source) for f in result.fixed]


class TestEveryKindOfParameterOnAnAxis:
    def test_a_log_scaled_range_is_spread_in_the_logarithm(self) -> None:
        problem = makeMixedProblem()
        # Column 0 is the unit coordinate of the log-scaled `rate`.
        surrogate = makeProfileSurrogate(problem, ProfileModel(lambda X: X[..., 0]))

        result = runGrid(problem, surrogate, axes=[axis("rate", n_points=3)])

        assert result.axes[0].values == pytest.approx((0.01, 0.1, 1.0))
        assert means(result) == pytest.approx([0.0, 0.5, 1.0])

    def test_an_integer_range_gives_each_integer_once(self) -> None:
        problem = makeMixedProblem()
        surrogate = makeProfileSurrogate(problem, ProfileModel(lambda X: X[..., 1]))

        result = runGrid(
            problem, surrogate, axes=[axis("depth", n_points=10)], fixed={"rate": 0.1}
        )

        assert result.axes[0].values == (1, 2, 3)
        assert result.shape == (3,)
        assert means(result) == pytest.approx([0.0, 0.5, 1.0])

    def test_a_stepped_range_gives_its_grid(self) -> None:
        problem = makeMixedProblem()
        surrogate = makeProfileSurrogate(problem, ProfileModel(lambda X: X[..., 2]))

        result = runGrid(
            problem, surrogate, axes=[axis("share", n_points=50)], fixed={"rate": 0.1}
        )

        assert result.axes[0].values == pytest.approx([k / 10 for k in range(11)])
        assert means(result) == pytest.approx([k / 10 for k in range(11)])

    def test_a_choice_and_ranges_together(self) -> None:
        problem = makeMixedProblem()
        surrogate = makeProfileSurrogate(problem, ProfileModel(lambda X: X[..., 0]))

        result = runGrid(
            problem,
            surrogate,
            axes=[axis("rate", n_points=3), axis("depth", n_points=10), axis("solver")],
        )

        assert result.shape == (3, 3, 2)
        assert result.axes[2].values == ("adam", "sgd")
        assert result.n_points == 18

    def test_the_points_include_the_single_value_and_the_derived_parameter(self) -> None:
        # The problem accepts only complete points, so the model being asked at all shows
        # that the grid built them.
        problem = makeMixedProblem()
        model = ProfileModel(lambda X: X[..., 0])
        surrogate = makeProfileSurrogate(problem, model)

        result = runGrid(problem, surrogate, axes=[axis("rate", values=[0.1, 0.5])])

        assert result.shape == (2,)
        assert model.inputs[0].shape[0] == 2


class TestSeveralOutcomes:
    def setup_method(self) -> None:
        self.problem = makeCube("a", "b", outcomes=("p", "q"))
        self.model = FunctionModel(
            [lambda X: X[..., 0], lambda X: 2 * X[..., 1]], stds=[0.1, 0.2]
        )
        self.surrogate = makeSurrogate(
            self.model, problem=self.problem, outcome_names=("p", "q")
        )

    def run(self, **fields: Any) -> PredictionGridResult:
        return runGrid(
            self.problem,
            self.surrogate,
            axes=[axis("a", values=[0.0, 1.0])],
            fixed={"b": 0.25},
            **fields,
        )

    def test_every_outcome_the_model_has_is_reported_by_default_in_its_order(self) -> None:
        result = self.run()

        assert [grid.outcome for grid in result.outcomes] == ["p", "q"]
        assert means(result, "p") == pytest.approx([0.0, 1.0])
        assert means(result, "q") == pytest.approx([0.5, 0.5])
        assert result.forOutcome("p").std == pytest.approx((0.1, 0.1))
        assert result.forOutcome("q").std == pytest.approx((0.2, 0.2))

    def test_outcomes_can_be_chosen_and_keep_the_order_asked_for(self) -> None:
        result = self.run(outcomes=["q", "p"])

        assert [grid.outcome for grid in result.outcomes] == ["q", "p"]

    def test_one_outcome_can_be_chosen(self) -> None:
        result = self.run(outcomes=["q"])

        assert [grid.outcome for grid in result.outcomes] == ["q"]
        assert means(result, "q") == pytest.approx([0.5, 0.5])

    def test_the_cost_does_not_depend_on_how_many_are_reported(self) -> None:
        self.run(outcomes=["q"])

        assert len(self.model.calls) == 1

    def test_an_outcome_the_model_does_not_have_is_an_error_that_lists_those_it_has(
        self,
    ) -> None:
        with pytest.raises(ConfigError) as caught:
            self.run(outcomes=["p", "z"])

        assert "['z']" in caught.value.message
        assert "['p', 'q']" in caught.value.message
        assert caught.value.field_path == "outcomes"
        assert caught.value.component == LABEL


class TestWhatItSaysAboutTheFit:
    def test_the_number_of_observations_and_the_low_data_flag_are_carried(self) -> None:
        problem = makeCube("a")
        surrogate = makeProfileSurrogate(
            problem, linear(1.0), n_observations=3, is_low_data=True
        )

        result = runGrid(problem, surrogate, axes=[axis("a", n_points=3)])

        assert result.n_observations == 3
        assert result.is_low_data is True

    def test_a_fit_that_is_not_low_data_is_not_flagged(self) -> None:
        problem = makeCube("a")
        surrogate = makeProfileSurrogate(problem, linear(1.0), n_observations=40)

        result = runGrid(problem, surrogate, axes=[axis("a", n_points=3)])

        assert (result.n_observations, result.is_low_data) == (40, False)

    def test_the_result_names_the_analysis_and_the_history_it_describes(self) -> None:
        problem = makeCube("a")
        surrogate = makeProfileSurrogate(problem, linear(1.0))

        result = buildGrid(problem, axes=[axis("a", n_points=3)]).compute(
            makeLevelState(problem, history_version=9), providerOf(surrogate)
        )

        assert (result.analysis, result.history_version) == ("prediction_grid_v1", 9)


class TestTheConfigurationIsCheckedBeforeAModelIsFitted:
    """Everything that the problem alone can say is said before the surrogate is asked for."""

    def attempt(self, **fields: Any) -> tuple[ConfigError, int]:
        problem = makeCube("a", "b", defaults={"b": 0.5})
        provider = providerOf(makeProfileSurrogate(problem, linear(1.0, 1.0)))
        with pytest.raises(ConfigError) as caught:
            buildGrid(problem, **fields).compute(makeLevelState(problem), provider)
        return caught.value, provider.calls

    def test_an_axis_over_a_parameter_that_does_not_exist(self) -> None:
        error, calls = self.attempt(axes=[axis("a"), axis("zz")])

        assert "'zz' is not in the search space ['a', 'b']" in error.message
        assert error.field_path == "axes[1].parameter"
        assert error.component == LABEL
        assert calls == 0

    def test_a_fixed_value_for_a_parameter_that_does_not_exist(self) -> None:
        error, calls = self.attempt(axes=[axis("a")], fixed={"zz": 0.1})

        assert error.field_path == "fixed.zz"
        assert calls == 0

    def test_an_axis_over_a_computed_parameter(self) -> None:
        problem = makeMixedProblem()
        provider = providerOf(makeProfileSurrogate(problem, ProfileModel(lambda X: X[..., 0])))

        with pytest.raises(ConfigError) as caught:
            buildGrid(problem, axes=[axis("double_rate")]).compute(
                makeLevelState(problem), provider
            )

        assert "is computed from other parameters" in caught.value.message
        assert caught.value.field_path == "axes[0].parameter"
        assert provider.calls == 0

    def test_a_fixed_value_for_a_computed_parameter(self) -> None:
        problem = makeMixedProblem()
        provider = providerOf(makeProfileSurrogate(problem, ProfileModel(lambda X: X[..., 0])))

        with pytest.raises(ConfigError) as caught:
            buildGrid(problem, axes=[axis("rate")], fixed={"double_rate": 0.2}).compute(
                makeLevelState(problem), provider
            )

        assert caught.value.field_path == "fixed.double_rate"
        assert provider.calls == 0

    @pytest.mark.parametrize("bad", [1.5, -0.1])
    def test_an_axis_value_outside_the_bounds(self, bad: float) -> None:
        error, calls = self.attempt(axes=[axis("a", values=[0.2, bad])])

        assert error.field_path == "axes[0].values[1]"
        assert calls == 0

    def test_a_fixed_value_outside_the_bounds(self) -> None:
        error, calls = self.attempt(axes=[axis("a")], fixed={"b": 7.0})

        assert error.field_path == "fixed.b"
        assert calls == 0

    def test_an_axis_value_that_is_not_a_level_of_a_choice(self) -> None:
        problem = makeConditionalProblem()
        provider = providerOf(makeProfileSurrogate(problem, linear(0.0)))

        with pytest.raises(ConfigError) as caught:
            buildGrid(problem, axes=[axis("kind", values=["a", "zebra"])]).compute(
                makeLevelState(problem), provider
            )

        assert caught.value.field_path == "axes[0].values[1]"
        assert provider.calls == 0

    def test_the_message_of_a_bad_value_is_the_one_the_parameter_gives(self) -> None:
        error, _ = self.attempt(axes=[axis("a", values=[2.0])])

        assert error.message
        assert error.suggestion


class TestWhatNeedsTheEncoderIsCheckedOnceTheModelIsGiven:
    def test_a_count_of_points_for_a_choice_is_an_error(self) -> None:
        problem = makeConditionalProblem()
        surrogate = makeProfileSurrogate(problem, linear(0.0))

        with pytest.raises(ConfigError) as caught:
            runGrid(problem, surrogate, axes=[axis("kind", n_points=3)], fixed={"x": 0.1})

        assert caught.value.field_path == "axes[0].n_points"

    def test_an_axis_over_a_parameter_with_a_single_value_is_an_error(self) -> None:
        problem = makeMixedProblem()
        surrogate = makeProfileSurrogate(problem, ProfileModel(lambda X: X[..., 0]))

        with pytest.raises(ConfigError, match="has a single value"):
            runGrid(problem, surrogate, axes=[axis("version", values=[3])])

    def test_a_fixed_value_for_a_parameter_with_a_single_value_is_an_error(self) -> None:
        problem = makeMixedProblem()
        surrogate = makeProfileSurrogate(problem, ProfileModel(lambda X: X[..., 0]))

        with pytest.raises(ConfigError) as caught:
            runGrid(problem, surrogate, axes=[axis("rate")], fixed={"version": 3})

        assert caught.value.field_path == "fixed.version"


class TestTheSizeOfTheGridIsCapped:
    def test_a_grid_larger_than_the_cap_is_an_error_that_gives_its_size(self) -> None:
        problem = makeCube("a", "b")
        model = linear(1.0, 1.0)
        surrogate = makeProfileSurrogate(problem, model)

        with pytest.raises(ConfigError) as caught:
            runGrid(
                problem,
                surrogate,
                axes=[axis("a", n_points=4), axis("b", n_points=4)],
                max_points=10,
            )

        assert "4 x 4 = 16 points, more than the 10" in caught.value.message
        assert caught.value.field_path == "max_points"
        assert model.inputs == []  # nothing was evaluated

    def test_a_grid_of_exactly_the_cap_is_evaluated(self) -> None:
        problem, surrogate = cube("a", "b", coefficients=(1.0,))

        result = runGrid(
            problem,
            surrogate,
            axes=[axis("a", n_points=4), axis("b", n_points=4)],
            max_points=16,
        )

        assert result.n_points == 16

    def test_the_default_resolution_of_two_axes_is_over_a_small_cap(self) -> None:
        problem, surrogate = cube("a", "b", coefficients=(1.0,))

        with pytest.raises(ConfigError, match=r"25 x 25 = 625 points"):
            runGrid(problem, surrogate, axes=[axis("a"), axis("b")], max_points=100)

    def test_the_default_cap_allows_a_map_of_one_hundred_by_one_hundred(self) -> None:
        problem, surrogate = cube("a", "b", coefficients=(1.0, 1.0))

        result = runGrid(
            problem, surrogate, axes=[axis("a", n_points=100), axis("b", n_points=100)]
        )

        assert result.n_points == 10000

    def test_the_size_is_counted_after_rounding_not_before(self) -> None:
        # Ten points over an integer range of three values, and two solvers, is a grid of
        # 3 x 2 = 6 points, though 10 x 2 = 20 were asked for: it fits a cap of ten.
        problem = makeMixedProblem()
        surrogate = makeProfileSurrogate(problem, ProfileModel(lambda X: X[..., 0]))

        result = runGrid(
            problem,
            surrogate,
            axes=[axis("depth", n_points=10), axis("solver")],
            fixed={"rate": 0.1},
            max_points=10,
        )

        assert result.shape == (3, 2)

    def test_an_axis_that_alone_asks_for_more_than_the_cap_is_refused_before_it_is_swept(
        self,
    ) -> None:
        # The guard that stops a request for a billion points from allocating them.
        problem, surrogate = cube("a", coefficients=(1.0,))

        with pytest.raises(ConfigError) as caught:
            runGrid(problem, surrogate, axes=[axis("a", n_points=10**9)])

        assert "1000000000 points, more than the 10000" in caught.value.message
        assert caught.value.field_path == "axes[0].n_points"


class TestTheSurrogateIsUsedOnce:
    def test_it_is_asked_for_once_however_many_axes_and_outcomes(self) -> None:
        problem = makeCube("a", "b", outcomes=("p", "q"))
        model = FunctionModel([lambda X: X[..., 0], lambda X: X[..., 1]])
        provider = providerOf(makeSurrogate(model, problem=problem, outcome_names=("p", "q")))

        buildGrid(problem, axes=[axis("a", n_points=3), axis("b", n_points=3)]).compute(
            makeLevelState(problem), provider
        )

        assert provider.calls == 1
        assert len(model.calls) == 1

    def test_a_history_with_too_few_trials_passes_the_providers_error_on(self) -> None:
        problem = makeCube("a")

        class TooFew:
            def surrogate(self) -> Surrogate:
                raise ModelNotReadyError("Too few completed trials to fit a surrogate.")

        with pytest.raises(ModelNotReadyError):
            buildGrid(problem, axes=[axis("a")]).compute(makeLevelState(problem), TooFew())

    def test_the_goal_of_the_state_is_not_read(self) -> None:
        problem, surrogate = cube("a", coefficients=(1.0,))
        state = makeLevelState(problem, goal=object())

        result = buildGrid(problem, axes=[axis("a", n_points=3)]).compute(
            state, providerOf(surrogate)
        )

        assert result.n_points == 3


class TestDeterminism:
    def test_the_same_state_and_surrogate_give_the_same_result(self) -> None:
        problem, surrogate = cube("a", "b", coefficients=(1.0, 2.0), defaults={"b": 0.5})

        first = runGrid(problem, surrogate, axes=[axis("a", n_points=7)])
        second = runGrid(problem, surrogate, axes=[axis("a", n_points=7)])

        assert first == second

    def test_no_random_number_is_drawn(self) -> None:
        problem, surrogate = cube("a", "b", coefficients=(1.0, 2.0), defaults={"b": 0.5})
        before = torch.get_rng_state().clone()
        numpy_before = np.random.get_state()[1].copy()

        runGrid(problem, surrogate, axes=[axis("a", n_points=7)])

        assert torch.equal(torch.get_rng_state(), before)
        assert np.array_equal(np.random.get_state()[1], numpy_before)

    def test_the_result_is_a_plain_record_that_round_trips_through_json(self) -> None:
        problem = makeCube(
            "a", "b", constraints=[LinearConstraint({"a": 1.0, "b": 1.0}, 1.0, "<=")]
        )
        surrogate = makeProfileSurrogate(problem, linear(1.0, 2.0))

        result = runGrid(
            problem,
            surrogate,
            axes=[axis("a", values=[0.0, 1.0]), axis("b", values=[0.0, 0.5])],
        )

        assert PredictionGridResult.fromDict(result.toDict()) == result


class TestThePrecisionOfTheStudyIsUsedToSweepARange:
    def test_a_single_precision_runtime_gives_single_precision_values(self) -> None:
        problem, surrogate = cube("a", coefficients=(1.0,))

        double = runGrid(problem, surrogate, axes=[axis("a", n_points=4)])
        single = runGrid(
            problem,
            surrogate,
            axes=[axis("a", n_points=4)],
            runtime=RuntimeConfig(dtype="float32"),
        )

        third = single.axes[0].values[1]
        assert third == float(torch.tensor(1 / 3, dtype=torch.float32))
        assert double.axes[0].values[1] == pytest.approx(1 / 3, abs=0.0)
        assert third != double.axes[0].values[1]
