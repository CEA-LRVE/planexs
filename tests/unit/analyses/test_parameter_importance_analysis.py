"""Unit tests for the `parameter_importance_v1` analysis (roadmap task P7-05, spec 5.10, FR6).

What is tested: the registration and the tags; the card's first box (the Ishigami function,
whose indices are known in closed form) and second box (categorical parameters are handled: a
one-hot block is exchanged as a whole, and the importance is that of the parameter); other
functions with known indices; conditional, integer, fixed and derived parameters; several
outcomes; what the analysis refuses; that it reads the posterior mean only; reproducibility;
and the real exact GP and classifier.

The tolerances were measured before they were set, over eight seeds of the state, and each is
about twice the worst error measured, as the comment on it says.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch
from best_point_fakes import FunctionModel, makeProblem, makeSurrogate
from importance_fakes import (
    ISHIGAMI_FIRST,
    ISHIGAMI_TOTAL,
    ISHIGAMI_VARIANCE,
    ProfileModel,
    buildImportance,
    ishigami,
    makeBox,
    makeLevelState,
    makeProfileSurrogate,
    providerOf,
    runImportance,
)
from level_set_fakes import buildRealSurrogate

from planexs import (
    Boolean,
    Categorical,
    Derived,
    Fixed,
    Integer,
    LinearConstraint,
    NonlinearConstraint,
    Real,
    SearchSpace,
)
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.OutcomeImportance import OutcomeImportance
from planexs.analyses.ParameterImportance import ParameterImportance
from planexs.analyses.ParameterImportanceResult import ParameterImportanceResult
from planexs.core.ConfigError import ConfigError
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem

#: Ishigami at N = 4096: the worst error of an index over eight seeds was 0.0182; at N = 1024
#: it was 0.0248. The tolerances are about twice that. The variance was off by up to 3.2
#: percent at both sizes (the function has a heavy tail), so its tolerance is 6 percent.
ISHIGAMI_TOLERANCE = 0.04
ISHIGAMI_TOLERANCE_AT_1024 = 0.06
ISHIGAMI_VARIANCE_TOLERANCE = 0.06

#: The other closed forms, at N = 4096: the worst error over eight seeds was 0.0001 for the
#: additive function, 0.0029 for the pure interaction, 0.0022 for a choice that is all that
#: matters and 0.0063 for the hand-worked choice with a conditional parameter.
CLOSED_FORM_TOLERANCE = 0.02

#: A choice of three kinds and a real `x`: `kind` is columns 0 to 2 of the encoding, `x` is 3.
KINDS = ["a", "b", "c"]


def first(record: OutcomeImportance) -> np.ndarray:
    """The first-order indices of a record, in the order of the parameters."""
    return np.array(list(record.first_order.values()), dtype=float)


def total(record: OutcomeImportance) -> np.ndarray:
    """The total-order indices of a record, in the order of the parameters."""
    return np.array(list(record.total_order.values()), dtype=float)


def single(function: Any, problem: Problem, std: float = 0.1) -> Any:
    """A surrogate over `problem` whose one outcome has the posterior mean `function`."""
    return makeProfileSurrogate(problem, ProfileModel(function, std))


def kindProblem() -> Problem:
    """A choice `kind` of three levels and a real `x`."""
    return Problem(
        search_space=SearchSpace([Categorical("kind", KINDS), Real("x", 0.0, 1.0)]),
        outcomes=[Outcome(name="y", type="continuous")],
    )


def conditionalProblem() -> Problem:
    """A choice `kind` and a real `extra` that exists only when `kind` is `b`."""
    return Problem(
        search_space=SearchSpace(
            [
                Categorical("kind", KINDS, dependent_parameters={"b": ["extra"]}),
                Real("extra", 0.0, 1.0),
            ]
        ),
        outcomes=[Outcome(name="y", type="continuous")],
    )


@pytest.fixture(scope="module")
def ishigamiSurrogate() -> Any:
    """A surrogate whose posterior mean is the Ishigami function, built once for the module."""
    return single(ishigami, makeBox("x1", "x2", "x3"), std=0.5)


class TestRegistration:
    def test_the_entry_holds_the_name_the_schema_and_the_tags(self) -> None:
        entry = analysisRegistry().lookup("parameter_importance_v1")

        assert entry.name == "parameter_importance_v1"
        assert entry.needs == {"posterior:marginal_normal"}
        assert entry.supports == frozenset()

    def test_it_needs_no_goal(self) -> None:
        entry = analysisRegistry().lookup("parameter_importance_v1")

        assert not {tag for tag in entry.needs if tag.startswith(("goal:", "objectives:"))}

    def test_the_description_is_one_line(self) -> None:
        description = analysisRegistry().lookup("parameter_importance_v1").description

        assert description and "\n" not in description

    def test_the_builder_makes_the_analysis_a_study_asks_for(self) -> None:
        analysis = buildImportance(makeBox("a", "b"), n_samples=64)

        assert isinstance(analysis, ParameterImportance)
        assert analysis.config.n_samples == 64
        assert analysis.label == "analysis 'parameter_importance_v1'"

    def test_importing_the_package_in_a_fresh_interpreter_registers_it(self) -> None:
        program = (
            "import planexs.analyses\n"
            "from planexs.analyses.analysisRegistry import analysisRegistry\n"
            "print('parameter_importance_v1' in analysisRegistry())\n"
        )

        result = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, check=False
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "True"


class TestTheIshigamiFunction:
    """First done-when box: a stand-in surrogate whose prediction is the Ishigami function, and
    the indices compared with the known values within a tolerance stated here.
    """

    PROBLEM = makeBox("x1", "x2", "x3")

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_the_indices_are_the_known_values_within_the_tolerance(
        self, ishigamiSurrogate: Any, seed: int
    ) -> None:
        record = runImportance(
            self.PROBLEM, ishigamiSurrogate, seed=seed, n_samples=4096
        ).outcomes[0]

        assert np.abs(first(record) - ISHIGAMI_FIRST).max() < ISHIGAMI_TOLERANCE
        assert np.abs(total(record) - ISHIGAMI_TOTAL).max() < ISHIGAMI_TOLERANCE

    def test_the_variance_is_the_known_value_within_the_tolerance(
        self, ishigamiSurrogate: Any
    ) -> None:
        record = runImportance(self.PROBLEM, ishigamiSurrogate, n_samples=4096).outcomes[0]

        assert abs(record.variance / ISHIGAMI_VARIANCE - 1) < ISHIGAMI_VARIANCE_TOLERANCE

    def test_the_default_sample_size_is_good_to_the_looser_tolerance(
        self, ishigamiSurrogate: Any
    ) -> None:
        for seed in range(4):
            record = runImportance(self.PROBLEM, ishigamiSurrogate, seed=seed).outcomes[0]

            assert np.abs(first(record) - ISHIGAMI_FIRST).max() < ISHIGAMI_TOLERANCE_AT_1024
            assert np.abs(total(record) - ISHIGAMI_TOTAL).max() < ISHIGAMI_TOLERANCE_AT_1024

    def test_the_parameters_are_in_the_order_of_the_search_space(
        self, ishigamiSurrogate: Any
    ) -> None:
        result = runImportance(self.PROBLEM, ishigamiSurrogate, n_samples=256)

        assert result.parameter_names == ("x1", "x2", "x3")

    def test_the_known_structure_of_the_function_is_found(
        self, ishigamiSurrogate: Any
    ) -> None:
        # x1 and x3 interact (their total-order indices exceed their first-order ones), x2 has
        # no interaction, and x3 does nothing on its own: the facts that the function is used
        # to test a sensitivity method with.
        record = runImportance(self.PROBLEM, ishigamiSurrogate, n_samples=4096).outcomes[0]
        s, st = first(record), total(record)

        assert st[0] - s[0] > 0.15  # x1: 0.56 against 0.31
        assert abs(st[1] - s[1]) < 0.05  # x2: 0.44 both ways
        assert abs(s[2]) < 0.05 and st[2] > 0.15  # x3: 0 on its own, 0.24 with x1

    def test_the_estimates_come_closer_to_the_truth_as_the_sample_grows(
        self, ishigamiSurrogate: Any
    ) -> None:
        def meanError(n_samples: int) -> float:
            errors = []
            for seed in range(6):
                record = runImportance(
                    self.PROBLEM, ishigamiSurrogate, seed=seed, n_samples=n_samples
                ).outcomes[0]
                errors.append(
                    max(
                        np.abs(first(record) - ISHIGAMI_FIRST).max(),
                        np.abs(total(record) - ISHIGAMI_TOTAL).max(),
                    )
                )
            return float(np.mean(errors))

        # Measured over eight seeds: 0.132 at 64, 0.0151 at 1024.
        assert meanError(1024) < meanError(64) / 4

    def test_the_result_says_what_it_describes(self, ishigamiSurrogate: Any) -> None:
        result = runImportance(self.PROBLEM, ishigamiSurrogate, n_samples=128)

        assert result.space == "latent"
        assert result.n_samples == 128
        assert result.n_evaluations == 128 * (3 + 2)
        assert result.analysis == "parameter_importance_v1"
        assert [record.outcome for record in result.outcomes] == ["y"]


class TestOtherFunctionsWithKnownIndices:
    PROBLEM = makeBox("a", "b", "c")

    def test_an_additive_function_gives_equal_first_and_total_indices(self) -> None:
        coefficients = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        surrogate = single(lambda X: (X * coefficients.to(X.dtype)).sum(dim=-1), self.PROBLEM)

        record = runImportance(self.PROBLEM, surrogate, n_samples=4096).outcomes[0]

        expected = (coefficients**2 / (coefficients**2).sum()).numpy()  # 1, 4, 9 of 14
        assert np.abs(first(record) - expected).max() < CLOSED_FORM_TOLERANCE
        assert np.abs(total(record) - expected).max() < CLOSED_FORM_TOLERANCE

    def test_a_pure_interaction_has_no_first_order_effect_and_a_full_total_effect(
        self,
    ) -> None:
        surrogate = single(lambda X: (X[..., 0] - 0.5) * (X[..., 1] - 0.5), self.PROBLEM)

        record = runImportance(self.PROBLEM, surrogate, n_samples=4096).outcomes[0]

        assert np.abs(first(record)).max() < CLOSED_FORM_TOLERANCE
        assert np.abs(total(record) - np.array([1.0, 1.0, 0.0])).max() < CLOSED_FORM_TOLERANCE

    def test_a_parameter_the_function_ignores_has_indices_of_zero(self) -> None:
        surrogate = single(lambda X: X[..., 0] + 0.5 * X[..., 1], self.PROBLEM)

        record = runImportance(self.PROBLEM, surrogate, n_samples=1024).outcomes[0]

        assert abs(record.first_order["c"]) < CLOSED_FORM_TOLERANCE
        assert abs(record.total_order["c"]) < CLOSED_FORM_TOLERANCE

    def test_the_ranking_follows_the_strength_of_the_dependence(self) -> None:
        surrogate = single(lambda X: 3 * X[..., 0] + X[..., 1] + 0.1 * X[..., 2], self.PROBLEM)

        record = runImportance(self.PROBLEM, surrogate, n_samples=1024).outcomes[0]

        assert first(record).argsort().tolist() == [2, 1, 0]


class TestCategoricalParameters:
    """Second done-when box: a categorical parameter is handled, not rejected. It is one
    parameter, whose one-hot block is exchanged between the two samples as a whole, and the
    importance is reported for the parameter and not for a column of its encoding.
    """

    def test_a_function_of_the_choice_alone_makes_the_choice_all_that_matters(self) -> None:
        levels = torch.tensor([0.0, 1.0, 3.0], dtype=torch.float64)
        surrogate = single(
            lambda X: (X[..., :3] * levels.to(X.dtype)).sum(dim=-1), kindProblem()
        )

        record = runImportance(kindProblem(), surrogate, n_samples=4096).outcomes[0]

        assert abs(record.first_order["kind"] - 1.0) < CLOSED_FORM_TOLERANCE
        assert abs(record.total_order["kind"] - 1.0) < CLOSED_FORM_TOLERANCE
        assert abs(record.first_order["x"]) < CLOSED_FORM_TOLERANCE
        assert abs(record.total_order["x"]) < CLOSED_FORM_TOLERANCE

    def test_the_importance_is_that_of_the_parameter_and_not_of_a_column(self) -> None:
        surrogate = single(lambda X: X[..., 0], kindProblem())

        result = runImportance(kindProblem(), surrogate, n_samples=128)

        assert result.parameter_names == ("kind", "x")  # two parameters, four columns
        assert result.n_evaluations == 128 * (2 + 2)

    def test_the_one_hot_block_is_exchanged_as_a_whole_and_never_a_column_at_a_time(
        self,
    ) -> None:
        # The analysis evaluates A, then B, then one sample AB_i for each parameter. The block
        # of `kind` in AB_1 must be B's block, whole, and every other column must be A's.
        model = ProfileModel(lambda X: X[..., 0] + X[..., 3], 0.1)
        runImportance(kindProblem(), makeProfileSurrogate(kindProblem(), model), n_samples=256)

        a, b, ab_kind, ab_x = (points.squeeze(1) for points in model.inputs)

        assert len(model.inputs) == 2 + 2  # A, B and one sample for each of the two parameters
        assert torch.equal(ab_kind[:, :3], b[:, :3])  # the whole block comes from B
        assert torch.equal(ab_kind[:, 3], a[:, 3])  # and nothing else does
        assert torch.equal(ab_x[:, :3], a[:, :3])
        assert torch.equal(ab_x[:, 3], b[:, 3])

    def test_every_point_the_model_sees_has_exactly_one_level_of_the_choice(self) -> None:
        # A column-at-a-time exchange would give blocks with no level or with two.
        model = ProfileModel(lambda X: X[..., 0] + X[..., 3], 0.1)
        runImportance(kindProblem(), makeProfileSurrogate(kindProblem(), model), n_samples=256)

        for points in model.inputs:
            assert bool((points.squeeze(1)[:, :3].sum(dim=-1) == 1.0).all())

    def test_a_choice_that_decides_how_another_parameter_acts_is_an_interaction(self) -> None:
        # f = x for kind b and 0 otherwise: `kind` and `x` explain the variance together.
        surrogate = single(lambda X: X[..., 1] * X[..., 3], kindProblem())

        record = runImportance(kindProblem(), surrogate, n_samples=4096).outcomes[0]

        assert (total(record) - first(record)).min() > 0.1

    def test_a_choice_of_two_levels_is_handled_as_well(self) -> None:
        problem = Problem(
            search_space=SearchSpace([Boolean("flag"), Real("x", 0.0, 1.0)]),
            outcomes=[Outcome(name="y", type="continuous")],
        )
        surrogate = single(lambda X: X[..., 0], problem)

        record = runImportance(problem, surrogate, n_samples=1024).outcomes[0]

        assert abs(record.first_order["flag"] - 1.0) < CLOSED_FORM_TOLERANCE
        assert abs(record.first_order["x"]) < CLOSED_FORM_TOLERANCE

    def test_an_ordered_choice_is_handled_too(self) -> None:
        from planexs import Choice

        problem = Problem(
            search_space=SearchSpace(
                [Choice("size", [1, 2, 3], "int", is_ordered=True), Real("x", 0.0, 1.0)]
            ),
            outcomes=[Outcome(name="y", type="continuous")],
        )
        surrogate = single(lambda X: X[..., 0], problem)

        record = runImportance(problem, surrogate, n_samples=1024).outcomes[0]

        assert record.first_order["size"] > 0.95
        assert abs(record.first_order["x"]) < CLOSED_FORM_TOLERANCE


class TestConditionalParameters:
    """The hand-worked case: `kind` uniform over three levels, `extra` uniform on [0, 1] and
    present only for `kind = b`, and `f = 1[kind = b] * extra`. Then Var f = 1/12, and
    S(kind) = 2/3, S(extra) = 1/9, ST(kind) = 8/9, ST(extra) = 1/3.
    """

    def test_the_indices_are_the_hand_worked_values(self) -> None:
        surrogate = single(lambda X: X[..., 1] * X[..., 3], conditionalProblem())

        record = runImportance(conditionalProblem(), surrogate, n_samples=4096).outcomes[0]

        assert record.variance == pytest.approx(1 / 12, rel=0.02)
        assert abs(record.first_order["kind"] - 2 / 3) < CLOSED_FORM_TOLERANCE
        assert abs(record.first_order["extra"] - 1 / 9) < CLOSED_FORM_TOLERANCE
        assert abs(record.total_order["kind"] - 8 / 9) < CLOSED_FORM_TOLERANCE
        assert abs(record.total_order["extra"] - 1 / 3) < CLOSED_FORM_TOLERANCE

    def test_dropping_an_inactive_parameter_changes_nothing_if_the_function_ignores_it(
        self,
    ) -> None:
        # The same function, with `extra` conditional on `kind` and with `extra` always there.
        conditional = single(lambda X: X[..., 1] * X[..., 3], conditionalProblem())
        always = Problem(
            search_space=SearchSpace([Categorical("kind", KINDS), Real("extra", 0.0, 1.0)]),
            outcomes=[Outcome(name="y", type="continuous")],
        )
        unconditional = single(lambda X: X[..., 1] * X[..., 3], always)

        with_condition = runImportance(conditionalProblem(), conditional, n_samples=2048)
        without = runImportance(always, unconditional, n_samples=2048)

        # With the condition `extra` is dropped when it is inactive, which the encoder does by
        # giving it a neutral value, and the function is the same where it matters: the two
        # results agree, because the function ignores `extra` where `kind` is not `b`.
        for name in ("kind", "extra"):
            assert (
                abs(
                    with_condition.outcomes[0].total_order[name]
                    - without.outcomes[0].total_order[name]
                )
                < 2 * CLOSED_FORM_TOLERANCE
            )


class TestIntegerFixedAndDerivedParameters:
    def test_an_integer_parameter_is_analysed_on_its_grid(self) -> None:
        model = ProfileModel(lambda X: X[..., 0], 0.1)
        problem = Problem(
            search_space=SearchSpace([Integer("n", 0, 10), Real("x", 0.0, 1.0)]),
            outcomes=[Outcome(name="y", type="continuous")],
        )

        record = runImportance(
            problem, makeProfileSurrogate(problem, model), n_samples=1024
        ).outcomes[0]

        assert abs(record.first_order["n"] - 1.0) < CLOSED_FORM_TOLERANCE
        grid = {round(level / 10, 9) for level in range(11)}
        seen = {
            round(value, 9)
            for points in model.inputs
            for value in points[..., 0].flatten().tolist()
        }
        assert seen <= grid

    def test_a_fixed_parameter_is_not_searched_and_not_in_the_result(self) -> None:
        problem = Problem(
            search_space=SearchSpace(
                [Real("x", 0.0, 1.0), Fixed("k", 3.0), Real("y", 0.0, 1.0)]
            ),
            outcomes=[Outcome(name="out", type="continuous")],
        )
        surrogate = single(lambda X: X[..., 0] + X[..., 1], problem)

        result = runImportance(problem, surrogate, n_samples=128)

        assert result.parameter_names == ("x", "y")
        assert result.n_evaluations == 128 * (2 + 2)

    def test_a_derived_parameter_is_not_searched_and_not_in_the_result(self) -> None:
        problem = Problem(
            search_space=SearchSpace(
                [Real("x", 0.0, 1.0), Real("y", 0.0, 1.0), Derived("s", "x + y", "float")]
            ),
            outcomes=[Outcome(name="out", type="continuous")],
        )
        surrogate = single(lambda X: X[..., 0] + X[..., 1], problem)

        result = runImportance(problem, surrogate, n_samples=128)

        assert result.parameter_names == ("x", "y")


class TestSeveralOutcomes:
    @staticmethod
    def surrogate() -> Any:
        problem = makeProblem(("a", "b"))
        model = FunctionModel([lambda X: X[..., 0], lambda X: X[..., 1]], [0.01, 0.01])
        return problem, makeSurrogate(model, problem=problem, outcome_names=("a", "b"))

    def test_every_outcome_is_analysed_by_default_in_the_order_of_the_surrogate(self) -> None:
        problem, surrogate = self.surrogate()

        result = runImportance(problem, surrogate, n_samples=1024)

        assert [record.outcome for record in result.outcomes] == ["a", "b"]

    def test_each_outcome_has_its_own_indices(self) -> None:
        problem, surrogate = self.surrogate()

        result = runImportance(problem, surrogate, n_samples=1024)

        a, b = result.forOutcome("a"), result.forOutcome("b")
        assert result.parameter_names == ("x0", "x1")
        assert a.first_order["x0"] > 0.95 and abs(a.first_order["x1"]) < 0.02
        assert b.first_order["x1"] > 0.95 and abs(b.first_order["x0"]) < 0.02

    def test_the_outcomes_that_were_asked_for_are_the_ones_reported_in_that_order(
        self,
    ) -> None:
        problem, surrogate = self.surrogate()

        result = runImportance(problem, surrogate, n_samples=256, outcomes=["b"])

        assert [record.outcome for record in result.outcomes] == ["b"]

        reversed_result = runImportance(problem, surrogate, n_samples=256, outcomes=["b", "a"])
        assert [record.outcome for record in reversed_result.outcomes] == ["b", "a"]

    def test_an_outcome_the_surrogate_does_not_model_is_an_error_that_lists_those_it_does(
        self,
    ) -> None:
        problem, surrogate = self.surrogate()

        with pytest.raises(ConfigError, match=r"models only \['a', 'b'\]") as caught:
            runImportance(problem, surrogate, outcomes=["a", "zzz"])

        assert caught.value.component == "analysis 'parameter_importance_v1'"
        assert caught.value.field_path == "outcomes"
        assert "'zzz'" in str(caught.value)

    def test_the_cost_does_not_depend_on_how_many_outcomes_are_analysed(self) -> None:
        problem, _ = self.surrogate()
        calls = []
        for outcomes in (None, ["a"]):
            model = FunctionModel([lambda X: X[..., 0], lambda X: X[..., 1]], [0.01, 0.01])
            surrogate = makeSurrogate(model, problem=problem, outcome_names=("a", "b"))
            runImportance(problem, surrogate, n_samples=64, outcomes=outcomes)
            calls.append(len(model.calls))

        assert calls[0] == calls[1] == 2 + 2


class TestWhatItRefuses:
    @staticmethod
    def constrained(*constraints: Any) -> Problem:
        return Problem(
            search_space=SearchSpace(
                [Real("x0", 0.0, 1.0), Real("x1", 0.0, 1.0)], list(constraints)
            ),
            outcomes=[Outcome(name="y", type="continuous")],
        )

    def test_a_search_space_with_a_linear_constraint_is_refused_naming_the_analysis(
        self,
    ) -> None:
        problem = self.constrained(LinearConstraint({"x0": 1.0, "x1": 1.0}, 1.0, "<="))
        surrogate = single(lambda X: X[..., 0], problem)

        with pytest.raises(ConfigError, match="vary independently") as caught:
            runImportance(problem, surrogate)

        assert caught.value.component == "analysis 'parameter_importance_v1'"
        assert caught.value.field_path == "problem.search_space.constraints"
        assert "without parameter constraints" in (caught.value.suggestion or "")
        assert "linear" in str(caught.value)

    def test_a_nonlinear_constraint_is_refused_too_and_the_types_are_named(self) -> None:
        problem = self.constrained(
            LinearConstraint({"x0": 1.0, "x1": 1.0}, 1.0, "<="),
            NonlinearConstraint("x0 * x1", ">=", 0.05),
        )

        with pytest.raises(ConfigError, match=r"2 constraint\(s\) of type linear, nonlinear"):
            runImportance(problem, single(lambda X: X[..., 0], problem))

    def test_no_surrogate_is_asked_for_a_search_space_it_cannot_analyse(self) -> None:
        problem = self.constrained(LinearConstraint({"x0": 1.0, "x1": 1.0}, 1.0, "<="))
        provider = providerOf(single(lambda X: X[..., 0], problem))

        with pytest.raises(ConfigError):
            buildImportance(problem).compute(makeLevelState(problem), provider)

        assert provider.calls == 0

    def test_the_surrogate_is_asked_for_exactly_once(self) -> None:
        problem = makeBox("a", "b")
        provider = providerOf(single(lambda X: X[..., 0], problem))

        buildImportance(problem, n_samples=16).compute(makeLevelState(problem), provider)

        assert provider.calls == 1

    def test_a_model_that_cannot_be_fitted_yet_is_passed_on(self) -> None:
        class TooLittleData:
            def surrogate(self) -> Any:
                raise ModelNotReadyError("Too few completed trials to fit a surrogate.")

        problem = makeBox("a", "b")

        with pytest.raises(ModelNotReadyError):
            buildImportance(problem).compute(makeLevelState(problem), TooLittleData())  # type: ignore[arg-type]


class TestNoVariance:
    def test_an_outcome_that_is_constant_has_no_indices_and_is_not_an_error(self) -> None:
        problem = makeBox("a", "b")
        surrogate = single(lambda X: torch.full_like(X[..., 0], 2.5), problem)

        record = runImportance(problem, surrogate, n_samples=64).outcomes[0]

        assert record.variance == 0.0
        assert set(record.first_order.values()) == set(record.total_order.values()) == {None}
        assert record.parameters == ("a", "b")

    def test_such_a_result_survives_a_json_round_trip(self) -> None:
        problem = makeBox("a", "b")
        result = runImportance(problem, single(lambda X: torch.zeros_like(X[..., 0]), problem))

        restored = ParameterImportanceResult.fromDict(json.loads(json.dumps(result.toDict())))

        assert restored == result

    def test_one_outcome_may_vary_while_another_does_not(self) -> None:
        problem = makeProblem(("a", "b"))
        model = FunctionModel(
            [lambda X: X[..., 0], lambda X: torch.full_like(X[..., 0], 1.0)], [0.01, 0.01]
        )
        surrogate = makeSurrogate(model, problem=problem, outcome_names=("a", "b"))

        result = runImportance(problem, surrogate, n_samples=256)

        assert result.forOutcome("a").variance > 0.0
        assert result.forOutcome("b").variance == 0.0
        assert set(result.forOutcome("b").first_order.values()) == {None}


class TestItReadsThePosteriorMeanOnly:
    def test_the_uncertainty_of_the_model_changes_nothing(self) -> None:
        problem = makeBox("a", "b", "c")
        sure = single(lambda X: X[..., 0] + X[..., 1] * X[..., 2], problem, std=1e-6)
        vague = single(lambda X: X[..., 0] + X[..., 1] * X[..., 2], problem, std=50.0)

        assert runImportance(problem, sure, n_samples=256) == runImportance(
            problem, vague, n_samples=256
        )

    def test_the_latent_function_is_asked_for_with_no_observation_noise(self) -> None:
        asked: list[bool] = []

        class Recording(ProfileModel):
            def posterior(
                self,
                X: Any,
                output_indices: Any = None,
                observation_noise: Any = False,
                posterior_transform: Any = None,
            ) -> Any:
                asked.append(bool(observation_noise))
                return super().posterior(
                    X, output_indices, observation_noise, posterior_transform
                )

        problem = makeBox("a", "b")
        surrogate = makeProfileSurrogate(problem, Recording(lambda X: X[..., 0]))

        runImportance(problem, surrogate, n_samples=16)

        assert asked == [False] * 4  # A, B and one sample for each of the two parameters


class TestCostAndStructure:
    def test_the_model_is_evaluated_in_n_times_d_plus_two_points_in_d_plus_two_batches(
        self,
    ) -> None:
        problem = makeBox("a", "b", "c")
        model = ProfileModel(lambda X: X[..., 0], 0.1)

        result = runImportance(problem, makeProfileSurrogate(problem, model), n_samples=64)

        assert [tuple(points.shape) for points in model.inputs] == [(64, 1, 3)] * (3 + 2)
        assert result.n_evaluations == sum(points.shape[0] for points in model.inputs)

    def test_each_mixed_sample_takes_one_parameter_from_b_and_the_rest_from_a(self) -> None:
        problem = makeBox("a", "b", "c")
        model = ProfileModel(lambda X: X[..., 0], 0.1)
        runImportance(problem, makeProfileSurrogate(problem, model), n_samples=64)

        a, b, *mixed = (points.squeeze(1) for points in model.inputs)

        for position, points in enumerate(mixed):
            for column in range(3):
                source = b if column == position else a
                assert torch.equal(points[:, column], source[:, column]), (position, column)

    def test_the_two_samples_are_not_the_same_sample(self) -> None:
        problem = makeBox("a", "b", "c")
        model = ProfileModel(lambda X: X[..., 0], 0.1)
        runImportance(problem, makeProfileSurrogate(problem, model), n_samples=64)

        a, b = model.inputs[0], model.inputs[1]

        assert not torch.equal(a, b)


class TestSpaceAndHonesty:
    def test_a_surrogate_with_a_link_is_analysed_in_its_latent_space(self) -> None:
        problem = makeBox("a", "b", outcome="phase", kind="binary")
        surrogate = makeProfileSurrogate(
            problem, ProfileModel(lambda X: X[..., 0], 0.1), with_link=True
        )

        result = runImportance(problem, surrogate, n_samples=64)

        assert result.space == "latent"

    def test_the_result_says_how_many_observations_the_model_was_fitted_on(self) -> None:
        problem = makeBox("a", "b")
        surrogate = makeProfileSurrogate(
            problem, ProfileModel(lambda X: X[..., 0]), n_observations=37
        )

        result = runImportance(problem, surrogate, n_samples=16)

        assert (result.n_observations, result.is_low_data) == (37, False)

    def test_a_model_fitted_on_too_little_data_says_so(self) -> None:
        problem = makeBox("a", "b")
        surrogate = makeProfileSurrogate(
            problem, ProfileModel(lambda X: X[..., 0]), n_observations=3, is_low_data=True
        )

        result = runImportance(problem, surrogate, n_samples=16)

        assert (result.n_observations, result.is_low_data) == (3, True)

    def test_the_result_carries_the_history_version(self) -> None:
        problem = makeBox("a", "b")
        provider = providerOf(single(lambda X: X[..., 0], problem))

        result = buildImportance(problem, n_samples=16).compute(
            makeLevelState(problem, history_version=9), provider
        )

        assert result.history_version == 9

    def test_the_goal_of_the_state_is_never_read(self) -> None:
        problem = makeBox("a", "b")
        surrogate = single(lambda X: X[..., 0], problem)

        class NoGoal:
            def __getattr__(self, name: str) -> Any:
                raise AssertionError(f"the goal was read: {name}")

        state = makeLevelState(problem, goal=NoGoal())

        result = buildImportance(problem, n_samples=16).compute(state, providerOf(surrogate))

        assert result.outcomes[0].outcome == "y"


class TestReproducibility:
    def test_the_same_state_gives_the_same_result(self) -> None:
        problem = makeBox("a", "b", "c")
        surrogate = single(lambda X: X[..., 0] + X[..., 1] * X[..., 2], problem)

        assert runImportance(problem, surrogate, seed=3, n_samples=128) == runImportance(
            problem, surrogate, seed=3, n_samples=128
        )

    def test_another_seed_gives_close_but_not_identical_estimates(self) -> None:
        problem = makeBox("a", "b", "c")
        surrogate = single(lambda X: X[..., 0] + X[..., 1] * X[..., 2], problem)

        one = runImportance(problem, surrogate, seed=1, n_samples=256).outcomes[0]
        two = runImportance(problem, surrogate, seed=2, n_samples=256).outcomes[0]

        assert one != two
        assert np.abs(first(one) - first(two)).max() < 0.1

    def test_it_draws_from_the_random_stream_named_after_itself_and_from_no_other(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Specification 3.7: a stream is keyed by the component path, so that adding another
        # component never changes this one's randomness. Two analyses on one path would draw
        # the same sample.
        from planexs.analyses.AnalysisState import AnalysisState

        paths: list[str] = []
        original = AnalysisState.generatorFor

        def spy(self: Any, path: str) -> Any:
            paths.append(path)
            return original(self, path)

        monkeypatch.setattr(AnalysisState, "generatorFor", spy)
        problem = makeBox("a", "b")

        runImportance(problem, single(lambda X: X[..., 0], problem), n_samples=16)

        assert paths == ["analysis.parameter_importance_v1"]

    def test_the_global_random_state_neither_matters_nor_changes(self) -> None:
        problem = makeBox("a", "b", "c")
        surrogate = single(lambda X: X[..., 0] + X[..., 1] * X[..., 2], problem)

        torch.manual_seed(0)
        one = runImportance(problem, surrogate, n_samples=128)
        torch.manual_seed(99)
        before = torch.get_rng_state()
        two = runImportance(problem, surrogate, n_samples=128)

        assert one == two
        assert torch.equal(before, torch.get_rng_state())

    def test_the_analysis_never_changes_the_state_or_itself(self) -> None:
        problem = makeBox("a", "b")
        state = makeLevelState(problem)
        analysis = buildImportance(problem, n_samples=32)
        config = analysis.config.model_dump()

        analysis.compute(state, providerOf(single(lambda X: X[..., 0], problem)))

        assert analysis.config.model_dump() == config
        assert state.history_version == 0

    def test_the_result_survives_a_json_round_trip(self) -> None:
        problem = kindProblem()
        result = runImportance(
            problem, single(lambda X: X[..., 0] * X[..., 3], problem), n_samples=64
        )

        assert (
            ParameterImportanceResult.fromDict(json.loads(json.dumps(result.toDict())))
            == result
        )


class TestTheSampleCountIsConfiguration:
    @pytest.mark.parametrize("n_samples", [2, 17, 300])
    def test_it_decides_how_many_points_each_sample_has(self, n_samples: int) -> None:
        problem = makeBox("a", "b")
        model = ProfileModel(lambda X: X[..., 0], 0.1)

        result = runImportance(
            problem, makeProfileSurrogate(problem, model), n_samples=n_samples
        )

        assert result.n_samples == n_samples
        assert {points.shape[0] for points in model.inputs} == {n_samples}

    def test_it_comes_from_a_mapping_the_way_a_file_gives_it(self) -> None:
        assert buildImportance(makeBox("a"), n_samples=32).config.n_samples == 32


@pytest.fixture(scope="module")
def linearGp() -> tuple[Problem, Any]:
    """The exact GP fitted to 3 x0 + 0.3 x1 from 30 random points (x2 is irrelevant), built
    once for the module: the fit takes a few seconds.
    """
    problem = makeBox("x0", "x1", "x2")
    generator = torch.Generator().manual_seed(5)
    inputs = torch.rand(30, 3, generator=generator, dtype=torch.float64)
    outcomes = 3 * inputs[:, :1] + 0.3 * inputs[:, 1:2]
    return problem, buildRealSurrogate(problem, inputs, outcomes, "single_task_gp_v1")


class TestRealSurrogates:
    """The registered surrogates, fitted to data from functions whose dependence is known."""

    def test_the_exact_gp_finds_the_dependence_of_the_function_it_was_fitted_to(
        self, linearGp: tuple[Problem, Any]
    ) -> None:
        problem, surrogate = linearGp

        result = runImportance(problem, surrogate)
        record = result.outcomes[0]

        # The truth for 3 x0 + 0.3 x1: S = (9, 0.09, 0) / 9.09 = (0.9901, 0.0099, 0), and no
        # interaction. Measured: (0.990, 0.010, 0.000) for three seeds.
        assert np.abs(first(record) - np.array([0.9901, 0.0099, 0.0])).max() < 0.02
        assert np.abs(total(record) - first(record)).max() < 0.02
        assert result.space == "latent"
        assert (result.n_observations, result.is_low_data) == (30, False)

    def test_the_ranking_of_the_exact_gp_is_that_of_the_function(
        self, linearGp: tuple[Problem, Any]
    ) -> None:
        problem, surrogate = linearGp

        record = runImportance(problem, surrogate, n_samples=256).outcomes[0]

        assert first(record).argsort().tolist() == [2, 1, 0]

    @pytest.mark.parametrize("data_seed", [11, 12, 13])
    def test_the_classifier_finds_the_two_parameters_that_set_the_phase(
        self, data_seed: int
    ) -> None:
        # The label is x0 + x1 > 1, and x2 is irrelevant. Measured over three datasets: x2 has
        # at most 0.002 of the variance, x0 and x1 are between 0.39 and 0.54 first-order and
        # between 0.45 and 0.61 total-order (the boundary is an interaction of the two).
        problem = makeBox("x0", "x1", "x2", outcome="phase", kind="binary")
        generator = torch.Generator().manual_seed(data_seed)
        inputs = torch.rand(80, 3, generator=generator, dtype=torch.float64)
        labels = (inputs[:, :2].sum(dim=-1, keepdim=True) > 1.0).to(torch.float64)
        surrogate = buildRealSurrogate(problem, inputs, labels, "variational_gp_classifier_v1")

        result = runImportance(problem, surrogate)
        record = result.outcomes[0]

        assert result.space == "latent"
        assert record.total_order["x2"] < 0.02 and abs(record.first_order["x2"]) < 0.02
        assert record.total_order["x0"] > 0.4 and record.total_order["x1"] > 0.4
        assert abs(record.first_order["x0"] - record.first_order["x1"]) < 0.25
        assert total(record)[:2].min() > first(record)[:2].min()  # an interaction

    def test_a_real_result_survives_a_json_round_trip(
        self, linearGp: tuple[Problem, Any]
    ) -> None:
        problem, surrogate = linearGp
        result = runImportance(problem, surrogate, n_samples=64)

        assert (
            ParameterImportanceResult.fromDict(json.loads(json.dumps(result.toDict())))
            == result
        )
