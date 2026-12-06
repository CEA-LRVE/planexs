"""Unit tests for `gridParameterizations` (roadmap task P7-06, specification 5.5, 5.10).

What is tested: the number and the order of the points, that each point is what the encoder
decodes (a parameter with a single value added, a derived one computed, a conditional one
dropped where its choice does not switch it on), and the refusal of a point that needs a
conditional parameter that has no value, which the encoder would fill with a midpoint.
"""

from __future__ import annotations

import pytest
from prediction_grid_fakes import makeConditionalProblem, makeMixedProblem

from planexs.analyses.GridAxis import GridAxis
from planexs.analyses.gridParameterizations import gridParameterizations
from planexs.core.ConfigError import ConfigError
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Problem import Problem
from planexs.encoding.ParameterEncoding import LevelValue
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder

COMPONENT = "analysis 'prediction_grid_v1'"


def build(
    problem: Problem,
    axes: list[GridAxis],
    held: dict[str, LevelValue],
    unset: frozenset[str] = frozenset(),
) -> list[dict[str, LevelValue]]:
    """The points of the grid over `problem`."""
    encoder = SearchSpaceEncoder(problem.search_space, RuntimeConfig())
    return gridParameterizations(encoder, axes, held, unset, component=COMPONENT)


MIXED_HELD: dict[str, LevelValue] = {"depth": 2, "share": 0.5, "solver": "adam"}


class TestTheOrderAndTheNumberOfPoints:
    def test_there_is_one_point_for_each_combination_of_values(self) -> None:
        axes = [
            GridAxis(parameter="rate", values=(0.1, 0.5)),
            GridAxis(parameter="depth", values=(1, 2, 3)),
        ]

        points = build(makeMixedProblem(), axes, {"share": 0.5, "solver": "adam"})

        assert len(points) == 6

    def test_the_last_axis_varies_fastest(self) -> None:
        axes = [
            GridAxis(parameter="rate", values=(0.1, 0.5)),
            GridAxis(parameter="depth", values=(1, 2, 3)),
        ]

        points = build(makeMixedProblem(), axes, {"share": 0.5, "solver": "adam"})

        # The depth is exact. The rate is a log-scaled range, which the encoder round-trips
        # only up to floating-point noise (0.1 comes back as 0.10000000000000002).
        assert [p["depth"] for p in points] == [1, 2, 3, 1, 2, 3]
        assert [p["rate"] for p in points] == pytest.approx([0.1, 0.1, 0.1, 0.5, 0.5, 0.5])

    def test_one_axis_of_one_value_is_one_point(self) -> None:
        assert (
            len(
                build(
                    makeMixedProblem(), [GridAxis(parameter="rate", values=(0.3,))], MIXED_HELD
                )
            )
            == 1
        )


class TestEachPointIsWhatTheEncoderDecodes:
    def test_the_held_values_and_the_axis_values_are_in_every_point(self) -> None:
        points = build(
            makeMixedProblem(), [GridAxis(parameter="rate", values=(0.1, 0.5))], MIXED_HELD
        )

        for point in points:
            assert (point["depth"], point["share"], point["solver"]) == (2, 0.5, "adam")

    def test_a_parameter_with_a_single_value_is_added(self) -> None:
        points = build(
            makeMixedProblem(), [GridAxis(parameter="rate", values=(0.1,))], MIXED_HELD
        )

        assert points[0]["version"] == 3

    def test_a_derived_parameter_is_computed_from_the_point(self) -> None:
        points = build(
            makeMixedProblem(), [GridAxis(parameter="rate", values=(0.1, 0.5))], MIXED_HELD
        )

        assert [p["double_rate"] for p in points] == pytest.approx([0.2, 1.0])

    def test_a_conditional_parameter_is_dropped_where_its_choice_does_not_switch_it_on(
        self,
    ) -> None:
        axes = [GridAxis(parameter="kind", values=("a", "b", "c"))]

        points = build(makeConditionalProblem(), axes, {"x": 0.5, "extra": 0.2})

        assert ["extra" in point for point in points] == [False, True, False]
        assert points[1]["extra"] == 0.2

    def test_the_value_of_a_conditional_axis_is_ignored_where_it_does_not_exist(self) -> None:
        axes = [
            GridAxis(parameter="kind", values=("a", "b")),
            GridAxis(parameter="extra", values=(0.1, 0.9)),
        ]

        points = build(makeConditionalProblem(), axes, {"x": 0.5})

        assert points[0] == points[1]  # kind a: the two values of extra give one point
        assert (points[2]["extra"], points[3]["extra"]) == (0.1, 0.9)  # kind b

    def test_every_point_is_legal_for_the_problem_as_far_as_the_parameters_go(self) -> None:
        problem = makeMixedProblem()
        axes = [GridAxis(parameter="rate", values=(0.01, 0.3, 1.0))]

        for point in build(problem, axes, MIXED_HELD):
            problem.validateParameterization(point)


class TestAConditionalParameterWithNoValue:
    def test_it_is_refused_where_it_exists_and_the_error_names_it_and_the_point(self) -> None:
        axes = [GridAxis(parameter="kind", values=("a", "b", "c"))]

        with pytest.raises(ConfigError) as caught:
            build(makeConditionalProblem(), axes, {"x": 0.5}, unset=frozenset({"extra"}))

        assert "'extra' exists at the grid point {'kind': 'b'}" in caught.value.message
        assert "midpoint" in caught.value.message
        assert caught.value.component == COMPONENT
        assert caught.value.field_path == "fixed"

    def test_it_is_fine_where_it_does_not_exist(self) -> None:
        axes = [GridAxis(parameter="kind", values=("a", "c"))]

        points = build(makeConditionalProblem(), axes, {"x": 0.5}, unset=frozenset({"extra"}))

        assert len(points) == 2
        assert all("extra" not in point for point in points)

    def test_the_encoder_alone_would_have_made_up_the_midpoint(self) -> None:
        # The reason the refusal exists: with no value for `extra`, the encoder writes 0.5.
        problem = makeConditionalProblem()
        encoder = SearchSpaceEncoder(problem.search_space, RuntimeConfig())

        decoded = encoder.decode(encoder.encodeParameters({"kind": "b", "x": 0.5}))

        assert decoded["extra"] == 0.5
