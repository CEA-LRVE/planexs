"""Registration, capability tags and compatibility of `log_ei_v1` (roadmap task P5-02,
specification 5.12, 10.6).

The tags of an entry are a promise (specification 10.6): what it needs is what it reads, and
what it supports is what it does. The first class checks the declaration, the second the
compatibility check that is built on it, with the real entries of the registry next to the
other participants of a study.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import pytest
from objective_fakes import makeGoalOf

import planexs.acquisition  # noqa: F401  (registers the acquisitions)
from planexs.acquisition.acquisitionRegistry import acquisitionRegistry
from planexs.acquisition.LogEIBuilder import LogEIBuilder
from planexs.acquisition.LogEIConfig import LogEIConfig
from planexs.core.checkCompatibility import checkCompatibility
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.DeclaredParticipant import DeclaredParticipant
from planexs.goals.LevelSetGoal import LevelSetGoal
from planexs.goals.LevelSetGoalConfig import LevelSetGoalConfig

ENTRY = acquisitionRegistry().lookup("log_ei_v1")


class TestTheEntry:
    def test_it_is_registered_in_the_acquisition_registry(self) -> None:
        assert "log_ei_v1" in acquisitionRegistry()
        assert acquisitionRegistry().kind == "acquisition"

    def test_it_holds_the_class_its_schema_and_a_one_line_description(self) -> None:
        assert ENTRY.name == "log_ei_v1"
        assert ENTRY.config_schema is LogEIConfig
        assert ENTRY.description.splitlines() == [ENTRY.description]
        assert "expected improvement" in ENTRY.description

    def test_it_is_built_by_the_class_from_its_configuration(self) -> None:
        config = LogEIConfig(incumbent="best_posterior_mean")

        builder = ENTRY.builder(config)

        assert type(builder) is LogEIBuilder
        assert builder.config is config

    def test_it_needs_a_single_objective_optimize_goal_and_a_gaussian_posterior(self) -> None:
        assert ENTRY.needs == frozenset(
            {"goal:optimize", "objectives:single", "posterior:gaussian"}
        )

    def test_it_supports_differentiability_and_nothing_else(self) -> None:
        assert ENTRY.supports == frozenset({"acquisition:differentiable"})

    @pytest.mark.parametrize("tag", ["pending:supported", "outcome_constraints:supported"])
    def test_it_does_not_declare_what_it_cannot_do(self, tag: str) -> None:
        # An analytic function cannot take pending points into account, and it enforces no
        # limit on observed outcomes: a declaration of either would be a lie.
        assert tag not in ENTRY.supports

    def test_every_tag_it_declares_is_in_the_vocabulary(self) -> None:
        vocabulary = acquisitionRegistry().vocabulary

        for tag in ENTRY.needs | ENTRY.supports:
            assert tag in vocabulary

    def test_it_needs_no_reference_set(self) -> None:
        assert LogEIBuilder.needs_reference_points is False
        assert LogEIBuilder(LogEIConfig()).referencePointCount() == 0


class TestPopulation:
    """A decorated component is registered only when its module has been imported, so the
    package imports it (specification 5.12).
    """

    @staticmethod
    def run(program: str) -> list[str]:
        result = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stderr
        return result.stdout.split()

    def test_importing_the_package_registers_the_acquisition(self) -> None:
        program = (
            "import planexs.acquisition\n"
            "from planexs.acquisition.acquisitionRegistry import acquisitionRegistry\n"
            "print('log_ei_v1' in acquisitionRegistry())\n"
        )

        assert self.run(program) == ["True"]

    def test_importing_a_module_of_the_package_registers_it_too(self) -> None:
        program = (
            "from planexs.acquisition.observedOutcomes import observedOutcomes\n"
            "from planexs.acquisition.acquisitionRegistry import acquisitionRegistry\n"
            "print('log_ei_v1' in acquisitionRegistry())\n"
        )

        assert self.run(program) == ["True"]


def gaussianSurrogate(*tags: str) -> DeclaredParticipant:
    """A stand-in for a surrogate whose posterior has the given tags (a Gaussian one by
    default).
    """
    supported = frozenset(tags or ("posterior:gaussian", "posterior:marginal_normal"))
    return DeclaredParticipant(label="surrogate 'gp_v1'", supports=supported)


def participantOf(name: str) -> DeclaredParticipant:
    """A registered acquisition, as a participant of the check."""
    return DeclaredParticipant.fromEntry("acquisition", acquisitionRegistry().lookup(name))


def participants(goal: Any, surrogate: DeclaredParticipant, acquisition: str) -> list[Any]:
    """The goal, the surrogate and the acquisition that a study is made of."""
    return [goal, surrogate, participantOf(acquisition)]


class TestCompatibility:
    def test_it_is_compatible_with_a_one_objective_goal_and_a_gaussian_surrogate(self) -> None:
        goal = makeGoalOf({"y": "maximize"})

        checkCompatibility(participants(goal, gaussianSurrogate(), "log_ei_v1"))

    def test_it_is_compatible_with_a_weighted_goal_that_makes_one_objective_of_several(
        self,
    ) -> None:
        goal = makeGoalOf({"y": "maximize", "c": "minimize"}, weights={"y": 1.0, "c": 2.0})

        checkCompatibility(participants(goal, gaussianSurrogate(), "log_ei_v1"))

    def test_a_goal_with_outcome_constraints_fails_and_names_an_entry_that_works(self) -> None:
        goal = makeGoalOf({"y": "maximize"}, constraints=[("c", ">=", 1.0)])

        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility(participants(goal, gaussianSurrogate(), "log_ei_v1"))

        lines = caught.value.message.splitlines()
        assert "1 need is not met" in lines[0]
        assert lines[1].startswith("Need 'outcome_constraints:supported'")
        assert lines[2].strip() == "needed by: goal 'optimize_v1'"
        # The entries that enforce limits on outcomes are the ones the message points to.
        assert lines[3].strip().startswith("supported by: ")
        assert "acquisition 'qlog_nei_v1'" in lines[3]
        assert "acquisition 'log_ei_v1'" not in lines[3]
        assert caught.value.suggestion

    def test_the_entry_that_the_message_names_does_pass_the_check(self) -> None:
        goal = makeGoalOf({"y": "maximize"}, constraints=[("c", ">=", 1.0)])

        checkCompatibility(participants(goal, gaussianSurrogate(), "qlog_nei_v1"))

    def test_a_goal_with_several_outcomes_and_no_weights_fails_on_the_single_objective(
        self,
    ) -> None:
        goal = makeGoalOf({"y": "maximize", "c": "minimize"})

        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility(participants(goal, gaussianSurrogate(), "log_ei_v1"))

        message = caught.value.message
        assert "Need 'objectives:single'" in message
        assert "needed by: acquisition 'log_ei_v1'" in message

    def test_a_goal_that_does_not_optimize_fails_on_the_goal_type(self) -> None:
        goal = LevelSetGoal(LevelSetGoalConfig(outcome="y", level=2.0))

        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility(participants(goal, gaussianSurrogate(), "log_ei_v1"))

        message = caught.value.message
        assert "Need 'goal:optimize'" in message
        assert "needed by: acquisition 'log_ei_v1'" in message
        assert "supported by: goal 'optimize_v1'" in message

    def test_a_surrogate_whose_posterior_is_not_gaussian_fails_on_the_posterior(self) -> None:
        classifier = gaussianSurrogate(
            "posterior:latent_gaussian", "posterior:marginal_normal"
        )
        goal = makeGoalOf({"y": "maximize"})

        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility(participants(goal, classifier, "log_ei_v1"))

        assert "Need 'posterior:gaussian'" in caught.value.message
        assert "needed by: acquisition 'log_ei_v1'" in caught.value.message

    def test_every_unmet_need_is_reported_together(self) -> None:
        goal = makeGoalOf({"y": "maximize", "c": "minimize"}, constraints=[("t", "<=", 9.0)])
        classifier = gaussianSurrogate("posterior:latent_gaussian")

        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility(participants(goal, classifier, "log_ei_v1"))

        message = caught.value.message
        assert "3 needs are not met" in message
        for tag in (
            "objectives:single",
            "outcome_constraints:supported",
            "posterior:gaussian",
        ):
            assert f"Need '{tag}'" in message
