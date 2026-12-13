"""`gatherParticipants` with a surrogate of another choice (roadmap task P7-11).

An analysis reads a model, and a study can fit one that is not its policy's. The check of an
analysis must then be run against that surrogate and not against the policy's own, or a policy
with an exact GP would vouch for an analysis that runs on a classifier. Nothing here is a
fake: the policy is the real composed policy and random search, and the surrogates are the real
exact GP and the real variational classifier, which differ in exactly the tag that matters
(`posterior:gaussian`, which only the exact GP supports).
"""

from __future__ import annotations

from typing import Any

import pytest
from resolution_cases import composed, maximize, problemOf

import planexs.surrogates  # noqa: F401
from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.KindTable import KindTable
from planexs.core.Participant import Participant
from planexs.core.resolveComponent import resolveComponent
from planexs.core.ResolvedComponent import ResolvedComponent
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.policies.gatherParticipants import gatherParticipants
from planexs.policies.policyRegistry import policyRegistry
from planexs.surrogates.surrogateRegistry import surrogateRegistry

ENCODER = EncoderConfig()
RANDOM = {"type": "random_policy_v1", "design": {"type": "sobol_v1", "n_points": 4}}
GP = {"type": "single_task_gp_v1"}
MATERN_GP = {"type": "single_task_gp_v1", "kernel": {"type": "matern_v1", "nu": 1.5}}
CLASSIFIER = {"type": "variational_gp_classifier_v1"}


def policyOf(data: dict[str, Any]) -> ResolvedComponent[ComponentEntry]:
    """The policy that `data` configures, resolved through the real policy registry."""
    return resolveComponent(policyRegistry(), data)


def surrogateOf(data: dict[str, Any]) -> ResolvedComponent[ComponentEntry]:
    """The surrogate that `data` configures, resolved through the real surrogate registry."""
    return resolveComponent(surrogateRegistry(), data)


def labels(participants: list[Participant]) -> list[str]:
    """Who the participants are, in order."""
    return [participant.label for participant in participants]


def gather(
    policy: dict[str, Any], surrogate: dict[str, Any] | None = None
) -> list[Participant]:
    """The participants of a study over one real and one continuous outcome."""
    return gatherParticipants(
        problemOf(),
        maximize(),
        policyOf(policy),
        encoder=ENCODER,
        surrogate=None if surrogate is None else surrogateOf(surrogate),
    )


class TestWithNoSurrogateGiven:
    def test_the_participants_are_what_they_were_before_the_argument_existed(self) -> None:
        explicit = gather(composed())
        implicit = gatherParticipants(
            problemOf(), maximize(), policyOf(composed()), encoder=ENCODER
        )

        assert labels(explicit) == labels(implicit)
        assert [(p.needs, p.supports) for p in explicit] == [
            (p.needs, p.supports) for p in implicit
        ]

    def test_the_policys_own_surrogate_and_what_it_holds_take_part(self) -> None:
        assert "surrogate 'single_task_gp_v1'" in labels(gather(composed()))
        assert any(label.startswith("fitter ") for label in labels(gather(composed())))


class TestASurrogateOfAnotherChoice:
    def test_it_takes_the_place_of_the_policys_own_surrogate(self) -> None:
        found = labels(gather(composed(), CLASSIFIER))

        assert "surrogate 'variational_gp_classifier_v1'" in found
        assert "surrogate 'single_task_gp_v1'" not in found

    def test_what_the_policys_surrogate_holds_goes_with_it(self) -> None:
        # The exact GP holds a Gaussian likelihood, an outcome transform and a MAP fitter. The
        # classifier holds a kernel and a variational fitter, and no likelihood component (the
        # Bernoulli likelihood is its identity, not a field). None of the GP's three may
        # remain, and the classifier's fitter takes the place of the GP's.
        found = labels(gather(composed(), CLASSIFIER))

        assert "likelihood 'gaussian_v1'" not in found
        assert "outcome_transform 'standardize_v1'" not in found
        assert "fitter 'map_v1'" not in found
        assert "fitter 'variational_elbo_v1'" in found

    def test_the_other_components_of_the_policy_stay(self) -> None:
        found = labels(gather(composed(), CLASSIFIER))

        assert "design 'sobol_v1'" in found
        assert "acquisition 'qlog_nei_v1'" in found
        assert "acquisition_optimizer 'botorch_mixed_v1'" in found

    def test_it_comes_after_the_components_of_the_policy_with_its_own_after_it(self) -> None:
        found = labels(gather(composed(), MATERN_GP))

        assert found.index("acquisition_optimizer 'botorch_mixed_v1'") < found.index(
            "surrogate 'single_task_gp_v1'"
        )
        assert found.index("surrogate 'single_task_gp_v1'") < found.index("kernel 'matern_v1'")

    def test_the_policys_kernel_is_replaced_with_the_surrogate_that_held_it(self) -> None:
        # The policy's GP has the engine's default kernel; the given one has a Matern kernel.
        found = labels(gather(composed(), MATERN_GP))

        assert "kernel 'matern_v1'" in found
        assert "kernel 'botorch_default_v1'" not in found

    def test_the_participants_of_a_given_surrogate_have_the_tags_of_their_entries(
        self,
    ) -> None:
        participants = {p.label: p for p in gather(composed(), CLASSIFIER)}
        entry = surrogateRegistry().lookup("variational_gp_classifier_v1")

        taking = participants["surrogate 'variational_gp_classifier_v1'"]
        assert (taking.needs, taking.supports) == (entry.needs, entry.supports)

    def test_the_policys_tags_do_not_stand_in_for_the_given_surrogates(self) -> None:
        # The point of the argument. The exact GP supports `posterior:gaussian` and the
        # classifier does not, so with the classifier given nobody supports it any more.
        gp_supports = surrogateRegistry().lookup("single_task_gp_v1").supports
        classifier_supports = (
            surrogateRegistry().lookup("variational_gp_classifier_v1").supports
        )
        assert "posterior:gaussian" in gp_supports
        assert "posterior:gaussian" not in classifier_supports

        def supported(participants: list[Participant]) -> set[str]:
            return {tag for p in participants for tag in p.supports}

        assert "posterior:gaussian" in supported(gather(composed()))
        assert "posterior:gaussian" not in supported(gather(composed(), CLASSIFIER))

    def test_a_given_surrogate_does_not_change_what_the_problem_and_goal_contribute(
        self,
    ) -> None:
        without = {p.label: p for p in gather(composed())}
        given = {p.label: p for p in gather(composed(), CLASSIFIER)}

        for label in ("problem", "goal 'optimize_v1'", "policy 'composed_v1'"):
            assert (given[label].needs, given[label].supports) == (
                without[label].needs,
                without[label].supports,
            )


class TestAPolicyWithNoSurrogate:
    def test_random_search_has_none_to_replace_so_the_given_one_is_added(self) -> None:
        found = labels(gather(RANDOM, GP))

        assert found[:4] == [
            "problem",
            "goal 'optimize_v1'",
            "policy 'random_policy_v1'",
            "design 'sobol_v1'",
        ]
        assert "surrogate 'single_task_gp_v1'" in found

    def test_without_one_given_it_has_no_surrogate_participant_at_all(self) -> None:
        assert not any(label.startswith("surrogate ") for label in labels(gather(RANDOM)))


class TestTwoComponentsOfOneKindThatAreEqual:
    def test_only_the_policys_surrogate_is_left_out_not_an_equal_component_elsewhere(
        self,
    ) -> None:
        # Components are told apart by identity: the policy's design is a `sobol_v1` and the
        # same registered name could be nested elsewhere. Replacing the surrogate must not
        # drop anything that is merely equal to something inside it.
        found = labels(gather(composed(), GP))

        assert found.count("surrogate 'single_task_gp_v1'") == 1
        assert found.count("design 'sobol_v1'") == 1
        assert found.count("fitter 'map_v1'") == 1


@pytest.mark.parametrize("kind", ["surrogate", "fitter", "likelihood", "kernel"])
def test_the_kinds_of_the_given_surrogate_are_all_defined(kind: str) -> None:
    assert kind in KindTable.default().kinds()
