"""Unit tests for the seven active-learning acquisitions of the engine, their builders and what
they declare (roadmap task P5-10, specification 5.8, 3.5, 10.9, FR21).

The acceptance tests of the task: each entry builds the acquisition for a toy surrogate (a
fully Bayesian model, since that is what these functions read), and the needs that an entry
declares are tested (an entry that needs a mixture posterior fails the compatibility check
against the classifier surrogate and against the exact GP). The rest tests what the
registration says, what the builder reads from the goal and the surrogate and what it
refuses, the pending points and the batches, what reaches the engine from the
configuration, and the randomness: the generator of the build decides the samples and the
test points, and the global generator is not used.
Which classes of the installed BoTorch are active-learning acquisitions, and which of them are
registered, is tested too: a release of BoTorch that adds one makes that test fail.
"""

from __future__ import annotations

import inspect
import subprocess
import sys
from typing import Any

import pytest
import torch
from active_learning_entries import ENTRIES, NAMES, NEEDS, Entry
from botorch.acquisition.acquisition import AcquisitionFunction
from botorch.utils.transforms import is_fully_bayesian
from botorch_community.utils.stat_dist import mvn_hellinger_distance, mvn_kl_divergence
from toy_fully_bayesian_surrogates import makeFullyBayesianSurrogate
from toy_surrogates import (
    CONSTRAINED,
    OBJECTIVE,
    candidates,
    makeExploreContext,
    makeSurrogateOf,
    makeToyContext,
    makeToySurrogate,
)

import planexs.acquisition
import planexs.acquisition as acquisition_package
import planexs.goals
import planexs.surrogates  # noqa: F401
from planexs.acquisition.AbstractAcquisitionBuilder import AbstractAcquisitionBuilder
from planexs.acquisition.AcquisitionBuildContext import AcquisitionBuildContext
from planexs.acquisition.AcquisitionContextError import AcquisitionContextError
from planexs.acquisition.acquisitionRegistry import acquisitionRegistry
from planexs.acquisition.drawSeed import drawSeed
from planexs.core.checkCompatibility import checkCompatibility
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ConfigError import ConfigError
from planexs.core.DeclaredParticipant import DeclaredParticipant
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.encoding.torch_runtime import torchGenerator
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig
from planexs.goals.LevelSetGoal import LevelSetGoal
from planexs.goals.LevelSetGoalConfig import LevelSetGoalConfig
from planexs.surrogates.surrogateRegistry import surrogateRegistry

#: Data on the left of the space only: the right of it is unexplored.
OBSERVED_LEFT = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)

#: Places of the toy space: at an observation of the left-hand data, and in the unexplored
#: part.
AT_OBSERVATION = 0.1
UNEXPLORED = 0.75


#: The entry whose weight between its two terms is tuned with the global generator.
HIPE = "hyperparameter_informed_predictive_exploration_v1"

#: The entries that take the pending points of the context.
WITH_PENDING = [e for e in ENTRIES if "pending:supported" in e.supports]

#: The entries whose samples come from a sampler that the builder seeds, and that call nothing
#: of the global generator.
SEEDED_SAMPLERS = [e for e in ENTRIES if e.samples and e.name != HIPE]

#: The entries that call nothing of the global generator.
NOT_HIPE = [e for e in ENTRIES if e.name != HIPE]


def entryId(entry: Entry) -> str:
    return entry.name


@pytest.fixture(params=ENTRIES, ids=NAMES)
def entry(request: pytest.FixtureRequest) -> Entry:
    return request.param  # type: ignore[no-any-return]


def contextOf(
    pending: float | None = None, seed: int = 7, observed: tuple[float, ...] | None = None
) -> AcquisitionBuildContext:
    """The build context of an explore goal over the toy fully Bayesian surrogate."""
    surrogate = (
        makeFullyBayesianSurrogate()
        if observed is None
        else makeFullyBayesianSurrogate(observed)
    )
    points = None if pending is None else torch.tensor([[pending]], dtype=torch.double)
    return makeExploreContext(surrogate, pending_points=points, seed=seed)


def build(entry: Entry, context: AcquisitionBuildContext, **settings: Any) -> Any:
    """The native function of an entry for a context, with the quick settings of the entry
    unless the test gives its own."""
    config = entry.config(**{**entry.quick, **settings})
    return entry.builder(config).build(context)


def scores(entry: Entry, context: AcquisitionBuildContext, *places: float) -> list[float]:
    """The acquisition value of each place, for a context."""
    function = build(entry, context)
    return [float(value) for value in function(candidates(*places)).detach()]


class TestTheRegistration:
    def test_it_is_registered_in_the_acquisition_registry(self, entry: Entry) -> None:
        registered = acquisitionRegistry().lookup(entry.name)

        assert registered.builder == entry.builder.fromConfig
        assert registered.config_schema is entry.config
        assert issubclass(entry.builder, AbstractAcquisitionBuilder)
        assert registered.description.strip()

    def test_the_description_is_one_sentence_that_says_what_it_is_for(
        self, entry: Entry
    ) -> None:
        description = acquisitionRegistry().lookup(entry.name).description

        assert description.endswith(".")
        assert "Bayesian" in description

    def test_it_needs_a_mixture_posterior_and_an_explore_goal(self, entry: Entry) -> None:
        assert acquisitionRegistry().lookup(entry.name).needs == NEEDS

    def test_it_declares_what_it_supports(self, entry: Entry) -> None:
        assert acquisitionRegistry().lookup(entry.name).supports == entry.supports

    def test_it_needs_no_reference_set(self, entry: Entry) -> None:
        # The test points of the three that have them are drawn by the builder, from the
        # encoder, and the others have none.
        builder = entry.builder(entry.config())

        assert builder.needs_reference_points is False
        assert builder.referencePointCount() == 0

    def test_only_query_by_committee_does_not_take_pending_points(self) -> None:
        without = [e.name for e in ENTRIES if "pending:supported" not in e.supports]

        assert without == ["bayesian_query_by_committee_v1"]

    def test_every_entry_is_differentiable(self, entry: Entry) -> None:
        assert "acquisition:differentiable" in entry.supports

    def test_the_seven_are_registered_once_each(self) -> None:
        names = acquisitionRegistry().names()

        assert len(NAMES) == 7
        assert len(set(NAMES)) == 7
        for name in NAMES:
            assert names.count(name) == 1


def activeLearningClasses() -> dict[str, type]:
    """The acquisition functions of the active-learning modules of the installed BoTorch and of
    its community package, by name."""
    import botorch_community.acquisition.bayesian_active_learning as community
    from botorch.acquisition import active_learning, bayesian_active_learning

    found: dict[str, type] = {}
    for module in (active_learning, bayesian_active_learning, community):
        for name, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ == module.__name__ and issubclass(cls, AcquisitionFunction):
                found[name] = cls
    return found


#: The classes of those modules that no entry of this task builds, and why.
NOT_REGISTERED = {
    "FullyBayesianAcquisitionFunction": "the abstract base of the fully Bayesian "
    "acquisitions, not an acquisition on its own",
    "qNegIntegratedPosteriorVariance": "built by the entry 'neg_integrated_variance_v1' that "
    "roadmap task P5-06 registered",
    "PairwiseMCPosteriorVariance": "reads a pairwise preference model (a GP over "
    "comparisons), and no surrogate of planexs is one",
}


class TestTheClassesOfTheEngine:
    """Done when: the report lists the classes found and the entries registered. A release of
    BoTorch that adds an active-learning class makes this fail, until the class is registered
    or is listed with the reason that it is not."""

    def test_every_class_found_is_registered_or_listed_with_its_reason(self) -> None:
        found = set(activeLearningClasses())
        registered = {entry.engine.__name__ for entry in ENTRIES}

        assert found == registered | set(NOT_REGISTERED)

    def test_the_two_classes_that_the_task_names_exist(self) -> None:
        found = activeLearningClasses()

        assert "qBayesianActiveLearningByDisagreement" in found
        assert "qStatisticalDistanceActiveLearning" in found

    def test_the_statistical_distance_variant_lives_in_the_community_package(self) -> None:
        found = activeLearningClasses()

        assert found["qStatisticalDistanceActiveLearning"].__module__.startswith(
            "botorch_community."
        )
        assert found["qBayesianActiveLearningByDisagreement"].__module__.startswith("botorch.")

    def test_every_engine_class_is_a_fully_bayesian_acquisition(self, entry: Entry) -> None:
        from botorch.acquisition.bayesian_active_learning import (
            FullyBayesianAcquisitionFunction,
        )

        assert issubclass(entry.engine, FullyBayesianAcquisitionFunction)
        assert entry.engine.__module__.split(".")[0] in {"botorch", "botorch_community"}

    def test_the_reasons_are_given_for_every_class_that_is_not_registered(self) -> None:
        for name, reason in NOT_REGISTERED.items():
            assert reason.strip(), name


class TestBuildingForTheToySurrogate:
    """Done when: each entry has a test that builds the acquisition for a toy surrogate."""

    def test_it_builds_the_function_of_the_engine_for_the_model_of_the_surrogate(
        self, entry: Entry
    ) -> None:
        context = contextOf()

        function = build(entry, context)

        assert type(function) is entry.engine
        assert function.model is context.surrogate.model
        assert is_fully_bayesian(function.model)

    def test_it_scores_a_batch_of_single_point_candidates_to_finite_values(
        self, entry: Entry
    ) -> None:
        function = build(entry, contextOf())

        value = function(candidates(0.1, 0.5, 0.95))

        assert value.shape == (3,)
        assert torch.isfinite(value).all()

    def test_the_score_has_a_finite_gradient_in_the_candidate(self, entry: Entry) -> None:
        function = build(entry, contextOf())
        batch = candidates(0.1, 0.5, 0.95).clone().requires_grad_(True)

        function(batch).sum().backward()

        assert batch.grad is not None
        assert batch.grad.shape == batch.shape
        assert torch.isfinite(batch.grad).all()
        assert bool((batch.grad != 0).any())

    def test_a_batch_of_two_points_is_scored_as_a_whole(self, entry: Entry) -> None:
        function = build(entry, contextOf())
        pairs = torch.tensor([[[0.1], [0.6]], [[0.3], [0.95]]], dtype=torch.double)

        value = function(pairs)

        assert value.shape == (2,)
        assert torch.isfinite(value).all()
        if entry.scores_batches:
            assert bool((value > 1e-6).all())

    def test_the_same_context_gives_the_same_scores(self, entry: Entry) -> None:
        torch.manual_seed(0)
        first = scores(entry, contextOf(seed=7), 0.1, 0.5, 0.95)
        torch.manual_seed(0)
        second = scores(entry, contextOf(seed=7), 0.1, 0.5, 0.95)

        assert first == second

    def test_the_builder_can_build_again_from_the_same_configuration(
        self, entry: Entry
    ) -> None:
        builder = entry.builder(entry.config(**entry.quick))

        first = builder.build(contextOf())
        second = builder.build(contextOf())

        assert first is not second
        assert type(first) is type(second) is entry.engine

    def test_the_default_settings_build_too(self, entry: Entry) -> None:
        function = entry.builder(entry.config()).build(contextOf())

        assert type(function) is entry.engine


class TestWhatTheScoreMeans:
    """No direction: the score is high where the model is unsure."""

    @pytest.mark.parametrize(
        "name",
        [name for name in NAMES if name != "conditional_hyperparameter_information_gain_v1"],
    )
    def test_the_unexplored_part_scores_above_an_observation(self, name: str) -> None:
        # The conditional hyperparameter information gain is the helper that tunes HIPE and
        # has no such ordering on the toy model; the others rank the unexplored part first.
        entry = next(e for e in ENTRIES if e.name == name)
        context = contextOf(observed=OBSERVED_LEFT)

        at_observation, unexplored = scores(entry, context, AT_OBSERVATION, UNEXPLORED)

        assert unexplored > at_observation

    def test_the_two_distance_metrics_score_differently(self) -> None:
        entry = next(e for e in ENTRIES if e.name == "statistical_distance_active_learning_v1")

        hellinger = scores(entry, contextOf(), 0.1, 0.5)
        function = build(entry, contextOf(), distance_metric="kl_divergence")
        kl_divergence = [float(v) for v in function(candidates(0.1, 0.5)).detach()]

        assert hellinger != kl_divergence
        assert all(value > 0 for value in kl_divergence)


class TestPendingPointsAndBatches:
    @pytest.mark.parametrize("entry", WITH_PENDING, ids=entryId)
    def test_the_pending_points_reach_the_engine_and_change_the_score(
        self, entry: Entry
    ) -> None:
        without = build(entry, contextOf())
        with_pending = build(entry, contextOf(pending=0.3))

        assert without.X_pending is None
        assert torch.equal(with_pending.X_pending, torch.tensor([[0.3]], dtype=torch.double))
        base = without(candidates(0.1, 0.5, 0.95))
        changed = with_pending(candidates(0.1, 0.5, 0.95))
        assert not torch.allclose(base, changed, rtol=1e-6, atol=0.0)

    def test_a_pending_point_lowers_the_score_of_the_candidate_next_to_it(self) -> None:
        # The variance of two points that are close together is nearly the variance of one,
        # so a point next to a pending one adds less than a point far from it.
        entry = next(e for e in ENTRIES if e.name == "bayesian_variance_reduction_v1")
        context = contextOf(pending=0.6, observed=OBSERVED_LEFT)

        near, far = scores(entry, context, 0.61, 0.95)

        assert near < far

    def test_query_by_committee_does_not_pass_the_pending_points_on(self) -> None:
        # With the pending point the engine would score every candidate as rounding noise, so
        # the builder does not hand it over: the score is the one of the candidate alone.
        entry = next(e for e in ENTRIES if e.name == "bayesian_query_by_committee_v1")
        without = build(entry, contextOf())
        with_pending = build(entry, contextOf(pending=0.3))

        assert with_pending.X_pending is None
        batch = candidates(0.1, 0.5, 0.95)
        assert torch.equal(without(batch), with_pending(batch))

    def test_query_by_committee_scores_a_batch_as_rounding_noise_and_one_point_as_a_score(
        self,
    ) -> None:
        # Why it is one point at a time: the engine's determinant of a rank-one matrix.
        entry = next(e for e in ENTRIES if e.name == "bayesian_query_by_committee_v1")
        function = build(entry, contextOf())
        single = function(candidates(0.5))
        pair = function(torch.tensor([[[0.4], [0.6]]], dtype=torch.double))

        assert float(single) > 1e-4
        assert float(pair) < 1e-12


class TestTheRandomness:
    """The generator of the build decides the samples and the test points; the global generator
    is not used by the build (specification 3.7)."""

    def test_building_does_not_use_the_global_generator(self, entry: Entry) -> None:
        context = contextOf()
        state = torch.get_rng_state()

        build(entry, context)

        assert torch.equal(state, torch.get_rng_state())

    def test_only_the_entries_with_samples_or_test_points_draw_from_the_generator(
        self, entry: Entry
    ) -> None:
        context = contextOf()
        before = context.generator.get_state()

        build(entry, context)

        drew = not torch.equal(before, context.generator.get_state())
        assert drew == (entry.samples or entry.draws_test_points)

    def test_another_generator_seed_gives_other_scores_where_the_build_draws(
        self, entry: Entry
    ) -> None:
        first = scores(entry, contextOf(seed=7), 0.1, 0.5, 0.95)
        second = scores(entry, contextOf(seed=8), 0.1, 0.5, 0.95)

        if entry.samples or entry.draws_test_points:
            assert first != second
        else:
            assert first == second

    @pytest.mark.parametrize("entry", SEEDED_SAMPLERS, ids=entryId)
    def test_the_scores_of_the_entries_with_a_sampler_do_not_depend_on_the_global_generator(
        self, entry: Entry
    ) -> None:
        results = []
        for seed in (1, 2):
            function = build(entry, contextOf())
            torch.manual_seed(seed)
            results.append(function(candidates(0.1, 0.5, 0.95)))

        assert torch.equal(results[0], results[1])

    def test_hyperparameter_informed_exploration_tunes_its_weight_with_the_global_generator(
        self,
    ) -> None:
        # Documented limit: the engine draws the points that it tunes the weight of its two
        # terms over from the global generator and keeps the weight, so the first call
        # advances that generator and the later ones do not. The builder cannot seed it.
        entry = next(e for e in ENTRIES if e.name == HIPE)
        function = build(entry, contextOf())

        before = torch.get_rng_state()
        function(candidates(0.1, 0.5))
        after_first = torch.get_rng_state()
        function(candidates(0.2, 0.6))
        after_second = torch.get_rng_state()

        assert not torch.equal(before, after_first)
        assert torch.equal(after_first, after_second)

    @pytest.mark.parametrize("entry", NOT_HIPE, ids=entryId)
    def test_the_other_entries_leave_the_global_generator_alone_when_called(
        self, entry: Entry
    ) -> None:
        function = build(entry, contextOf())
        state = torch.get_rng_state()

        function(candidates(0.1, 0.5, 0.95))

        assert torch.equal(state, torch.get_rng_state())


class TestWhatReachesTheEngine:
    """The settings of the configuration, and the draws of the generator, in the function."""

    @staticmethod
    def engineOf(name: str, **settings: Any) -> Any:
        entry = next(e for e in ENTRIES if e.name == name)
        return build(entry, contextOf(), **settings)

    def test_bald_gets_a_sampler_of_the_configured_size_seeded_from_the_generator(
        self,
    ) -> None:
        function = self.engineOf("bald_v1", n_samples=24)

        assert function.sampler.sample_shape == torch.Size([24])
        assert function.sampler.seed == drawSeed(torchGenerator(7, RuntimeConfig()))

    def test_bald_samples_512_times_by_default(self) -> None:
        entry = next(e for e in ENTRIES if e.name == "bald_v1")

        function = entry.builder(entry.config()).build(contextOf())

        assert function.sampler.sample_shape == torch.Size([512])

    @pytest.mark.parametrize(
        "name",
        [
            "expected_predictive_information_gain_v1",
            "conditional_hyperparameter_information_gain_v1",
            "hyperparameter_informed_predictive_exploration_v1",
        ],
    )
    def test_the_test_set_is_drawn_from_the_encoder_with_the_first_seed_of_the_generator(
        self, name: str
    ) -> None:
        context = contextOf()
        expected = context.encoder.sampleEncoded(
            12, seed=drawSeed(torchGenerator(7, RuntimeConfig()))
        )

        function = build(next(e for e in ENTRIES if e.name == name), context, n_points=12)

        assert function.mc_points.shape == (12, 1)
        assert function.mc_points.dtype == torch.double
        assert torch.equal(function.mc_points, expected)

    def test_the_predictive_information_gain_tests_over_512_points_by_default(self) -> None:
        entry = next(e for e in ENTRIES if e.name == "expected_predictive_information_gain_v1")

        function = entry.builder(entry.config()).build(contextOf())

        assert function.mc_points.shape == (512, 1)

    @pytest.mark.parametrize(
        "name",
        [
            "conditional_hyperparameter_information_gain_v1",
            "hyperparameter_informed_predictive_exploration_v1",
        ],
    )
    def test_the_sampler_is_seeded_with_the_second_seed_of_the_generator(
        self, name: str
    ) -> None:
        # The test points take the first seed and the sampler the next one, so that the two
        # are not the same stream.
        generator = torchGenerator(7, RuntimeConfig())
        drawSeed(generator)
        second = drawSeed(generator)

        function = self.engineOf(name, n_samples=20)

        assert function.sampler.sample_shape == torch.Size([20])
        assert function.sampler.seed == second

    def test_hyperparameter_informed_exploration_gets_the_unit_bounds_and_the_tuning_count(
        self,
    ) -> None:
        function = self.engineOf(
            "hyperparameter_informed_predictive_exploration_v1", beta_tuning_samples=5
        )

        assert torch.equal(function.bounds, torch.tensor([[0.0], [1.0]], dtype=torch.double))
        assert function.num_beta_tuning_samples == 5

    def test_hyperparameter_informed_exploration_tunes_over_32_points_by_default(self) -> None:
        entry = next(e for e in ENTRIES if e.name == HIPE)

        function = entry.builder(entry.config()).build(contextOf())

        assert function.num_beta_tuning_samples == 32
        assert function.sampler.sample_shape == torch.Size([128])
        assert function.mc_points.shape == (512, 1)

    @pytest.mark.parametrize(
        ("metric", "distance"),
        [("hellinger", mvn_hellinger_distance), ("kl_divergence", mvn_kl_divergence)],
    )
    def test_the_statistical_distance_gets_the_configured_metric(
        self, metric: str, distance: Any
    ) -> None:
        function = self.engineOf(
            "statistical_distance_active_learning_v1", distance_metric=metric
        )

        assert function.distance is distance

    def test_the_statistical_distance_uses_the_hellinger_distance_by_default(self) -> None:
        entry = next(e for e in ENTRIES if e.name == "statistical_distance_active_learning_v1")

        function = entry.builder(entry.config()).build(contextOf())

        assert function.distance is mvn_hellinger_distance


class TestWhatTheBuilderRefuses:
    """Each entry reads the goal and the model through one check, so each refuses the same."""

    def test_a_model_that_is_not_fully_bayesian_is_refused_before_the_engine_sees_it(
        self, entry: Entry
    ) -> None:
        surrogate = makeSurrogateOf({OBJECTIVE: lambda x: torch.sin(3.0 * x)})
        context = makeExploreContext(surrogate)
        before = context.generator.get_state()

        with pytest.raises(AcquisitionContextError, match="fully Bayesian") as caught:
            build(entry, context)

        assert f"acquisition '{entry.name}'" in str(caught.value)
        assert caught.value.field_path == "surrogate.model"
        assert torch.equal(before, context.generator.get_state())

    def test_a_goal_that_does_not_explore_is_refused(self, entry: Entry) -> None:
        context = makeToyContext(
            makeFullyBayesianSurrogate(), {"outcomes": {OBJECTIVE: "maximize"}}
        )

        with pytest.raises(ConfigError, match="explore") as caught:
            build(entry, context)

        assert f"acquisition '{entry.name}'" in str(caught.value)

    def test_an_explore_goal_of_several_outcomes_is_refused(self, entry: Entry) -> None:
        context = makeExploreContext(makeToySurrogate())

        with pytest.raises(ConfigError, match="single outcome") as caught:
            build(entry, context)

        assert caught.value.field_path == "goal.outcomes"
        assert f"acquisition '{entry.name}'" in str(caught.value)

    def test_a_surrogate_of_several_outcomes_is_refused(self, entry: Entry) -> None:
        context = makeExploreContext(makeToySurrogate(), [CONSTRAINED])

        with pytest.raises(AcquisitionContextError, match="only output") as caught:
            build(entry, context)

        assert caught.value.field_path == "surrogate.outcome_names"

    def test_the_error_says_what_to_do(self, entry: Entry) -> None:
        context = makeExploreContext(
            makeSurrogateOf({OBJECTIVE: lambda x: torch.sin(3.0 * x)})
        )

        with pytest.raises(AcquisitionContextError) as caught:
            build(entry, context)

        assert caught.value.suggestion
        assert "posterior:gaussian_mixture" in caught.value.suggestion


class TestThePackage:
    def test_the_package_imports_each_builder_so_that_it_is_registered_on_import(
        self, entry: Entry
    ) -> None:
        module = getattr(acquisition_package, entry.builder.__name__)

        assert module is sys.modules[f"planexs.acquisition.{entry.builder.__name__}"]
        assert getattr(module, entry.builder.__name__) is entry.builder
        assert entry.builder.__name__ in acquisition_package.__all__

    def test_importing_the_package_alone_registers_the_seven_entries(self) -> None:
        program = (
            "import planexs.acquisition\n"
            "from planexs.acquisition.acquisitionRegistry import acquisitionRegistry\n"
            "print(*sorted(acquisitionRegistry().names()))\n"
        )

        result = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, check=False
        )

        assert result.returncode == 0, result.stderr
        assert set(NAMES) <= set(result.stdout.split())

    def test_the_package_pulls_in_no_ax_for_the_community_package(self) -> None:
        program = (
            "import sys\n"
            "import planexs.acquisition\n"
            "print('ax' in sys.modules, 'botorch_community' in sys.modules)\n"
        )

        result = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, check=False
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.split() == ["False", "True"]


class TestTheCompatibilityCheck:
    """Done when: declared needs are tested (an entry that needs a Gaussian posterior fails the
    compatibility check against the classifier surrogate). These seven need a mixture of
    Gaussians, which no surrogate registered so far is, so they fail against both the
    classifier
    and the exact GP, and pass with a surrogate that declares the mixture posterior."""

    @staticmethod
    def acquisitionParticipant(entry: Entry) -> DeclaredParticipant:
        return DeclaredParticipant.fromEntry(
            "acquisition", acquisitionRegistry().lookup(entry.name)
        )

    @staticmethod
    def surrogateParticipant(name: str) -> DeclaredParticipant:
        return DeclaredParticipant.fromEntry("surrogate", surrogateRegistry().lookup(name))

    @staticmethod
    def fullyBayesianParticipant() -> DeclaredParticipant:
        # No fully Bayesian surrogate is registered yet, so the one that supports what these
        # entries need of it is declared here, with the tags that its model would have.
        return DeclaredParticipant(
            label="surrogate 'fully_bayesian_toy_v1'",
            supports=frozenset(
                {"posterior:gaussian_mixture", "posterior:marginal_normal", "outputs:single"}
            ),
        )

    @staticmethod
    def exploreGoal() -> ExploreGoal:
        return ExploreGoal.fromConfig(ExploreGoalConfig())

    def test_an_explore_goal_with_a_mixture_posterior_finds_its_needs_met(
        self, entry: Entry
    ) -> None:
        checkCompatibility(
            [
                self.exploreGoal(),
                self.acquisitionParticipant(entry),
                self.fullyBayesianParticipant(),
            ]
        )

    def test_the_classifier_surrogate_is_refused_for_its_posterior(self, entry: Entry) -> None:
        participants = [
            self.exploreGoal(),
            self.acquisitionParticipant(entry),
            self.surrogateParticipant("variational_gp_classifier_v1"),
        ]

        with pytest.raises(CompatibilityError, match="posterior:gaussian_mixture") as caught:
            checkCompatibility(participants)

        assert f"acquisition '{entry.name}'" in str(caught.value)

    def test_the_exact_gp_is_refused_for_its_posterior(self, entry: Entry) -> None:
        # The exact GP has a Gaussian posterior, which is not a mixture of Gaussians.
        participants = [
            self.exploreGoal(),
            self.acquisitionParticipant(entry),
            self.surrogateParticipant("single_task_gp_v1"),
        ]

        with pytest.raises(CompatibilityError, match="posterior:gaussian_mixture"):
            checkCompatibility(participants)

    def test_an_optimize_goal_is_refused_for_its_kind(self, entry: Entry) -> None:
        from planexs.goals.OptimizeGoal import OptimizeGoal
        from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig

        goal = OptimizeGoal(OptimizeGoalConfig(outcomes={OBJECTIVE: "maximize"}))

        with pytest.raises(CompatibilityError, match="goal:explore"):
            checkCompatibility(
                [goal, self.acquisitionParticipant(entry), self.fullyBayesianParticipant()]
            )

    def test_a_level_set_goal_is_refused_for_its_kind(self, entry: Entry) -> None:
        goal = LevelSetGoal.fromConfig(LevelSetGoalConfig(outcome=OBJECTIVE))

        with pytest.raises(CompatibilityError, match="goal:explore"):
            checkCompatibility(
                [goal, self.acquisitionParticipant(entry), self.fullyBayesianParticipant()]
            )
