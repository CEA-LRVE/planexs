"""The `best_posterior_mean_v1` analysis (roadmap task P7-02, spec 5.10, FR2, FR8, FR15).

The model of these tests has the mean `-((x0 - 0.3) ** 2 + (x1 - 0.7) ** 2)` for the outcome
`yield`: a single peak of height 0 at `(0.3, 0.7)`, so the posterior mean at any point, and
the point that has the best one, are worked out by hand. The measurements in the histories are
chosen to disagree with it, as the measurements of a noisy outcome do.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
import torch
from analysis_fakes import CountingProvider
from best_point_fakes import (
    FunctionModel,
    buildAnalysis,
    completedTrial,
    hill,
    makeGoal,
    makeIntegerProblem,
    makeProblem,
    makeState,
    makeSurrogate,
    plane,
    point,
    providerOf,
)

from planexs import LinearConstraint, NonlinearConstraint
from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.BestPointResult import BestPointResult
from planexs.analyses.BestPosteriorMean import BestPosteriorMean
from planexs.core.ConfigError import ConfigError
from planexs.core.ModelNotReadyError import ModelNotReadyError
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.goals.ExploreGoal import ExploreGoal
from planexs.goals.ExploreGoalConfig import ExploreGoalConfig

NAME = "best_posterior_mean_v1"
PEAK = (0.3, 0.7)


def meanAt(x0: float, x1: float) -> float:
    """The posterior mean of `yield` at `(x0, x1)`, by hand."""
    return -((x0 - PEAK[0]) ** 2 + (x1 - PEAK[1]) ** 2)


def trialAt(
    trial_id: int, x0: float, x1: float, measured: float = 0.0, qps: float = 1.0
) -> Trial:
    """A completed trial at `(x0, x1)` that measured the given yield and throughput."""
    return completedTrial(trial_id, point(x0, x1), **{"yield": measured, "qps": qps})


def run(
    trials: list[Trial],
    *,
    model: FunctionModel | None = None,
    goal: Any = None,
    problem: Problem | None = None,
    outcome_names: tuple[str, ...] = ("yield",),
    seed: int = 7,
    ask_index: int = 0,
    provider: CountingProvider | None = None,
    **fields: Any,
) -> BestPointResult:
    """Builds the analysis as a study does and runs it on a state made of `trials`."""
    fake = FunctionModel([hill(*PEAK)]) if model is None else model
    surrogate = makeSurrogate(fake, problem=problem, outcome_names=outcome_names)
    state = makeState(
        trials, goal=goal, problem=problem, history_version=9, seed=seed, ask_index=ask_index
    )
    analysis = buildAnalysis(NAME, goal=goal, problem=problem, **fields)
    result = analysis.compute(state, providerOf(surrogate) if provider is None else provider)
    assert isinstance(result, BestPointResult)
    return result


class TestRanksByTheBeliefAndNotByTheMeasurement:
    """The answer is where the model puts the best mean, whatever came out of the noise."""

    def trials(self) -> list[Trial]:
        # Trial 0 sits on the peak but measured badly: it was unlucky. Trial 1 is far from
        # the peak and measured very well: it was lucky. Trial 2 is in between.
        return [
            trialAt(0, *PEAK, measured=0.0),
            trialAt(1, 0.9, 0.9, 5.0),
            trialAt(2, 0.5, 0.5, 1.0),
        ]

    def test_the_point_with_the_best_posterior_mean_wins(self) -> None:
        result = run(self.trials())
        assert result.trial_id == 0
        assert result.parameters == point(*PEAK)

    def test_the_best_observed_analysis_picks_the_lucky_trial_instead(self) -> None:
        state = makeState(self.trials())
        observed = buildAnalysis("best_observed_v1").compute(state, CountingProvider())
        assert observed.trial_id == 1

    def test_the_values_are_the_posterior_means_and_not_the_measurements(self) -> None:
        result = run(
            [trialAt(0, 0.5, 0.5, measured=123.0), trialAt(1, 0.9, 0.9, measured=456.0)]
        )
        assert result.trial_id == 0
        assert result.values is not None
        assert result.values["yield"] == pytest.approx(meanAt(0.5, 0.5))
        assert result.values["yield"] == pytest.approx(-0.08)

    def test_the_result_carries_the_standard_deviation_of_the_belief(self) -> None:
        model = FunctionModel([hill(*PEAK)], stds=[0.25])
        result = run(self.trials(), model=model)
        assert result.std == {"yield": pytest.approx(0.25)}

    def test_the_result_says_that_it_describes_the_posterior_mean(self) -> None:
        result = run(self.trials())
        assert result.source == "posterior_mean"
        assert result.analysis == NAME
        assert result.history_version == 9

    def test_every_trial_is_ranked_by_its_own_mean(self) -> None:
        # Moving the better of two trials away from the peak hands the answer to the other.
        near, far = (0.35, 0.7), (0.6, 0.7)
        assert run([trialAt(0, *near), trialAt(1, *far)]).trial_id == 0
        assert run([trialAt(0, *far), trialAt(1, *near)]).trial_id == 1

    def test_minimizing_picks_the_lowest_posterior_mean(self) -> None:
        model = FunctionModel(
            [lambda X: -hill(*PEAK)(X)]
        )  # a bowl with its minimum at the peak
        goal = makeGoal({"yield": "minimize"})
        result = run(self.trials(), model=model, goal=goal)
        assert result.trial_id == 0

    def test_minimizing_and_maximizing_differ_on_the_same_model(self) -> None:
        trials = self.trials()
        best = run(trials, goal=makeGoal({"yield": "maximize"})).trial_id
        worst = run(trials, goal=makeGoal({"yield": "minimize"})).trial_id
        assert (best, worst) == (0, 1)  # the farthest point has the lowest mean

    def test_a_single_trial_is_the_answer(self) -> None:
        result = run([trialAt(4, 0.9, 0.9)])
        assert (result.trial_id, result.tied_trial_ids) == (4, (4,))


class TestOnlyCompletedTrialsAreRanked:
    """A trial that has no observation is never predicted and cannot be the answer."""

    def test_pending_failed_and_abandoned_trials_are_ignored(self) -> None:
        trials = [
            trialAt(0, 0.9, 0.9),
            Trial(id=1, parameters=point(*PEAK)),
            Trial(id=2, parameters=point(*PEAK)).fail("it broke"),
            Trial(id=3, parameters=point(*PEAK)).abandon(),
            trialAt(4, 0.5, 0.5),
        ]
        model = FunctionModel([hill(*PEAK)])
        result = run(trials, model=model)
        assert result.trial_id == 4
        assert result.n_completed == 2
        assert model.calls == [(2, 1, 2)]

    def test_the_points_of_those_trials_are_never_given_to_the_model(self) -> None:
        trials = [trialAt(0, 0.9, 0.9), Trial(id=1, parameters=point(0.123, 0.456)).fail("x")]
        model = FunctionModel([hill(*PEAK)])
        run(trials, model=model)
        assert model.inputs[0].shape == (1, 1, 2)
        assert not torch.isclose(
            model.inputs[0], torch.tensor(0.123, dtype=torch.double)
        ).any()


class TestReplicatesAndTies:
    """A parameterization is predicted once, and its trials stand together."""

    def test_replicates_are_predicted_once(self) -> None:
        trials = [trialAt(0, *PEAK, 1.0), trialAt(1, 0.9, 0.9), trialAt(2, *PEAK, 9.0)]
        model = FunctionModel([hill(*PEAK)])
        run(trials, model=model)
        assert model.calls == [(2, 1, 2)]

    def test_every_replicate_of_the_best_point_is_reported_as_tied(self) -> None:
        trials = [trialAt(0, *PEAK, 1.0), trialAt(1, 0.9, 0.9), trialAt(2, *PEAK, 9.0)]
        result = run(trials)
        assert result.trial_id == 0
        assert result.tied_trial_ids == (0, 2)
        assert (result.n_completed, result.n_feasible) == (3, 3)

    def test_the_same_values_in_another_order_are_the_same_parameterization(self) -> None:
        trials = [
            completedTrial(0, {"x0": PEAK[0], "x1": PEAK[1]}, **{"yield": 0.0}),
            completedTrial(1, {"x1": PEAK[1], "x0": PEAK[0]}, **{"yield": 0.0}),
        ]
        model = FunctionModel([hill(*PEAK)])
        result = run(trials, model=model)
        assert model.calls == [(1, 1, 2)]
        assert result.tied_trial_ids == (0, 1)

    def test_two_points_with_the_same_mean_tie_and_the_earlier_trial_wins(self) -> None:
        # The mean of this model is x0 alone, so two points that share x0 have bit-for-bit
        # the same mean. (A tie is an exact equality, and the means at two points that are
        # only mirror images of each other differ in the last bits of a float.)
        model = FunctionModel([plane(1.0)])
        trials = [trialAt(0, 0.5, 0.1), trialAt(1, 0.2, 0.3), trialAt(2, 0.5, 0.9)]
        result = run(trials, model=model)
        assert result.trial_id == 0
        assert result.tied_trial_ids == (0, 2)
        assert result.parameters == point(0.5, 0.1)

    def test_a_tie_is_not_declared_for_means_that_differ_in_the_last_bits(self) -> None:
        trials = [trialAt(0, 0.2, 0.7), trialAt(1, 0.4, 0.7), trialAt(2, 0.9, 0.9)]
        result = run(trials)
        assert result.tied_trial_ids == (result.trial_id,)


class TestTheCandidateSample:
    """`observed_and_sample` ranks, beside the observed points, a sample that was never
    evaluated, so the answer can be where the model expects the optimum to lie.
    """

    def trials(self) -> list[Trial]:
        return [trialAt(0, 0.5, 0.5, 2.0), trialAt(1, 0.9, 0.9, 1.0)]

    def test_the_default_ranks_only_the_observed_points(self) -> None:
        model = FunctionModel([hill(*PEAK)])
        result = run(self.trials(), model=model)
        assert model.calls == [(2, 1, 2)]
        assert result.trial_id == 0

    def test_the_sample_can_beat_every_observed_point_and_is_then_no_trial(self) -> None:
        result = run(self.trials(), candidates="observed_and_sample")
        assert result.trial_id is None
        assert result.tied_trial_ids == ()
        assert result.parameters is not None
        assert result.values is not None
        assert result.values["yield"] > meanAt(0.5, 0.5)  # better than the best trial's mean
        # Chosen: 1024 balanced points in two dimensions leave none farther than about 1/32
        # from the peak in each coordinate, so the best mean is above -0.01, with room left.
        assert result.values["yield"] > -0.01
        assert abs(result.parameters["x0"] - PEAK[0]) < 0.1
        assert abs(result.parameters["x1"] - PEAK[1]) < 0.1

    def test_the_values_of_the_candidate_are_the_means_at_its_point(self) -> None:
        result = run(self.trials(), candidates="observed_and_sample")
        assert result.parameters is not None
        assert result.values is not None
        assert result.values["yield"] == pytest.approx(
            meanAt(result.parameters["x0"], result.parameters["x1"])
        )
        assert result.std == {"yield": pytest.approx(0.1)}

    def test_all_the_points_are_predicted_in_one_call(self) -> None:
        model = FunctionModel([hill(*PEAK)])
        run(self.trials(), model=model, candidates="observed_and_sample")
        assert model.calls == [(2 + 1024, 1, 2)]

    def test_the_size_of_the_sample_is_configuration(self) -> None:
        model = FunctionModel([hill(*PEAK)])
        run(self.trials(), model=model, candidates="observed_and_sample", n_candidates=16)
        assert model.calls == [(2 + 16, 1, 2)]

    def test_a_larger_sample_gets_closer_to_the_peak(self) -> None:
        small = run(self.trials(), candidates="observed_and_sample", n_candidates=4)
        large = run(self.trials(), candidates="observed_and_sample", n_candidates=1024)
        assert small.values is not None and large.values is not None
        assert large.values["yield"] > small.values["yield"]

    def test_the_answer_is_never_worse_than_the_observed_one_by_the_model(self) -> None:
        for seed in range(5):
            observed = run(self.trials(), seed=seed)
            sampled = run(self.trials(), seed=seed, candidates="observed_and_sample")
            assert observed.values is not None and sampled.values is not None
            assert sampled.values["yield"] >= observed.values["yield"]

    def test_a_sample_that_does_not_beat_the_trials_leaves_the_answer_a_trial(self) -> None:
        trials = [trialAt(0, *PEAK, 0.0), trialAt(1, 0.9, 0.9, 5.0)]
        result = run(trials, candidates="observed_and_sample")
        assert result.trial_id == 0
        assert result.parameters == point(*PEAK)

    def test_the_observed_points_come_first_in_the_batch(self) -> None:
        model = FunctionModel([hill(*PEAK)])
        run(self.trials(), model=model, candidates="observed_and_sample", n_candidates=8)
        batch = model.inputs[0].reshape(-1, 2)
        assert torch.allclose(batch[0], torch.tensor([0.5, 0.5], dtype=torch.double))
        assert torch.allclose(batch[1], torch.tensor([0.9, 0.9], dtype=torch.double))

    def test_a_sample_is_one_call_even_with_replicates(self) -> None:
        trials = [*self.trials(), trialAt(2, 0.5, 0.5, 4.0)]
        model = FunctionModel([hill(*PEAK)])
        run(trials, model=model, candidates="observed_and_sample", n_candidates=8)
        assert model.calls == [(2 + 8, 1, 2)]

    def test_a_candidate_that_repeats_an_observed_point_is_dropped(self) -> None:
        # Three points in all: every candidate repeats a trial, so none is added, and the
        # answer is the trial at the peak, not a sampled copy of it.
        problem = makeIntegerProblem()
        trials = [completedTrial(i, {"n": i}, **{"yield": 1.0}) for i in range(3)]
        model = FunctionModel([lambda X: -((X[..., 0] - 0.5) ** 2)])  # peak at n = 1
        result = run(
            trials,
            model=model,
            problem=problem,
            candidates="observed_and_sample",
            n_candidates=50,
        )
        assert model.calls == [(3, 1, 1)]
        assert result.trial_id == 1
        assert result.parameters == {"n": 1}


class TestTheSampleIsReproducible:
    """The sample comes from the random sources of the state, so a state has one answer."""

    def trials(self) -> list[Trial]:
        return [trialAt(0, 0.5, 0.5), trialAt(1, 0.9, 0.9)]

    def test_the_same_state_gives_the_same_answer(self) -> None:
        a = run(self.trials(), candidates="observed_and_sample", n_candidates=64, seed=11)
        b = run(self.trials(), candidates="observed_and_sample", n_candidates=64, seed=11)
        assert a == b

    def test_another_seed_gives_another_sample(self) -> None:
        answers = {
            run(
                self.trials(), candidates="observed_and_sample", n_candidates=16, seed=seed
            ).parameters["x0"]  # type: ignore[index]
            for seed in range(4)
        }
        assert len(answers) > 1

    def test_another_ask_gives_another_sample(self) -> None:
        a = run(self.trials(), candidates="observed_and_sample", n_candidates=16, ask_index=0)
        b = run(self.trials(), candidates="observed_and_sample", n_candidates=16, ask_index=1)
        assert a.parameters != b.parameters

    def test_the_observed_rule_needs_no_random_number(self) -> None:
        assert run(self.trials(), seed=1) == run(self.trials(), seed=2)


class TestTheSampleRespectsTheConstraintsOfTheSearchSpace:
    """A candidate is a point that could be suggested, so it satisfies every constraint."""

    def test_every_candidate_meets_a_linear_constraint(self) -> None:
        problem = makeProblem(
            constraints=[LinearConstraint({"x0": 1.0, "x1": 1.0}, bound=0.6, comparator="<=")]
        )
        model = FunctionModel([hill(*PEAK)])
        trials = [trialAt(0, 0.2, 0.2), trialAt(1, 0.1, 0.4)]
        result = run(
            trials,
            model=model,
            problem=problem,
            candidates="observed_and_sample",
            n_candidates=64,
        )
        candidates = model.inputs[0].reshape(-1, 2)[len(trials) :]
        assert candidates.shape[0] == 64
        assert bool((candidates.sum(dim=-1) <= 0.6 + 1e-6).all())
        assert result.parameters is not None
        assert result.parameters["x0"] + result.parameters["x1"] <= 0.6 + 1e-6

    def test_the_best_candidate_is_the_best_that_the_constraint_allows(self) -> None:
        # The peak (sum 1.0) is out of reach. The best feasible point is the projection of the
        # peak on the line x0 + x1 = 0.6, which is (0.1, 0.5), where the mean is
        # -(0.2 ** 2 + 0.2 ** 2) = -0.08: no feasible candidate can beat it, and an infeasible
        # one near the peak would (its mean goes up to 0).
        problem = makeProblem(
            constraints=[LinearConstraint({"x0": 1.0, "x1": 1.0}, bound=0.6, comparator="<=")]
        )
        result = run([trialAt(0, 0.1, 0.1)], problem=problem, candidates="observed_and_sample")
        assert result.values is not None
        assert result.values["yield"] <= -0.08 + 1e-9
        # Chosen: 1024 balanced points come within about 1/32 of any point of the line.
        assert result.values["yield"] > -0.09

    def test_every_candidate_meets_a_nonlinear_constraint(self) -> None:
        problem = makeProblem(
            constraints=[NonlinearConstraint("x0 ** 2 + x1 ** 2", "<=", 0.25)]
        )
        model = FunctionModel([hill(*PEAK)])
        trials = [trialAt(0, 0.1, 0.1)]
        run(
            trials,
            model=model,
            problem=problem,
            candidates="observed_and_sample",
            n_candidates=32,
        )
        candidates = model.inputs[0].reshape(-1, 2)[1:]
        assert bool(((candidates**2).sum(dim=-1) <= 0.25 + 1e-6).all())

    def test_the_sampling_settings_reach_the_sampler(self) -> None:
        # A feasible region of about 0.8% of the space: the default sampler finds it, and a
        # sampler that is allowed one small round does not.
        problem = makeProblem(
            constraints=[NonlinearConstraint("x0 ** 2 + x1 ** 2", "<=", 0.01)]
        )
        trials = [trialAt(0, 0.05, 0.05)]
        found = run(trials, problem=problem, candidates="observed_and_sample", n_candidates=8)
        assert found.parameters is not None
        starved = {"max_rounds": 1, "oversampling_factor": 1, "min_draw": 1}
        with pytest.raises(ConfigError) as caught:
            run(
                trials,
                problem=problem,
                candidates="observed_and_sample",
                n_candidates=8,
                sampling=starved,
            )
        assert "could not draw a candidate point" in str(caught.value)
        assert "analysis 'best_posterior_mean_v1'" in str(caught.value)
        assert "candidates" in str(caught.value)

    def test_an_empty_feasible_region_is_a_config_error_that_names_the_fix(self) -> None:
        problem = makeProblem(
            constraints=[LinearConstraint({"x0": 1.0, "x1": 1.0}, bound=3.0, comparator=">=")]
        )
        with pytest.raises(ConfigError) as caught:
            run(
                [trialAt(0, 0.5, 0.5)],
                problem=problem,
                candidates="observed_and_sample",
                n_candidates=8,
            )
        text = str(caught.value)
        assert "could not draw a candidate point" in text
        assert "use candidates 'observed'" in text

    def test_the_observed_rule_never_touches_the_sampler(self) -> None:
        # The settings that make the sampler fail in the test above change nothing here.
        problem = makeProblem(
            constraints=[NonlinearConstraint("x0 ** 2 + x1 ** 2", "<=", 0.01)]
        )
        starved = {"max_rounds": 1, "oversampling_factor": 1, "min_draw": 1}
        result = run([trialAt(0, 0.05, 0.05)], problem=problem, sampling=starved)
        assert result.trial_id == 0


class TestOutcomeConstraintsThroughTheMean:
    """A point is feasible if the model expects the constraint to hold there."""

    def model(self) -> FunctionModel:
        # yield peaks at (0.3, 0.7); the throughput is the plane x0.
        return FunctionModel([hill(*PEAK), plane(1.0)])

    def goal(self) -> Any:
        return makeGoal(constraints=[("qps", ">=", 0.5)])

    def trials(self) -> list[Trial]:
        # Trial 0 is on the peak, where the throughput is expected to be 0.3: below the floor.
        # Trial 1 is at (0.6, 0.5): yield -0.13, throughput 0.6. Its yield is worse, but it is
        # the only one that is expected to be feasible.
        return [trialAt(0, *PEAK, qps=999.0), trialAt(1, 0.6, 0.5, qps=0.0)]

    def run(self, trials: list[Trial] | None = None, **fields: Any) -> BestPointResult:
        return run(
            self.trials() if trials is None else trials,
            model=self.model(),
            goal=self.goal(),
            outcome_names=("yield", "qps"),
            **fields,
        )

    def test_the_best_point_that_is_expected_to_be_feasible_is_the_answer(self) -> None:
        result = self.run()
        assert result.trial_id == 1
        assert (result.n_completed, result.n_feasible) == (2, 1)

    def test_the_constraint_is_judged_by_the_mean_and_not_by_the_measurement(self) -> None:
        # Trial 0 measured a throughput of 999 and still is not feasible: the model puts 0.3
        # there, which is what the analysis believes. The measurement would say otherwise.
        state = makeState(self.trials(), goal=self.goal(), problem=makeProblem())
        observed = buildAnalysis("best_observed_v1", goal=self.goal()).compute(
            state, CountingProvider()
        )
        assert observed.trial_id == 0
        assert self.run().trial_id == 1

    def test_the_values_hold_the_mean_of_every_outcome_the_surrogate_covers(self) -> None:
        result = self.run()
        assert result.values == {
            "yield": pytest.approx(meanAt(0.6, 0.5)),
            "qps": pytest.approx(0.6),
        }
        assert result.std == {"yield": pytest.approx(0.1), "qps": pytest.approx(0.1)}

    def test_the_constraint_can_be_left_out(self) -> None:
        result = self.run(respect_outcome_constraints=False)
        assert result.trial_id == 0
        assert (result.n_completed, result.n_feasible) == (2, 2)

    def test_no_point_expected_to_be_feasible_is_an_empty_answer_with_the_counts(self) -> None:
        trials = [trialAt(0, *PEAK), trialAt(1, 0.1, 0.1)]
        result = self.run(trials)
        assert result.parameters is None
        assert result.values is None
        assert (result.n_completed, result.n_feasible) == (2, 0)
        assert result.source == "posterior_mean"

    def test_a_feasible_candidate_can_answer_when_no_trial_is_feasible(self) -> None:
        trials = [trialAt(0, *PEAK), trialAt(1, 0.1, 0.1)]
        result = self.run(trials, candidates="observed_and_sample")
        assert result.trial_id is None
        assert (result.n_completed, result.n_feasible) == (2, 0)
        assert result.parameters is not None
        assert result.parameters["x0"] >= 0.5  # the throughput mean is x0
        assert result.values is not None
        assert result.values["qps"] >= 0.5

    def test_a_less_or_equal_constraint(self) -> None:
        goal = makeGoal(constraints=[("qps", "<=", 0.4)])
        result = run(
            self.trials(),
            model=self.model(),
            goal=goal,
            outcome_names=("yield", "qps"),
        )
        assert result.trial_id == 0  # mean throughput 0.3 is under the cap; 0.6 is not


class TestScalarizedGoals:
    """Several outcomes with weights are ranked as one preference, by their means."""

    def test_the_weighted_means_decide(self) -> None:
        # yield is highest on the peak (0.3, 0.7); qps is the plane x0, highest at x0 = 0.9.
        model = FunctionModel([hill(*PEAK), plane(1.0)])
        trials = [trialAt(0, *PEAK), trialAt(1, 0.9, 0.7)]
        weights_for_qps = makeGoal(
            {"yield": "maximize", "qps": "maximize"}, weights={"yield": 1.0, "qps": 10.0}
        )
        weights_for_yield = makeGoal(
            {"yield": "maximize", "qps": "maximize"}, weights={"yield": 10.0, "qps": 1.0}
        )
        kwargs: dict[str, Any] = {"model": model, "outcome_names": ("yield", "qps")}
        assert run(trials, goal=weights_for_qps, **kwargs).trial_id == 1
        assert run(trials, goal=weights_for_yield, **kwargs).trial_id == 0


class TestTheSurrogateIsAskedForOnDemand:
    """The model is fitted only when there is something to rank."""

    def test_the_provider_is_asked_once(self) -> None:
        provider = providerOf(makeSurrogate(FunctionModel([hill(*PEAK)])))
        run([trialAt(0, 0.5, 0.5), trialAt(1, 0.9, 0.9)], provider=provider)
        assert provider.calls == 1

    def test_the_provider_is_asked_once_when_a_sample_is_ranked_too(self) -> None:
        provider = providerOf(makeSurrogate(FunctionModel([hill(*PEAK)])))
        run(
            [trialAt(0, 0.5, 0.5)],
            provider=provider,
            candidates="observed_and_sample",
            n_candidates=8,
        )
        assert provider.calls == 1

    def test_with_no_completed_trial_the_answer_is_empty_and_no_model_is_asked_for(
        self,
    ) -> None:
        provider = providerOf(makeSurrogate(FunctionModel([hill(*PEAK)])))
        result = run([], provider=provider)
        assert provider.calls == 0
        assert result.parameters is None
        assert (result.n_completed, result.n_feasible) == (0, 0)
        assert result.source == "posterior_mean"
        assert result.history_version == 9

    def test_pending_trials_alone_do_not_ask_for_a_model(self) -> None:
        provider = providerOf(makeSurrogate(FunctionModel([hill(*PEAK)])))
        trials = [
            Trial(id=0, parameters=point(0.5, 0.5)),
            Trial(id=1, parameters=point(0.1, 0.1)),
        ]
        assert run(trials, provider=provider).parameters is None
        assert provider.calls == 0

    def test_with_no_completed_trial_a_sample_is_not_drawn_either(self) -> None:
        provider = providerOf(makeSurrogate(FunctionModel([hill(*PEAK)])))
        result = run([], provider=provider, candidates="observed_and_sample")
        assert provider.calls == 0
        assert result.parameters is None

    def test_a_model_that_is_not_ready_raises_and_the_error_is_passed_on(self) -> None:
        class NotReady:
            def surrogate(self) -> Any:
                raise ModelNotReadyError("The study holds too few observations to fit.")

        with pytest.raises(ModelNotReadyError, match="too few observations"):
            run([trialAt(0, 0.5, 0.5)], provider=NotReady())  # type: ignore[arg-type]


class TestWhatIsRefused:
    """An analysis that cannot answer the goal says so, naming itself."""

    def test_a_pareto_goal_is_refused_before_a_model_is_asked_for(self) -> None:
        provider = providerOf(makeSurrogate(FunctionModel([hill(*PEAK)])))
        goal = makeGoal({"yield": "maximize", "qps": "maximize"})
        with pytest.raises(
            ConfigError, match=r"Pareto problem.*analysis 'best_posterior_mean_v1'"
        ):
            run([trialAt(0, 0.5, 0.5)], goal=goal, provider=provider)
        assert provider.calls == 0

    def test_a_goal_that_is_not_an_optimize_goal_is_refused(self) -> None:
        goal = ExploreGoal.fromConfig(ExploreGoalConfig())
        with pytest.raises(ConfigError, match="is not an optimize goal"):
            run([trialAt(0, 0.5, 0.5)], goal=goal)

    def test_an_outcome_that_the_surrogate_does_not_cover_is_named(self) -> None:
        goal = makeGoal(constraints=[("qps", ">=", 0.5)])
        with pytest.raises(ConfigError) as caught:
            run([trialAt(0, 0.5, 0.5)], goal=goal, outcome_names=("yield",))
        text = str(caught.value)
        assert "['qps']" in text
        assert "the surrogate does not cover" in text
        assert "analysis 'best_posterior_mean_v1'" in text

    def test_an_optimized_outcome_that_the_surrogate_does_not_cover_is_named(self) -> None:
        model = FunctionModel([plane(1.0)])
        with pytest.raises(ConfigError, match=r"\['yield'\]"):
            run([trialAt(0, 0.5, 0.5)], model=model, outcome_names=("qps",))

    def test_a_surrogate_that_covers_more_outcomes_than_the_goal_needs_is_fine(self) -> None:
        model = FunctionModel([hill(*PEAK), plane(1.0)])
        result = run([trialAt(0, 0.5, 0.5)], model=model, outcome_names=("yield", "qps"))
        assert result.trial_id == 0


class TestAnAnalysisNeverChangesTheStudy:
    """The result is a function of the state, which is left as it was."""

    def test_the_state_is_unchanged(self) -> None:
        trials = [trialAt(0, 0.5, 0.5), trialAt(1, 0.9, 0.9)]
        state = makeState(trials, history_version=2, ask_index=3)
        surrogate = makeSurrogate(FunctionModel([hill(*PEAK)]))
        buildAnalysis(NAME, candidates="observed_and_sample", n_candidates=8).compute(
            state, providerOf(surrogate)
        )
        assert list(state.trials) == trials
        assert (state.history_version, state.ask_index) == (2, 3)

    def test_the_same_state_gives_the_same_result_twice(self) -> None:
        state = makeState([trialAt(0, 0.5, 0.5), trialAt(1, 0.9, 0.9)])
        surrogate = makeSurrogate(FunctionModel([hill(*PEAK)]))
        analysis = buildAnalysis(NAME, candidates="observed_and_sample", n_candidates=32)
        assert analysis.compute(state, providerOf(surrogate)) == analysis.compute(
            state, providerOf(surrogate)
        )

    def test_the_global_random_state_is_neither_read_nor_moved(self) -> None:
        torch.manual_seed(123)
        before = torch.get_rng_state()
        run(
            [trialAt(0, 0.5, 0.5)],
            candidates="observed_and_sample",
            n_candidates=16,
        )
        assert torch.equal(torch.get_rng_state(), before)


class TestAsARegisteredAnalysis:
    """What a study sees of the analysis."""

    def test_the_built_object_is_this_class_and_an_analysis(self) -> None:
        analysis = buildAnalysis(NAME)
        assert isinstance(analysis, BestPosteriorMean)
        assert isinstance(analysis, AbstractAnalysis)

    def test_it_is_labelled_by_its_registered_name(self) -> None:
        assert buildAnalysis(NAME).label == "analysis 'best_posterior_mean_v1'"

    def test_it_needs_a_single_objective_and_a_normal_marginal_and_supports_nothing(
        self,
    ) -> None:
        analysis = buildAnalysis(NAME)
        assert analysis.needs == {
            "goal:optimize",
            "objectives:single",
            "posterior:marginal_normal",
        }
        assert analysis.supports == frozenset()

    def test_its_configuration_is_kept(self) -> None:
        analysis = buildAnalysis(NAME, candidates="observed_and_sample", n_candidates=7)
        assert analysis.config.candidates == "observed_and_sample"
        assert analysis.config.n_candidates == 7

    def test_its_result_is_json(self) -> None:
        result = run([trialAt(0, 0.5, 0.5)], candidates="observed_and_sample", n_candidates=8)
        assert BestPointResult.fromDict(json.loads(json.dumps(result.toDict()))) == result
