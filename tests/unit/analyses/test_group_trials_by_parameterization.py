"""Grouping trials by the point they evaluated (roadmap task P7-03, spec 5.10)."""

from __future__ import annotations

from best_point_fakes import completedTrial, point

from planexs.analyses.groupTrialsByParameterization import groupTrialsByParameterization


class TestGroupTrialsByParameterization:
    """One entry for each distinct point, in the order of its first trial."""

    def test_no_trial_gives_no_group(self) -> None:
        assert groupTrialsByParameterization([]) == []

    def test_distinct_points_are_one_group_each_in_the_order_made(self) -> None:
        trials = [
            completedTrial(3, point(0.1, 0.2), a=1.0),
            completedTrial(5, point(0.3, 0.4), a=1.0),
            completedTrial(8, point(0.5, 0.6), a=1.0),
        ]
        groups = groupTrialsByParameterization(trials)
        assert [ids for _, ids in groups] == [(3,), (5,), (8,)]
        assert [dict(parameters) for parameters, _ in groups] == [
            point(0.1, 0.2),
            point(0.3, 0.4),
            point(0.5, 0.6),
        ]

    def test_replicates_are_one_group_listing_every_trial_in_the_order_made(self) -> None:
        trials = [
            completedTrial(0, point(0.1, 0.2), a=1.0),
            completedTrial(1, point(0.7, 0.8), a=1.0),
            completedTrial(2, point(0.1, 0.2), a=2.0),
            completedTrial(3, point(0.1, 0.2), a=3.0),
        ]
        groups = groupTrialsByParameterization(trials)
        assert [ids for _, ids in groups] == [(0, 2, 3), (1,)]

    def test_the_order_of_the_names_does_not_matter(self) -> None:
        trials = [
            completedTrial(0, {"x0": 0.1, "x1": 0.2}, a=1.0),
            completedTrial(1, {"x1": 0.2, "x0": 0.1}, a=1.0),
        ]
        assert [ids for _, ids in groupTrialsByParameterization(trials)] == [(0, 1)]

    def test_points_that_differ_in_one_value_are_two_groups(self) -> None:
        trials = [
            completedTrial(0, point(0.1, 0.2), a=1.0),
            completedTrial(1, point(0.1, 0.2000000000000001), a=1.0),
        ]
        assert len(groupTrialsByParameterization(trials)) == 2

    def test_the_group_keeps_the_parameterization_of_its_first_trial(self) -> None:
        trials = [
            completedTrial(0, {"x0": 0.1, "x1": 0.2}, a=1.0),
            completedTrial(1, {"x1": 0.2, "x0": 0.1}, a=1.0),
        ]
        ((parameters, _),) = groupTrialsByParameterization(trials)
        assert list(parameters) == ["x0", "x1"]
