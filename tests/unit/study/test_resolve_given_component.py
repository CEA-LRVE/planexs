"""Unit tests for `resolveGivenComponent`: one component that a caller gave a study (roadmap
task P7-11, specification 5.12, FR18).

It runs against the real `analysis` and `stopping` registries, because what it adds to
`resolveComponent` is only the path of the thing that was given, and that is best seen on
configurations that really are wrong.
"""

from __future__ import annotations

from typing import Any

import pytest

from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.BestObservedConfig import BestObservedConfig
from planexs.core.ConfigError import ConfigError
from planexs.stopping.MaxTrialsConfig import MaxTrialsConfig
from planexs.stopping.stoppingRegistry import stoppingRegistry
from planexs.study.resolveGivenComponent import resolveGivenComponent


class TestAMapping:
    def test_it_is_resolved_with_its_defaults_filled_in(self) -> None:
        resolved = resolveGivenComponent(
            analysisRegistry(), {"type": "best_observed_v1"}, path="analysis"
        )

        assert isinstance(resolved.config, BestObservedConfig)
        assert resolved.config.respect_outcome_constraints is True
        assert resolved.entry.name == "best_observed_v1"

    def test_its_settings_are_validated_and_kept(self) -> None:
        resolved = resolveGivenComponent(
            stoppingRegistry(), {"type": "max_trials_v1", "n_trials": 7}, path="stopping[0]"
        )

        assert isinstance(resolved.config, MaxTrialsConfig)
        assert resolved.config.n_trials == 7

    def test_the_mapping_is_not_modified(self) -> None:
        given: dict[str, Any] = {"type": "max_trials_v1", "n_trials": 7}

        resolveGivenComponent(stoppingRegistry(), given, path="stopping[0]")

        assert given == {"type": "max_trials_v1", "n_trials": 7}


class TestAConfigurationObject:
    def test_it_is_resolved_to_an_equal_configuration(self) -> None:
        config = MaxTrialsConfig(n_trials=9)

        resolved = resolveGivenComponent(stoppingRegistry(), config, path="stopping[0]")

        assert resolved.config == config

    def test_a_field_changed_after_it_was_built_is_checked_again(self) -> None:
        config = MaxTrialsConfig(n_trials=9)
        config.n_trials = 0  # the model is not frozen, so this is possible

        with pytest.raises(ConfigError) as caught:
            resolveGivenComponent(stoppingRegistry(), config, path="stopping[2]")

        assert caught.value.field_path == "stopping[2].n_trials"


class TestTheWayItIsWrong:
    def test_a_missing_required_field_carries_the_path_of_the_item_and_of_the_field(
        self,
    ) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveGivenComponent(
                stoppingRegistry(), {"type": "max_trials_v1"}, path="stopping[1]"
            )

        assert caught.value.field_path == "stopping[1].n_trials"

    def test_an_unknown_type_carries_the_path_and_lists_the_names_that_exist(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveGivenComponent(
                analysisRegistry(), {"type": "best_obseved_v1"}, path="analysis"
            )

        assert caught.value.field_path == "analysis.type"
        assert "best_observed_v1" in str(caught.value)

    def test_a_mapping_with_no_type_is_refused_at_the_type(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveGivenComponent(analysisRegistry(), {}, path="analysis")

        assert caught.value.field_path == "analysis.type"

    def test_an_unknown_field_is_named(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveGivenComponent(
                analysisRegistry(),
                {"type": "best_observed_v1", "respect_limits": True},
                path="analyses[0]",
            )

        assert caught.value.field_path == "analyses[0].respect_limits"

    @pytest.mark.parametrize("given", ["best_observed_v1", 3, None, ["best_observed_v1"]])
    def test_something_that_is_neither_a_mapping_nor_a_configuration_is_refused(
        self, given: Any
    ) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveGivenComponent(analysisRegistry(), given, path="analysis")

        assert caught.value.field_path == "analysis"
        assert type(given).__name__ in str(caught.value)
        assert caught.value.suggestion is not None

    def test_the_error_keeps_what_the_resolver_said(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveGivenComponent(
                stoppingRegistry(), {"type": "max_trials_v1"}, path="stopping"
            )

        assert caught.value.component is not None
        assert caught.value.__cause__ is not None
