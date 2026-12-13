"""Unit tests for `resolveComponentList`: the analyses or stopping criteria that a study is
configured with (roadmap task P7-11, specification 5.10, 5.12, FR18).
"""

from __future__ import annotations

from typing import Any

import pytest

from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.core.ConfigError import ConfigError
from planexs.stopping.MaxTrialsConfig import MaxTrialsConfig
from planexs.stopping.stoppingRegistry import stoppingRegistry
from planexs.study.resolveComponentList import resolveComponentList


class TestAList:
    def test_an_empty_list_is_a_list_of_nothing(self) -> None:
        assert resolveComponentList(stoppingRegistry(), [], field="stopping") == ()

    def test_the_items_come_back_in_the_order_given(self) -> None:
        resolved = resolveComponentList(
            stoppingRegistry(),
            [
                {"type": "max_trials_v1", "n_trials": 30},
                {"type": "max_trials_v1", "n_trials": 10},
            ],
            field="stopping",
        )

        assert [r.config.n_trials for r in resolved] == [30, 10]  # type: ignore[attr-defined]

    def test_two_of_one_type_are_two_items(self) -> None:
        resolved = resolveComponentList(
            analysisRegistry(),
            [{"type": "best_observed_v1"}, {"type": "best_observed_v1"}],
            field="analyses",
        )

        assert len(resolved) == 2

    def test_mappings_and_configuration_objects_can_be_mixed(self) -> None:
        resolved = resolveComponentList(
            stoppingRegistry(),
            [{"type": "max_trials_v1", "n_trials": 5}, MaxTrialsConfig(n_trials=6)],
            field="stopping",
        )

        assert [r.entry.name for r in resolved] == ["max_trials_v1", "max_trials_v1"]

    def test_a_tuple_is_a_list_too(self) -> None:
        resolved = resolveComponentList(
            stoppingRegistry(), ({"type": "max_trials_v1", "n_trials": 5},), field="stopping"
        )

        assert len(resolved) == 1

    def test_the_result_is_a_tuple_so_it_cannot_be_edited_afterwards(self) -> None:
        resolved = resolveComponentList(analysisRegistry(), [], field="analyses")

        assert isinstance(resolved, tuple)


class TestWhereAMistakeIs:
    def test_the_position_of_the_item_and_the_field_are_in_the_path(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveComponentList(
                stoppingRegistry(),
                [{"type": "max_trials_v1", "n_trials": 5}, {"type": "max_trials_v1"}],
                field="stopping",
            )

        assert caught.value.field_path == "stopping[1].n_trials"

    def test_the_first_item_is_position_zero(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveComponentList(analysisRegistry(), [{"type": "nope_v1"}], field="analyses")

        assert caught.value.field_path == "analyses[0].type"

    def test_an_item_that_is_not_a_mapping_is_named_by_position(self) -> None:
        with pytest.raises(ConfigError) as caught:
            resolveComponentList(
                analysisRegistry(),
                [{"type": "best_observed_v1"}, "best_observed_v1"],
                field="analyses",
            )

        assert caught.value.field_path == "analyses[1]"

    @pytest.mark.parametrize(
        "given",
        ["best_observed_v1", {"type": "best_observed_v1"}, b"x", 3, None],
    )
    def test_something_that_is_not_a_list_is_refused_with_the_name_of_the_field(
        self, given: Any
    ) -> None:
        # A bare mapping or string would be read as a list of keys or of characters if it were
        # iterated, and the mistake would show up far from where it was made.
        with pytest.raises(ConfigError) as caught:
            resolveComponentList(analysisRegistry(), given, field="analyses")

        assert caught.value.field_path == "analyses"
        assert "list" in str(caught.value)
        assert caught.value.component == "study"
