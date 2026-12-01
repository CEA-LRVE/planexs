"""Unit tests for the configuration schemas of the seven active-learning acquisitions (roadmap
task P5-10, specification 5.8, FR21): the defaults, what is refused, the descriptions of the
fields, and the reading of a mapping through the registry."""

from __future__ import annotations

from typing import Any

import pytest
from active_learning_entries import ENTRIES, NAMES, Entry
from pydantic import ValidationError

import planexs.acquisition
import planexs.goals
import planexs.surrogates  # noqa: F401
from planexs.acquisition.acquisitionRegistry import acquisitionRegistry
from planexs.acquisition.StatisticalDistanceActiveLearningConfig import (
    StatisticalDistanceActiveLearningConfig,
)
from planexs.core.resolveComponent import resolveComponent

#: The settings that are counts: at least one.
COUNTS = [
    (entry, setting)
    for entry in ENTRIES
    for setting in entry.defaults
    if isinstance(entry.defaults[setting], int)
]


@pytest.fixture(params=ENTRIES, ids=NAMES)
def entry(request: pytest.FixtureRequest) -> Entry:
    return request.param  # type: ignore[no-any-return]


class TestTheConfigurationOfEachEntry:
    def test_the_defaults(self, entry: Entry) -> None:
        config = entry.config()

        assert config.type == entry.name
        for setting, value in entry.defaults.items():
            assert getattr(config, setting) == value, setting

    def test_it_has_exactly_the_settings_that_the_entry_lists(self, entry: Entry) -> None:
        assert set(entry.config.model_fields) == {"type", *entry.defaults}

    def test_the_type_is_pinned_to_the_registered_name(self, entry: Entry) -> None:
        with pytest.raises(ValidationError):
            entry.config(type="another_v1")

    def test_an_unknown_field_is_refused(self, entry: Entry) -> None:
        with pytest.raises(ValidationError, match="unknown_setting"):
            entry.config(unknown_setting=1)

    def test_every_field_says_what_it_means(self, entry: Entry) -> None:
        for name, field in entry.config.model_fields.items():
            assert field.description, name
            assert len(field.description) > 40, name

    def test_the_description_of_the_type_names_the_entry(self, entry: Entry) -> None:
        description = entry.config.model_fields["type"].description or ""

        assert entry.name in description
        assert "specification 5.8" in description

    def test_the_settings_are_read_from_a_mapping_through_the_registry(
        self, entry: Entry
    ) -> None:
        resolved = resolveComponent(acquisitionRegistry(), {"type": entry.name, **entry.quick})

        assert isinstance(resolved.config, entry.config)
        for setting, value in entry.quick.items():
            assert getattr(resolved.config, setting) == value, setting
        builder = resolved.entry.builder(resolved.config)
        assert isinstance(builder, entry.builder)
        assert builder.config is resolved.config

    def test_the_settings_survive_a_round_trip_through_a_mapping(self, entry: Entry) -> None:
        config = entry.config(**entry.quick)

        assert entry.config.model_validate(config.model_dump()) == config

    def test_a_mapping_without_a_type_is_refused_by_the_registry(self, entry: Entry) -> None:
        # The type tells which entry a stored acquisition is, so it cannot be left out of the
        # mapping that the registry reads, whatever the settings are.
        with pytest.raises(Exception, match="type"):
            resolveComponent(acquisitionRegistry(), dict(entry.quick))


class TestTheCountsAreAtLeastOne:
    @pytest.mark.parametrize(("entry", "setting"), COUNTS, ids=lambda value: str(value)[:48])
    @pytest.mark.parametrize("value", [0, -1, -512])
    def test_a_count_below_one_is_refused(
        self, entry: Entry, setting: str, value: int
    ) -> None:
        with pytest.raises(ValidationError, match="greater than or equal to 1"):
            entry.config(**{setting: value})

    @pytest.mark.parametrize(("entry", "setting"), COUNTS, ids=lambda value: str(value)[:48])
    @pytest.mark.parametrize("value", [2.5, "many", None])
    def test_a_count_that_is_not_a_whole_number_is_refused(
        self, entry: Entry, setting: str, value: Any
    ) -> None:
        with pytest.raises(ValidationError):
            entry.config(**{setting: value})

    @pytest.mark.parametrize(("entry", "setting"), COUNTS, ids=lambda value: str(value)[:48])
    def test_one_is_accepted(self, entry: Entry, setting: str) -> None:
        assert getattr(entry.config(**{setting: 1}), setting) == 1


class TestTheDefaultsAreExplained:
    @pytest.mark.parametrize(("entry", "setting"), COUNTS, ids=lambda value: str(value)[:48])
    def test_the_description_of_a_count_says_what_its_default_is(
        self, entry: Entry, setting: str
    ) -> None:
        description = entry.config.model_fields[setting].description or ""

        assert str(entry.defaults[setting]) in description

    def test_the_test_set_is_the_size_that_the_other_exploration_acquisition_uses(
        self,
    ) -> None:
        # The points of the test set stand for the whole space, as the points of
        # `neg_integrated_variance_v1` do, and the default is the same.
        reference = resolveComponent(
            acquisitionRegistry(), {"type": "neg_integrated_variance_v1"}
        )

        for name in (
            "expected_predictive_information_gain_v1",
            "conditional_hyperparameter_information_gain_v1",
            "hyperparameter_informed_predictive_exploration_v1",
        ):
            resolved = resolveComponent(acquisitionRegistry(), {"type": name})
            assert resolved.config.n_points == reference.config.n_points  # type: ignore[attr-defined]


class TestTheDistanceMetricOfTheStatisticalDistance:
    @pytest.mark.parametrize("metric", ["hellinger", "kl_divergence"])
    def test_the_two_metrics_of_the_engine_are_accepted(self, metric: str) -> None:
        config = StatisticalDistanceActiveLearningConfig(distance_metric=metric)  # type: ignore[arg-type]

        assert config.distance_metric == metric

    @pytest.mark.parametrize("metric", ["", "Hellinger", "kl", "wasserstein", None, 1])
    def test_another_metric_is_refused(self, metric: Any) -> None:
        with pytest.raises(ValidationError):
            StatisticalDistanceActiveLearningConfig(distance_metric=metric)

    def test_the_description_names_both_metrics_and_the_default(self) -> None:
        field = StatisticalDistanceActiveLearningConfig.model_fields["distance_metric"]
        description = field.description or ""

        assert "hellinger" in description
        assert "kl_divergence" in description
