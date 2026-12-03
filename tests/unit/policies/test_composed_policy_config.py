"""Unit tests for `ComposedPolicyConfig` (roadmap task P6-02, specification 5.9, 5.12, 3.4).

The configuration is tested against the real designs, surrogates and acquisitions, and a fake
optimizer, since no real optimizer is registered before roadmap task P5-12. Every test that
registers a fake uses `isolatedPolicyKind`, which gives it a copy of the kind table.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from composed_policy_fakes import (
    defineDesignWithLooseCount,
    defineDesignWithoutPointCount,
    defineFakeOptimizer,
)
from pydantic import ValidationError

import planexs.acquisition
import planexs.designs
import planexs.optimizers
import planexs.surrogates  # noqa: F401
from planexs.acquisition.acquisitionRegistry import acquisitionRegistry
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.configFiles import parseConfig
from planexs.core.KindTable import KindTable
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.designs.designRegistry import designRegistry
from planexs.domain.TrialState import TrialState
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig
from planexs.optimizers.optimizerRegistry import optimizerRegistry
from planexs.policies.ComposedPolicyConfig import ComposedPolicyConfig
from planexs.policies.DuplicateRuleConfig import DuplicateRuleConfig
from planexs.policies.RandomPolicyConfig import RandomPolicyConfig
from planexs.surrogates.surrogateRegistry import surrogateRegistry

FIELDS = ["type", "design", "surrogate", "acquisition", "acquisition_optimizer"]


def mapping(**changes: Any) -> dict[str, Any]:
    """A complete configuration as a mapping: an optimization policy over real components."""
    data: dict[str, Any] = {
        "type": "composed_v1",
        "design": {"type": "sobol_v1", "n_points": 12},
        "surrogate": {"type": "single_task_gp_v1"},
        "acquisition": {"type": "ucb_v1"},
        "acquisition_optimizer": {"type": "fake_search_v1"},
    }
    data.update(changes)
    return data


@pytest.fixture
def kinds(isolatedPolicyKind: KindTable) -> KindTable:
    """The isolated kind table with a fake acquisition optimizer registered in it."""
    defineFakeOptimizer("fake_search_v1")
    return isolatedPolicyKind


def build(data: dict[str, Any] | None = None) -> ComposedPolicyConfig:
    """Validates a mapping against the schema, resolving every nested component."""
    return validateConfig(ComposedPolicyConfig, mapping() if data is None else data)


def refusal(data: dict[str, Any]) -> ConfigError:
    """The error that validating `data` raises."""
    with pytest.raises(ConfigError) as caught:
        validateConfig(ComposedPolicyConfig, data)
    return caught.value


class TestNestedResolutionToConcreteEntries:
    """Each of the four components resolves to the validated configuration of the entry that
    its `type` names (the first of the Done-when items).
    """

    def test_each_nested_mapping_becomes_the_schema_of_its_registered_entry(
        self, kinds: KindTable
    ) -> None:
        config = build()

        assert type(config.design) is designRegistry().lookup("sobol_v1").config_schema
        assert (
            type(config.surrogate)
            is surrogateRegistry().lookup("single_task_gp_v1").config_schema
        )
        assert type(config.acquisition) is acquisitionRegistry().lookup("ucb_v1").config_schema
        assert (
            type(config.acquisition_optimizer)
            is optimizerRegistry().lookup("fake_search_v1").config_schema
        )

    def test_each_nested_component_keeps_what_was_written_and_gets_its_defaults(
        self, kinds: KindTable
    ) -> None:
        config = build(mapping(acquisition={"type": "ucb_v1", "beta": 2.5}))

        assert config.design.type == "sobol_v1"
        assert config.design.n_points == 12  # type: ignore[attr-defined]
        assert config.acquisition.beta == 2.5  # type: ignore[attr-defined]
        assert config.acquisition_optimizer.restarts == 3  # type: ignore[attr-defined]

    def test_resolution_goes_to_any_depth(self, kinds: KindTable) -> None:
        # The surrogate nests a kernel, which is a component of its own.
        config = build(
            mapping(surrogate={"type": "single_task_gp_v1", "kernel": {"type": "rbf_v1"}})
        )

        assert config.surrogate.kernel.type == "rbf_v1"  # type: ignore[attr-defined]
        assert isinstance(config.surrogate.kernel, ComponentConfig)  # type: ignore[attr-defined]

    @pytest.mark.parametrize(
        ("design", "surrogate", "acquisition"),
        [
            ({"type": "random_v1", "n_points": 5}, {"type": "single_task_gp_v1"}, "ucb_v1"),
            (
                {"type": "sobol_v1", "n_points": 8},
                {"type": "variational_gp_classifier_v1"},
                "straddle_v1",
            ),
            (
                {"type": "sobol_v1", "n_points": 4},
                {"type": "single_task_gp_v1"},
                "qlog_nei_v1",
            ),
        ],
    )
    def test_other_choices_of_the_same_kinds_resolve_too(
        self,
        kinds: KindTable,
        design: dict[str, Any],
        surrogate: dict[str, Any],
        acquisition: str,
    ) -> None:
        config = build(
            mapping(design=design, surrogate=surrogate, acquisition={"type": acquisition})
        )

        assert config.design.type == design["type"]
        assert config.surrogate.type == surrogate["type"]
        assert config.acquisition.type == acquisition

    def test_a_component_may_be_given_as_a_built_configuration(self, kinds: KindTable) -> None:
        design = designRegistry().lookup("random_v1").config_schema(n_points=6)

        config = build(mapping(design=design))

        assert config.design == design

    def test_the_same_mapping_gives_equal_configurations(self, kinds: KindTable) -> None:
        assert build() == build()

    def test_a_configuration_built_in_python_means_the_same_as_the_mapping(
        self, kinds: KindTable
    ) -> None:
        from_mapping = build()
        from_python = ComposedPolicyConfig(
            design=from_mapping.design,
            surrogate=from_mapping.surrogate,
            acquisition=from_mapping.acquisition,
            acquisition_optimizer=from_mapping.acquisition_optimizer,
        )

        assert from_python == from_mapping

    def test_the_example_of_the_specification_resolves(self, kinds: KindTable) -> None:
        # Specification 9.2: a boundary between two phases from binary labels. The optimizer is
        # the one the specification names, `botorch_mixed_v1`, registered by P5-13.
        text = """
        type: composed_v1
        design: {type: sobol_v1, n_points: 12}
        surrogate:
          type: variational_gp_classifier_v1
          kernel: {type: matern_v1, nu: 2.5, ard: true}
        acquisition: {type: straddle_v1, beta: 1.96}
        acquisition_optimizer: {type: botorch_mixed_v1}
        """

        config = validateConfig(ComposedPolicyConfig, parseConfig(text, "yaml"))

        assert config.surrogate.kernel.nu == 2.5  # type: ignore[attr-defined]
        assert config.acquisition.beta == 1.96  # type: ignore[attr-defined]
        assert config.model_phase_start == 12


class TestAnUnknownNestedTypeGivesAnErrorPath:
    """A mistake in a nested component is reported at its path (the second Done-when item)."""

    @pytest.mark.parametrize(
        "field", ["design", "surrogate", "acquisition", "acquisition_optimizer"]
    )
    def test_an_unknown_type_is_reported_at_the_type_of_its_field(
        self, kinds: KindTable, field: str
    ) -> None:
        error = refusal(mapping(**{field: {"type": "nothing_v1"}}))

        assert error.field_path == f"{field}.type"
        assert f"Unknown {field} type 'nothing_v1'" in str(error)

    def test_the_message_lists_the_registered_names_of_that_kind(
        self, kinds: KindTable
    ) -> None:
        text = str(refusal(mapping(design={"type": "nothing_v1", "n_points": 3})))

        assert "sobol_v1" in text
        assert "random_v1" in text

    def test_the_optimizer_message_lists_the_optimizers(self, kinds: KindTable) -> None:
        text = str(refusal(mapping(acquisition_optimizer={"type": "nothing_v1"})))

        assert "fake_search_v1" in text

    def test_a_wrong_setting_of_a_nested_component_is_reported_at_its_path(
        self, kinds: KindTable
    ) -> None:
        error = refusal(mapping(acquisition={"type": "ucb_v1", "beta": -1}))

        assert error.field_path == "acquisition.beta"

    def test_the_path_goes_as_deep_as_the_mistake(self, kinds: KindTable) -> None:
        error = refusal(
            mapping(
                surrogate={
                    "type": "single_task_gp_v1",
                    "kernel": {"type": "matern_v1", "nu": 7.0},
                }
            )
        )

        assert error.field_path == "surrogate.kernel.nu"

    def test_an_unknown_setting_of_a_nested_component_is_reported_at_its_path(
        self, kinds: KindTable
    ) -> None:
        error = refusal(mapping(design={"type": "sobol_v1", "n_points": 4, "wings": 2}))

        assert error.field_path == "design.wings"

    def test_every_problem_is_reported_together_with_its_path(self, kinds: KindTable) -> None:
        error = refusal(
            mapping(
                design={"type": "sobol_v1", "n_points": 0},
                acquisition={"type": "ucb_v1", "beta": -1},
                acquisition_optimizer={"type": "nothing_v1"},
            )
        )

        text = str(error)
        assert "3 problems" in text
        assert "design.n_points" in text
        assert "acquisition.beta" in text
        assert "acquisition_optimizer.type" in text

    def test_a_component_that_is_not_a_mapping_is_reported_at_its_field(
        self, kinds: KindTable
    ) -> None:
        error = refusal(mapping(design="sobol_v1"))

        assert error.field_path == "design"

    def test_a_top_level_mistake_is_reported_too(self, kinds: KindTable) -> None:
        assert refusal(mapping(type="composed_v2")).field_path == "type"
        assert refusal(mapping(extra_setting=1)).field_path == "extra_setting"

    def test_the_error_names_the_schema(self, kinds: KindTable) -> None:
        error = refusal(mapping(design={"type": "nothing_v1"}))

        assert error.component == "ComposedPolicyConfig"


class TestTheFourComponentsHaveNoDefault:
    """Which components suit a study is what the recipe of a goal knows (specification 5.7), so
    the schema does not guess.
    """

    @pytest.mark.parametrize("field", FIELDS[1:])
    def test_leaving_a_component_out_is_an_error_at_its_field(
        self, kinds: KindTable, field: str
    ) -> None:
        data = mapping()
        del data[field]

        error = refusal(data)

        assert error.field_path == field
        assert "Field required" in str(error)

    def test_leaving_all_four_out_reports_all_four(self, kinds: KindTable) -> None:
        text = str(refusal({"type": "composed_v1"}))

        assert "4 problems" in text
        for field in FIELDS[1:]:
            assert field in text

    def test_the_type_alone_is_not_a_policy(self, kinds: KindTable) -> None:
        with pytest.raises(ValidationError):
            ComposedPolicyConfig()  # type: ignore[call-arg]


class TestTheResolvedDictionaryIsWrittenOutInFull:
    """What a study stores: every default of every nested component, as JSON (the third of the
    Done-when items, specification 3.4 and 5.11).
    """

    def test_the_top_level_has_exactly_the_fields_of_the_schema(
        self, kinds: KindTable
    ) -> None:
        resolved = toResolvedConfig(build())

        assert set(resolved) == {
            "type",
            "design",
            "surrogate",
            "acquisition",
            "acquisition_optimizer",
            "model_phase_start",
            "duplicates",
            "encoder",
            "sampling",
        }

    def test_every_default_that_the_caller_left_out_is_written_down(
        self, kinds: KindTable
    ) -> None:
        resolved = toResolvedConfig(build())

        assert resolved["model_phase_start"] == 12
        assert resolved["duplicates"] == {
            "avoid_states": ["pending", "completed", "failed", "abandoned"],
            "max_redraws": 10,
        }
        assert resolved["encoder"] == toResolvedConfig(EncoderConfig())
        assert resolved["sampling"] == toResolvedConfig(FeasibleSamplingConfig())
        assert resolved["acquisition"] == {"type": "ucb_v1", "beta": 1.96}
        assert resolved["acquisition_optimizer"] == {"type": "fake_search_v1", "restarts": 3}
        assert resolved["design"]["type"] == "sobol_v1"
        assert resolved["design"]["n_points"] == 12
        assert "scramble" in resolved["design"]
        assert "count_existing_observations" in resolved["design"]

    def test_the_defaults_of_the_nested_surrogate_are_written_down_too(
        self, kinds: KindTable
    ) -> None:
        surrogate = toResolvedConfig(build())["surrogate"]

        assert surrogate["type"] == "single_task_gp_v1"
        for field in (
            "kernel",
            "likelihood",
            "outcome_transform",
            "fitter",
            "min_observations",
        ):
            assert field in surrogate, field
        assert surrogate["kernel"]["type"] == "botorch_default_v1"  # a nested component's own
        assert isinstance(surrogate["outcome_transform"], list)

    def test_every_nested_component_names_its_type(self, kinds: KindTable) -> None:
        resolved = toResolvedConfig(build())

        for field in FIELDS[1:]:
            assert isinstance(resolved[field]["type"], str)

    def test_a_value_the_caller_set_is_not_replaced_by_a_default(
        self, kinds: KindTable
    ) -> None:
        resolved = toResolvedConfig(
            build(
                mapping(
                    acquisition={"type": "ucb_v1", "beta": 3.0},
                    model_phase_start=5,
                    duplicates={"avoid_states": ["pending"]},
                )
            )
        )

        assert resolved["acquisition"]["beta"] == 3.0
        assert resolved["model_phase_start"] == 5
        assert resolved["duplicates"] == {"avoid_states": ["pending"], "max_redraws": 10}

    def test_the_dictionary_survives_json_unchanged(self, kinds: KindTable) -> None:
        resolved = toResolvedConfig(build())

        assert json.loads(json.dumps(resolved)) == resolved

    def test_validating_the_resolved_dictionary_gives_the_same_configuration(
        self, kinds: KindTable
    ) -> None:
        config = build()
        resolved = toResolvedConfig(config)

        again = validateConfig(ComposedPolicyConfig, json.loads(json.dumps(resolved)))

        assert again == config

    def test_resolving_is_a_fixed_point(self, kinds: KindTable) -> None:
        resolved = toResolvedConfig(build())

        assert toResolvedConfig(validateConfig(ComposedPolicyConfig, resolved)) == resolved

    def test_a_configuration_written_as_yaml_and_as_json_resolves_alike(
        self, kinds: KindTable
    ) -> None:
        as_json = json.dumps(mapping())
        as_yaml = (
            "type: composed_v1\n"
            "design: {type: sobol_v1, n_points: 12}\n"
            "surrogate: {type: single_task_gp_v1}\n"
            "acquisition: {type: ucb_v1}\n"
            "acquisition_optimizer: {type: fake_search_v1}\n"
        )

        a = toResolvedConfig(
            validateConfig(ComposedPolicyConfig, parseConfig(as_json, "json"))
        )
        b = toResolvedConfig(
            validateConfig(ComposedPolicyConfig, parseConfig(as_yaml, "yaml"))
        )

        assert a == b


class TestTheSwitchingRule:
    """`model_phase_start`: the number of completed trials from which the model phase begins,
    by default the design's own point count.
    """

    @pytest.mark.parametrize(
        "design",
        [
            {"type": "sobol_v1", "n_points": 12},
            {"type": "random_v1", "n_points": 5},
            {"type": "sobol_v1", "n_points": 1},
            {"type": "random_v1", "n_points": 200},
        ],
    )
    def test_by_default_it_is_the_number_of_points_of_the_design(
        self, kinds: KindTable, design: dict[str, Any]
    ) -> None:
        config = build(mapping(design=design))

        assert config.model_phase_start == design["n_points"]

    def test_it_is_a_number_once_validated_and_never_none(self, kinds: KindTable) -> None:
        config = build()

        assert type(config.model_phase_start) is int

    @pytest.mark.parametrize("start", [1, 3, 12, 40])
    def test_a_value_that_is_given_is_kept(self, kinds: KindTable, start: int) -> None:
        # Lower than the design's points hands over to the model earlier, higher keeps going.
        assert build(mapping(model_phase_start=start)).model_phase_start == start

    def test_it_follows_the_design_that_is_nested_and_not_a_default_of_its_own(
        self, kinds: KindTable
    ) -> None:
        a = build(mapping(design={"type": "sobol_v1", "n_points": 7}))
        b = build(mapping(design={"type": "sobol_v1", "n_points": 9}))

        assert (a.model_phase_start, b.model_phase_start) == (7, 9)

    @pytest.mark.parametrize("bad", [0, -3])
    def test_it_is_at_least_one(self, kinds: KindTable, bad: int) -> None:
        error = refusal(mapping(model_phase_start=bad))

        assert error.field_path == "model_phase_start"
        assert "greater than or equal to 1" in str(error)

    def test_an_explicit_null_is_refused_and_leaving_the_field_out_is_the_way(
        self, kinds: KindTable
    ) -> None:
        # Left out, it is filled in from the design. `null` is a value, and not an integer.
        error = refusal(mapping(model_phase_start=None))

        assert error.field_path == "model_phase_start"
        assert "valid integer" in str(error)
        assert build(mapping()).model_phase_start == 12

    @pytest.mark.parametrize("bad", [True, 2.5, "12", [12]])
    def test_it_is_a_whole_number(self, kinds: KindTable, bad: Any) -> None:
        assert refusal(mapping(model_phase_start=bad)).field_path == "model_phase_start"

    def test_a_design_with_no_point_count_needs_it_to_be_given(self, kinds: KindTable) -> None:
        defineDesignWithoutPointCount("countless_v1")

        with pytest.raises(ConfigError) as caught:
            validateConfig(ComposedPolicyConfig, mapping(design={"type": "countless_v1"}))

        text = str(caught.value)
        assert "model_phase_start is not set" in text
        assert "design 'countless_v1' has no 'n_points'" in text
        assert "set model_phase_start" in text

    @pytest.mark.parametrize("count", [0, -4])
    def test_a_design_whose_point_count_is_below_one_cannot_give_the_default(
        self, kinds: KindTable, count: int
    ) -> None:
        # The built-in designs bound `n_points` to at least 1, and a plugin's need not. The
        # field that this fills in is bounded too, and a value written into a field by a
        # validator is not checked again, so the default is checked here.
        defineDesignWithLooseCount("loose_v1")

        with pytest.raises(ConfigError, match="no 'n_points' of at least 1"):
            validateConfig(
                ComposedPolicyConfig, mapping(design={"type": "loose_v1", "n_points": count})
            )

    def test_a_point_count_that_is_a_bool_cannot_give_the_default(
        self, kinds: KindTable
    ) -> None:
        defineDesignWithLooseCount("flag_v1", count_type=bool)

        with pytest.raises(ConfigError, match="no 'n_points' of at least 1"):
            validateConfig(
                ComposedPolicyConfig, mapping(design={"type": "flag_v1", "n_points": True})
            )

    def test_a_loose_point_count_that_is_fine_gives_the_default(
        self, kinds: KindTable
    ) -> None:
        defineDesignWithLooseCount("loose_v1")

        config = build(mapping(design={"type": "loose_v1", "n_points": 9}))

        assert config.model_phase_start == 9

    def test_a_design_with_no_point_count_works_when_it_is_given(
        self, kinds: KindTable
    ) -> None:
        defineDesignWithoutPointCount("countless_v1")

        config = build(mapping(design={"type": "countless_v1"}, model_phase_start=6))

        assert config.model_phase_start == 6
        assert config.design.type == "countless_v1"

    def test_the_field_says_what_it_counts_and_what_the_default_is(self) -> None:
        description = ComposedPolicyConfig.model_fields["model_phase_start"].description

        assert description is not None
        assert "completed trials" in description
        assert "n_points" in description
        assert "do not count" in description  # pending, failed and abandoned trials


class TestTheDuplicateRuleInThePolicy:
    """`duplicates` is the nested rule, with its own defaults."""

    def test_by_default_every_state_is_avoided(self, kinds: KindTable) -> None:
        assert build().duplicates == DuplicateRuleConfig()
        assert build().duplicates.avoid_states == tuple(TrialState)

    def test_a_mapping_sets_it(self, kinds: KindTable) -> None:
        config = build(
            mapping(duplicates={"avoid_states": ["pending", "failed", "abandoned"]})
        )

        assert config.duplicates.avoid_states == (
            TrialState.pending,
            TrialState.failed,
            TrialState.abandoned,
        )

    def test_a_built_rule_is_accepted(self, kinds: KindTable) -> None:
        rule = DuplicateRuleConfig(avoid_states=[TrialState.pending])

        assert build(mapping(duplicates=rule)).duplicates == rule

    def test_a_mistake_in_the_rule_is_reported_at_its_path(self, kinds: KindTable) -> None:
        error = refusal(mapping(duplicates={"avoid_states": ["lost"]}))

        assert error.field_path == "duplicates.avoid_states[0]"

    def test_a_repeated_state_is_reported_at_its_field(self, kinds: KindTable) -> None:
        error = refusal(mapping(duplicates={"avoid_states": ["pending", "pending"]}))

        assert error.field_path == "duplicates.avoid_states"
        assert "more than once" in str(error)

    def test_an_unknown_setting_of_the_rule_is_reported_at_its_path(
        self, kinds: KindTable
    ) -> None:
        assert (
            refusal(mapping(duplicates={"tolerance": 0.1})).field_path
            == "duplicates.tolerance"
        )


class TestTheEncoderAndSamplingSettings:
    """They are written out in the resolved configuration and reach the policy's parts."""

    def test_by_default_they_are_the_defaults_of_their_schemas(self, kinds: KindTable) -> None:
        config = build()

        assert config.encoder == EncoderConfig()
        assert config.sampling == FeasibleSamplingConfig()

    def test_a_mapping_sets_them(self, kinds: KindTable) -> None:
        config = build(mapping(sampling={"max_rounds": 3}, encoder={"max_ordinal_columns": 4}))

        assert config.sampling.max_rounds == 3
        assert config.encoder.max_ordinal_columns == 4

    def test_a_mistake_in_them_is_reported_at_their_path(self, kinds: KindTable) -> None:
        assert refusal(mapping(sampling={"max_rounds": 0})).field_path == "sampling.max_rounds"
        assert refusal(mapping(encoder={"nonsense": 1})).field_path == "encoder.nonsense"

    def test_they_survive_json(self, kinds: KindTable) -> None:
        config = build(mapping(sampling={"max_rounds": 3}))
        resolved = toResolvedConfig(config)

        assert validateConfig(ComposedPolicyConfig, json.loads(json.dumps(resolved))) == config


class TestTheSchemaItself:
    """The schema follows the rules of every configuration (specification 10.8)."""

    def test_it_is_a_component_configuration_with_its_type_pinned(self) -> None:
        assert issubclass(ComposedPolicyConfig, ComponentConfig)
        with pytest.raises(ValidationError, match="type"):
            ComposedPolicyConfig(type="composed_v2")  # type: ignore[arg-type]

    def test_every_field_has_a_description_that_says_something(self) -> None:
        for name, field in ComposedPolicyConfig.model_fields.items():
            assert field.description is not None, name
            assert len(field.description) > 80, name

    def test_the_four_components_are_declared_as_components_of_their_kinds(self) -> None:
        from planexs.core.ComponentOf import ComponentOf

        kinds_of = {
            name: next(m.kind for m in field.metadata if isinstance(m, ComponentOf))
            for name, field in ComposedPolicyConfig.model_fields.items()
            if any(isinstance(m, ComponentOf) for m in field.metadata)
        }

        assert kinds_of == {
            "design": "design",
            "surrogate": "surrogate",
            "acquisition": "acquisition",
            "acquisition_optimizer": "acquisition_optimizer",
        }

    def test_the_encoder_and_sampling_settings_are_held_with_their_own_defaults(self) -> None:
        # The policy builds its encoder and its constraints from them, as `RandomPolicyConfig`
        # does (roadmap task P6-03): no other part of a study says where they live.
        assert ComposedPolicyConfig.model_fields["encoder"].annotation is EncoderConfig
        assert (
            ComposedPolicyConfig.model_fields["sampling"].annotation is FeasibleSamplingConfig
        )
        assert RandomPolicyConfig.model_fields["encoder"].annotation is EncoderConfig
        assert RandomPolicyConfig.model_fields["sampling"].annotation is FeasibleSamplingConfig

    def test_the_schema_holds_no_policy_value_beyond_the_documented_ones(self) -> None:
        assert set(ComposedPolicyConfig.model_fields) == {
            "type",
            "design",
            "surrogate",
            "acquisition",
            "acquisition_optimizer",
            "model_phase_start",
            "duplicates",
            "encoder",
            "sampling",
        }
