"""The configuration of the `pareto_front_v1` analysis (roadmap task P7-03, spec 5.12)."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

import planexs.analyses  # noqa: F401
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.ParetoFrontConfig import ParetoFrontConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.resolveComponent import resolveComponent
from planexs.core.toResolvedConfig import toResolvedConfig


class TestDefaults:
    """The defaults are written in the schema and nowhere else."""

    def test_the_default_front_is_of_observed_values_with_the_constraints_applied(
        self,
    ) -> None:
        config = ParetoFrontConfig()
        assert config.type == "pareto_front_v1"
        assert config.source == "observed"
        assert config.respect_outcome_constraints is True

    def test_every_field_is_described(self) -> None:
        for name, field in ParetoFrontConfig.model_fields.items():
            assert field.description and len(field.description) > 40, name

    def test_the_resolved_configuration_writes_every_default_out(self) -> None:
        resolved = resolveComponent(analysisRegistry(), {"type": "pareto_front_v1"})
        data = toResolvedConfig(resolved.config)
        assert data == {
            "type": "pareto_front_v1",
            "source": "observed",
            "respect_outcome_constraints": True,
        }
        assert json.loads(json.dumps(data)) == data


class TestValidation:
    """What the schema refuses."""

    def test_the_posterior_mean_is_a_valid_source(self) -> None:
        assert ParetoFrontConfig(source="posterior_mean").source == "posterior_mean"

    def test_another_source_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="source"):
            ParetoFrontConfig(source="predicted")  # type: ignore[arg-type]

    def test_the_type_is_pinned_to_the_registered_name(self) -> None:
        with pytest.raises(ValidationError, match="type"):
            ParetoFrontConfig(type="best_observed_v1")  # type: ignore[arg-type]

    def test_the_flag_is_a_strict_boolean(self) -> None:
        with pytest.raises(ValidationError, match="respect_outcome_constraints"):
            ParetoFrontConfig(respect_outcome_constraints="yes")  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match="respect_outcome_constraints"):
            ParetoFrontConfig(respect_outcome_constraints=1)  # type: ignore[arg-type]

    def test_an_unknown_field_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            ParetoFrontConfig(n_candidates=10)  # type: ignore[call-arg]

    def test_the_registry_reports_an_unknown_field_with_its_path(self) -> None:
        with pytest.raises(ConfigError, match="n_candidates"):
            resolveComponent(
                analysisRegistry(), {"type": "pareto_front_v1", "n_candidates": 3}
            )


class TestTheRegistryEntry:
    """What the entry holds."""

    def test_the_entry_is_registered_with_its_schema(self) -> None:
        entry = analysisRegistry().lookup("pareto_front_v1")
        assert entry.config_schema is ParetoFrontConfig

    def test_the_description_is_one_line(self) -> None:
        description = analysisRegistry().lookup("pareto_front_v1").description
        assert description and "\n" not in description
