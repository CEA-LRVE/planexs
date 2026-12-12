"""Unit tests for `PolicyError` (roadmap task P6-10, specification 3.6, 10.10)."""

from __future__ import annotations

import pytest

from planexs.core.PlanexsError import PlanexsError
from planexs.domain.ParameterizationError import ParameterizationError
from planexs.policies.PolicyError import PolicyError


class TestPolicyError:
    def test_it_is_a_planexs_error(self) -> None:
        assert issubclass(PolicyError, PlanexsError)

    def test_it_is_not_a_value_error_or_a_parameterization_error(self) -> None:
        # It is a defect of the policy, not a bad value that a caller gave: code that catches
        # the errors of bad input does not catch it by accident.
        assert not issubclass(PolicyError, ValueError)
        assert not issubclass(PolicyError, ParameterizationError)

    def test_it_renders_the_policy_the_field_and_the_fix(self) -> None:
        error = PolicyError(
            "The policy 'p_v1' returned 1 suggestion(s) for an ask of 2.",
            component="policy 'p_v1'",
            field_path="suggestions",
            suggestion="return exactly 2 suggestions",
        )

        assert str(error).splitlines() == [
            "The policy 'p_v1' returned 1 suggestion(s) for an ask of 2.",
            "Component: policy 'p_v1'",
            "Field: suggestions",
            "Suggestion: return exactly 2 suggestions",
        ]

    def test_it_can_be_caught_as_the_base_class(self) -> None:
        with pytest.raises(PlanexsError):
            raise PolicyError("a policy broke its contract")
