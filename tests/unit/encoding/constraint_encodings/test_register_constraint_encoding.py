"""Unit tests for the registration of constraint encodings (roadmap task P10-05,
specification 5.5, 5.12).
"""

from __future__ import annotations

from typing import Any, Literal

import pytest
from constraint_encoding_fakes import (
    FLOOR,
    FloorEncodingConfig,
    RowFloorRule,
    registerFloor,
)
from pydantic import Field

import planexs.optimizers  # noqa: F401
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.encoding.constraint_encodings.AbstractConstraintEncodingRule import (
    AbstractConstraintEncodingRule,
)
from planexs.encoding.constraint_encodings.constraintEncodingRegistry import (
    constraintEncodingRegistry,
)
from planexs.encoding.constraint_encodings.LinearConstraintEncodingRule import (
    LinearConstraintEncodingRule,
)
from planexs.encoding.constraint_encodings.NonlinearConstraintEncodingRule import (
    NonlinearConstraintEncodingRule,
)
from planexs.encoding.constraint_encodings.registerConstraintEncoding import (
    registerConstraintEncoding,
)


def register(rule: Any, config: type[ComponentConfig] = FloorEncodingConfig) -> Any:
    """Registers `rule` under the toy name."""
    return registerConstraintEncoding(FLOOR, config=config, description="For tests.")(rule)


class TestTheBuiltInEncodings:
    def test_the_two_constraint_types_have_one(self) -> None:
        assert constraintEncodingRegistry().names() == ["linear", "nonlinear"]

    @pytest.mark.parametrize(
        ("name", "rule", "needs"),
        [
            ("linear", LinearConstraintEncodingRule, {"constraints:linear"}),
            ("nonlinear", NonlinearConstraintEncodingRule, {"constraints:nonlinear"}),
        ],
    )
    def test_the_builder_is_the_rule_and_the_rule_says_what_it_needs(
        self, name: str, rule: type, needs: set[str]
    ) -> None:
        entry = constraintEncodingRegistry().lookup(name)

        assert entry.builder is rule
        assert entry.builder.optimizer_needs == needs

    @pytest.mark.parametrize("name", ["linear", "nonlinear"])
    def test_what_it_needs_is_in_the_vocabulary_once_the_optimizers_are_loaded(
        self, name: str
    ) -> None:
        vocabulary = KindTable.default().vocabulary

        for tag in constraintEncodingRegistry().lookup(name).builder.optimizer_needs:
            assert tag in vocabulary


class TestRegistration:
    def test_the_class_is_returned_and_registered(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        assert register(RowFloorRule) is RowFloorRule
        assert constraintEncodingRegistry().lookup(FLOOR).builder is RowFloorRule

    def test_a_type_that_needs_nothing_of_optimizers_says_so_with_an_empty_set(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        class NeedsNothing(RowFloorRule):
            optimizer_needs = frozenset()

        register(NeedsNothing)

        assert constraintEncodingRegistry().lookup(FLOOR).builder is NeedsNothing

    def test_a_class_that_is_not_a_rule_is_refused(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        class NotARule:
            optimizer_needs: frozenset[str] = frozenset()

        with pytest.raises(RegistryError, match="not a subclass"):
            register(NotARule)
        assert FLOOR not in constraintEncodingRegistry()

    @pytest.mark.parametrize(
        "needs",
        [None, "constraints:linear", {"constraints:linear"}, frozenset({1})],
        ids=["missing", "a string", "a mutable set", "not a tag"],
    )
    def test_a_rule_that_does_not_say_what_it_needs_is_refused(
        self, needs: object, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        class Undeclared(AbstractConstraintEncodingRule[Any]):
            pass

        if needs is not None:
            Undeclared.optimizer_needs = needs  # type: ignore[assignment]

        with pytest.raises(RegistryError) as caught:
            register(Undeclared)

        assert caught.value.field_path == "optimizer_needs"
        assert "Undeclared" in caught.value.message
        assert FLOOR not in constraintEncodingRegistry()

    def test_a_schema_that_is_not_pinned_to_the_name_is_refused(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        class OtherConfig(ComponentConfig):
            type: Literal["toy_other_v1"] = Field(
                default="toy_other_v1", description="Another name."
            )

        with pytest.raises(RegistryError, match="pinned to the registered name"):
            register(RowFloorRule, config=OtherConfig)

    def test_a_name_is_registered_once(
        self, isolatedConstraintEncodingKind: KindTable
    ) -> None:
        registerFloor()

        with pytest.raises(RegistryError, match="already registered"):
            register(RowFloorRule)
