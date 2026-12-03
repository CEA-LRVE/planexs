"""Unit tests for `parameterizationKey` (roadmap task P7-04).

It moved out of `best_posterior_mean_v1`, where it was private, now that a second analysis
needs it. What is tested: equal parameterizations give the same key whatever their order, and
different ones give different keys, so that the key can group trials and drop repeats.
"""

from __future__ import annotations

from planexs.analyses.parameterizationKey import parameterizationKey


class TestTheKey:
    def test_the_same_mapping_in_another_order_gives_the_same_key(self) -> None:
        assert parameterizationKey({"a": 1, "b": 2.5}) == parameterizationKey(
            {"b": 2.5, "a": 1}
        )

    def test_a_different_value_gives_a_different_key(self) -> None:
        assert parameterizationKey({"a": 1, "b": 2.5}) != parameterizationKey(
            {"a": 1, "b": 2.6}
        )

    def test_a_different_name_gives_a_different_key(self) -> None:
        assert parameterizationKey({"a": 1}) != parameterizationKey({"b": 1})

    def test_an_extra_parameter_gives_a_different_key(self) -> None:
        assert parameterizationKey({"a": 1}) != parameterizationKey({"a": 1, "b": 2})

    def test_the_items_are_sorted_by_name(self) -> None:
        key = parameterizationKey({"z": 1, "a": "x", "m": True})

        assert [name for name, _ in key] == ["a", "m", "z"]

    def test_the_key_is_hashable_so_it_groups_and_deduplicates(self) -> None:
        keys = {
            parameterizationKey({"a": 1, "b": 2}),
            parameterizationKey({"b": 2, "a": 1}),
            parameterizationKey({"a": 1, "b": 3}),
        }

        assert len(keys) == 2

    def test_values_of_every_type_a_parameter_takes_are_accepted(self) -> None:
        key = parameterizationKey({"r": 0.5, "i": 3, "c": "red", "f": False})

        assert dict(key) == {"r": 0.5, "i": 3, "c": "red", "f": False}

    def test_an_empty_parameterization_gives_the_empty_key(self) -> None:
        assert parameterizationKey({}) == ()
