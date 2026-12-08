"""Unit tests for `dumpDocument`, the JSON text that the repositories store (roadmap task
P8-03, ADR-0014 decision 9).
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from planexs.core.ConfigError import ConfigError
from planexs.persistence.dumpDocument import dumpDocument

WHERE = "snapshot file 'study.json'"
COMPONENT = "repository 'json_v1'"


def dump(document: Any) -> str:
    return dumpDocument(document, where=WHERE, component=COMPONENT)


class TestTheText:
    def test_it_is_indented_by_two_spaces(self) -> None:
        assert dump({"a": {"b": [1, 2]}}) == (
            '{\n  "a": {\n    "b": [\n      1,\n      2\n    ]\n  }\n}\n'
        )

    def test_it_ends_with_one_newline(self) -> None:
        text = dump({"a": 1})

        assert text.endswith("}\n") and not text.endswith("\n\n")

    def test_the_keys_keep_the_order_of_the_document(self) -> None:
        text = dump({"zebra": 1, "apple": 2, "mango": 3})

        assert list(json.loads(text)) == ["zebra", "apple", "mango"]
        assert text.index("zebra") < text.index("apple") < text.index("mango")

    def test_text_that_is_not_ascii_is_written_as_it_is(self) -> None:
        # The file is UTF-8, so a person reads the name that was typed and not an escape.
        text = dump({"name": "réacteur Å, 反応"})

        assert "réacteur Å, 反応" in text
        assert "\\u" not in text

    def test_it_reads_back_to_the_document(self) -> None:
        document = {
            "n": None,
            "flag": True,
            "x": 0.1,
            "items": [1, "two", [3.5], {"k": None}],
            "text": 'quote " backslash \\ newline \n tab \t',
        }

        assert json.loads(dump(document)) == document

    def test_an_integer_of_any_size_is_exact(self) -> None:
        big = 2**127 + 123456789

        text = dump({"entropy": big})

        assert f'"entropy": {big}' in text
        assert json.loads(text)["entropy"] == big

    def test_a_float_keeps_its_shortest_exact_form(self) -> None:
        text = dump({"x": 0.1, "y": 1e-9, "z": 1.0})

        assert '"x": 0.1' in text and '"y": 1e-09' in text and '"z": 1.0' in text

    def test_negative_zero_and_large_floats_are_valid_json(self) -> None:
        assert json.loads(dump({"a": -0.0, "b": 1e308}))["b"] == 1e308

    def test_an_empty_document_is_written(self) -> None:
        assert dump({}) == "{}\n"

    def test_it_uses_unix_newlines_only(self) -> None:
        assert "\r" not in dump({"a": [1, {"b": 2}]})


class TestANumberThatJsonCannotHold:
    @pytest.mark.parametrize(
        "bad", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"]
    )
    def test_it_is_refused_and_never_written_as_nan_or_infinity(self, bad: float) -> None:
        with pytest.raises(ConfigError, match="not a finite number"):
            dump({"x": bad})

    def test_the_error_names_the_document_the_component_and_the_place(self) -> None:
        document = {"trials": [{"id": 0}, {"id": 1, "values": {"cost": math.inf}}]}

        with pytest.raises(ConfigError) as caught:
            dump(document)

        assert WHERE in caught.value.message
        assert caught.value.component == COMPONENT
        assert caught.value.field_path == "trials[1].values.cost"
        assert "trials[1].values.cost" in caught.value.message
        assert caught.value.suggestion is not None

    def test_a_number_in_a_tuple_is_found_too(self) -> None:
        with pytest.raises(ConfigError) as caught:
            dump({"points": ((0.0, 1.0), (2.0, math.nan))})

        assert caught.value.field_path == "points[1][1]"

    def test_the_first_one_is_reported_in_document_order(self) -> None:
        with pytest.raises(ConfigError) as caught:
            dump({"a": {"b": math.nan}, "c": math.inf})

        assert caught.value.field_path == "a.b"

    def test_the_cause_is_kept(self) -> None:
        with pytest.raises(ConfigError) as caught:
            dump({"x": math.nan})

        assert isinstance(caught.value.__cause__, ValueError)

    def test_a_number_at_the_top_of_a_path_without_a_key_has_no_blank_path(self) -> None:
        # A list at the top level: the path of its first item is `[0]`, not `.[0]`.
        with pytest.raises(ConfigError) as caught:
            dump([math.nan])

        assert caught.value.field_path == "[0]"

    def test_a_circular_document_is_refused_and_not_a_crash(self) -> None:
        document: dict[str, Any] = {}
        document["self"] = document

        with pytest.raises(ConfigError, match="Cannot write"):
            dump(document)


class TestAValueThatIsNotPlainData:
    @pytest.mark.parametrize(
        "value",
        [object(), {1, 2}, b"bytes", lambda: 0],
        ids=["object", "set", "bytes", "lambda"],
    )
    def test_it_is_refused_and_the_error_says_so(self, value: object) -> None:
        with pytest.raises(ConfigError, match="not plain data") as caught:
            dump({"x": value})

        assert WHERE in caught.value.message
        assert caught.value.component == COMPONENT
        assert isinstance(caught.value.__cause__, TypeError)
