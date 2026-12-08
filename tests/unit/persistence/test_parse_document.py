"""Unit tests for `parseDocument`, which reads the JSON text that the repositories store
(roadmap task P8-03, ADR-0014 decision 9).

Every refusal checks the same three things: it is a `ConfigError`, it names what was being read
(for a file, its path), and it names the repository.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from planexs.core.ConfigError import ConfigError
from planexs.persistence.dumpDocument import dumpDocument
from planexs.persistence.parseDocument import parseDocument

WHERE = "snapshot file '/data/study.json'"
COMPONENT = "repository 'json_v1'"


def parse(text: str) -> dict[str, Any]:
    return parseDocument(text, where=WHERE, component=COMPONENT)


def refusal(text: str) -> ConfigError:
    """The error that reading `text` raises, after checking what every refusal shares."""
    with pytest.raises(ConfigError) as caught:
        parse(text)
    assert WHERE in caught.value.message
    assert caught.value.message.startswith(f"Cannot read {WHERE}: ")
    assert caught.value.component == COMPONENT
    return caught.value


class TestAValidDocument:
    def test_an_object_is_returned_as_plain_data(self) -> None:
        document = parse('{"a": 1, "b": [true, null, "x", 2.5], "c": {"d": {}}}')

        assert document == {"a": 1, "b": [True, None, "x", 2.5], "c": {"d": {}}}

    def test_an_empty_object_is_a_document_and_the_model_decides_whether_it_is_valid(
        self,
    ) -> None:
        assert parse("{}") == {}

    def test_it_reads_what_dump_document_wrote(self) -> None:
        document = {"entropy": 2**127 + 5, "name": "réacteur", "x": [0.1, 1e-9, None]}
        text = dumpDocument(document, where=WHERE, component=COMPONENT)

        assert parse(text) == document

    def test_an_integer_of_any_size_is_exact(self) -> None:
        big = 2**127 + 123456789

        assert parse(f'{{"entropy": {big}}}') == {"entropy": big}

    def test_surrounding_white_space_is_accepted(self) -> None:
        assert parse('  \n\t{"a": 1}\n\n') == {"a": 1}

    def test_the_same_key_in_two_different_objects_is_fine(self) -> None:
        assert parse('{"a": {"k": 1}, "b": {"k": 2}, "c": [{"k": 3}, {"k": 4}]}')["b"] == {
            "k": 2
        }


class TestADuplicateKey:
    def test_at_the_top_level(self) -> None:
        error = refusal('{"name": "a", "name": "b"}')

        assert "'name' is written twice" in error.message
        assert error.suggestion is not None

    def test_in_a_nested_object(self) -> None:
        error = refusal('{"trials": [{"id": 0, "id": 1}]}')

        assert "'id' is written twice" in error.message

    def test_when_both_values_are_equal(self) -> None:
        # Equal values are still a duplicate: a person who merged two files should know.
        refusal('{"a": 1, "a": 1}')

    def test_the_second_value_does_not_win(self) -> None:
        with pytest.raises(ConfigError):
            parse('{"ask_count": 3, "ask_count": 9}')


class TestAConstantThatIsNotJson:
    @pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
    def test_it_is_refused_and_named(self, constant: str) -> None:
        error = refusal(f'{{"x": {constant}}}')

        assert constant in error.message and "not valid JSON" in error.message

    def test_it_is_refused_inside_a_list(self) -> None:
        refusal('{"x": [0.0, NaN]}')


class TestTextThatIsNotJson:
    @pytest.mark.parametrize(
        "text",
        [
            "",
            "   \n",
            "{",
            '{"a": ',
            '{"a": 1,}',
            "{'a': 1}",
            '{"a": 1} trailing',
            "not json at all",
            '{"a": tru}',
            '{"a": "unterminated}',
            "﻿{}",
        ],
        ids=[
            "empty",
            "blank",
            "truncated at the brace",
            "truncated at a value",
            "trailing comma",
            "single quotes",
            "text after the object",
            "prose",
            "a misspelt literal",
            "an unterminated string",
            "a byte order mark",
        ],
    )
    def test_it_is_refused(self, text: str) -> None:
        error = refusal(text)

        assert "not valid JSON" in error.message
        assert error.suggestion is not None

    def test_the_line_and_the_column_are_given(self) -> None:
        error = refusal('{\n  "a": 1,\n  "b": oops\n}')

        assert "line 3, column 8" in error.message

    def test_the_cause_is_the_parsers_error(self) -> None:
        error = refusal("{")

        assert isinstance(error.__cause__, json.JSONDecodeError)

    def test_a_file_cut_in_half_is_refused(self) -> None:
        text = dumpDocument(
            {"format_version": 1, "trials": [{"id": 0}, {"id": 1}]},
            where=WHERE,
            component=COMPONENT,
        )

        refusal(text[: len(text) // 2])


class TestAValueThatIsNotAnObject:
    @pytest.mark.parametrize(
        ("text", "kind"),
        [
            ("[1, 2]", "array"),
            ("[]", "array"),
            ('"text"', "string"),
            ("42", "number"),
            ("4.5", "number"),
            ("true", "boolean"),
            ("false", "boolean"),
            ("null", "null"),
        ],
    )
    def test_it_is_refused_and_says_what_it_found(self, text: str, kind: str) -> None:
        error = refusal(text)

        assert f"it holds a JSON {kind}" in error.message
        assert "a snapshot is an object" in error.message


class TestWhatTheParserCannotTake:
    def test_an_integer_with_too_many_digits_is_refused_and_not_a_crash(self) -> None:
        # Python limits the digits of an integer that it converts from text.
        error = refusal('{"x": ' + "9" * 5000 + "}")

        assert "cannot be parsed" in error.message

    def test_nesting_that_is_too_deep_is_refused_and_not_a_crash(self) -> None:
        error = refusal("[" * 100_000 + "]" * 100_000)

        assert "cannot be parsed" in error.message


class TestReadingRunsNoCode:
    def test_a_text_that_looks_like_code_is_data(self) -> None:
        document = parse('{"name": "__import__(\'os\').system(\'true\')", "k": "os.system"}')

        assert document == {"name": "__import__('os').system('true')", "k": "os.system"}

    def test_a_key_that_names_a_class_is_a_key_and_nothing_more(self) -> None:
        document = parse('{"__class__": "builtins.object", "__reduce__": ["os.system", "x"]}')

        assert set(document) == {"__class__", "__reduce__"}
        assert type(document) is dict
