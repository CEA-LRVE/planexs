"""Unit tests for `capabilityReport` (specification 5.12, FR25, FR26)."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any

import pytest

from planexs.core.capabilityReport import capabilityReport
from planexs.core.CapabilityVocabulary import CapabilityVocabulary
from planexs.core.checkCompatibility import checkCompatibility
from planexs.core.CompatibilityError import CompatibilityError
from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.DeclaredParticipant import DeclaredParticipant
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError

MakeEntry = Callable[..., ComponentEntry]

TAGS = {
    "goal:optimize": "The goal is to optimize outcomes.",
    "outputs:multi": "Several outcomes.",
    "outputs:single": "One outcome.",
    "posterior:gaussian": "The posterior is jointly Gaussian.",
    "space:categorical": "The search space has unordered choices.",
}


@pytest.fixture
def table(vocabulary: CapabilityVocabulary) -> KindTable:
    """A kind table whose vocabulary holds the tags above and that has no components."""
    for tag, description in TAGS.items():
        vocabulary.register(tag, description)
    return KindTable(vocabulary)


def declared(label: str, needs: Iterable[str] = (), supports: Iterable[str] = ()) -> Any:
    return DeclaredParticipant(label, needs=frozenset(needs), supports=frozenset(supports))


class TestShape:
    def test_nothing_declared_gives_an_empty_report(self, table: KindTable) -> None:
        assert capabilityReport([], table) == {"participants": [], "needs": [], "unmet": []}

    def test_the_keys_come_in_a_fixed_order(self, table: KindTable) -> None:
        report = capabilityReport([declared("goal")], table)
        assert list(report) == ["participants", "needs", "unmet"]

    def test_a_participant_is_listed_with_its_label_needs_and_supports(
        self, table: KindTable
    ) -> None:
        report = capabilityReport(
            [declared("acquisition", needs={"goal:optimize"}, supports={"outputs:single"})],
            table,
        )
        assert report["participants"] == [
            {
                "label": "acquisition",
                "needs": ["goal:optimize"],
                "supports": ["outputs:single"],
            }
        ]
        assert list(report["participants"][0]) == ["label", "needs", "supports"]

    def test_labels_are_kept_exactly_as_given(self, table: KindTable) -> None:
        report = capabilityReport(
            [declared("Goal 'Optimize_V1'", needs={"goal:optimize"})], table
        )
        assert report["participants"][0]["label"] == "Goal 'Optimize_V1'"
        assert report["needs"][0]["needed_by"] == ["Goal 'Optimize_V1'"]

    def test_a_participant_that_declares_nothing_is_still_listed(
        self, table: KindTable
    ) -> None:
        report = capabilityReport([declared("problem")], table)
        assert report["participants"] == [{"label": "problem", "needs": [], "supports": []}]

    def test_the_rows_of_needs_have_the_tag_description_and_both_label_lists(
        self, table: KindTable
    ) -> None:
        report = capabilityReport(
            [
                declared("acquisition", needs={"goal:optimize"}),
                declared("goal", supports={"goal:optimize"}),
            ],
            table,
        )
        assert report["needs"] == [
            {
                "tag": "goal:optimize",
                "description": "The goal is to optimize outcomes.",
                "needed_by": ["acquisition"],
                "supported_by": ["goal"],
            }
        ]
        assert list(report["needs"][0]) == ["tag", "description", "needed_by", "supported_by"]

    def test_a_support_nobody_needs_has_no_row(self, table: KindTable) -> None:
        report = capabilityReport([declared("goal", supports={"goal:optimize"})], table)
        assert report["needs"] == []
        assert report["participants"][0]["supports"] == ["goal:optimize"]


class TestOrdering:
    def test_participants_keep_the_order_given(self, table: KindTable) -> None:
        report = capabilityReport([declared("c"), declared("a"), declared("b")], table)
        assert [entry["label"] for entry in report["participants"]] == ["c", "a", "b"]

    def test_the_tags_of_a_participant_are_sorted(self, table: KindTable) -> None:
        report = capabilityReport(
            [
                declared(
                    "x",
                    needs={"space:categorical", "goal:optimize", "outputs:multi"},
                    supports={"posterior:gaussian", "outputs:single"},
                )
            ],
            table,
        )
        entry = report["participants"][0]
        assert entry["needs"] == ["goal:optimize", "outputs:multi", "space:categorical"]
        assert entry["supports"] == ["outputs:single", "posterior:gaussian"]

    def test_the_rows_are_sorted_by_tag(self, table: KindTable) -> None:
        report = capabilityReport(
            [declared("x", needs={"space:categorical", "goal:optimize", "outputs:multi"})],
            table,
        )
        assert [row["tag"] for row in report["needs"]] == [
            "goal:optimize",
            "outputs:multi",
            "space:categorical",
        ]

    def test_needed_by_and_supported_by_keep_the_order_of_the_participants(
        self, table: KindTable
    ) -> None:
        report = capabilityReport(
            [
                declared("z-need", needs={"goal:optimize"}),
                declared("b-support", supports={"goal:optimize"}),
                declared("a-need", needs={"goal:optimize"}),
                declared("a-support", supports={"goal:optimize"}),
            ],
            table,
        )
        row = report["needs"][0]
        assert row["needed_by"] == ["z-need", "a-need"]
        assert row["supported_by"] == ["b-support", "a-support"]

    def test_the_order_of_the_participants_changes_the_lists_and_nothing_else(
        self, table: KindTable
    ) -> None:
        participants = [
            declared("a", needs={"goal:optimize"}),
            declared("b", needs={"goal:optimize"}),
            declared("goal", supports={"goal:optimize"}),
        ]
        forward = capabilityReport(participants, table)
        backward = capabilityReport(participants[::-1], table)
        assert forward["needs"][0]["needed_by"] == ["a", "b"]
        assert backward["needs"][0]["needed_by"] == ["b", "a"]
        assert forward["unmet"] == backward["unmet"] == []


class TestUnmetNeeds:
    def test_an_unmet_need_is_listed_and_not_raised(self, table: KindTable) -> None:
        report = capabilityReport([declared("acquisition", needs={"goal:optimize"})], table)
        assert report["unmet"] == ["goal:optimize"]
        assert report["needs"][0]["supported_by"] == []

    def test_unmet_needs_are_sorted_and_met_ones_are_left_out(self, table: KindTable) -> None:
        report = capabilityReport(
            [
                declared("a", needs={"space:categorical", "goal:optimize", "outputs:multi"}),
                declared("b", supports={"outputs:multi"}),
            ],
            table,
        )
        assert report["unmet"] == ["goal:optimize", "space:categorical"]
        assert [row["tag"] for row in report["needs"]] == [
            "goal:optimize",
            "outputs:multi",
            "space:categorical",
        ]

    def test_a_need_met_by_the_participant_that_has_it_is_met(self, table: KindTable) -> None:
        report = capabilityReport(
            [declared("self", needs={"goal:optimize"}, supports={"goal:optimize"})], table
        )
        assert report["unmet"] == []
        row = report["needs"][0]
        assert row["needed_by"] == row["supported_by"] == ["self"]

    @pytest.mark.parametrize(
        "participants",
        [
            [],
            [declared("a", needs={"goal:optimize"}, supports={"goal:optimize"})],
            [
                declared("a", needs={"goal:optimize"}),
                declared("b", supports={"goal:optimize"}),
            ],
            [declared("a", needs={"goal:optimize"})],
            [
                declared("a", needs={"goal:optimize", "outputs:multi"}),
                declared("b", supports={"outputs:multi"}),
            ],
        ],
    )
    def test_unmet_is_empty_exactly_when_the_check_passes(
        self, table: KindTable, participants: list[Any]
    ) -> None:
        report = capabilityReport(participants, table)
        try:
            checkCompatibility(participants, table)
            passes = True
        except CompatibilityError:
            passes = False
        assert (report["unmet"] == []) is passes

    def test_the_unmet_tags_are_the_ones_the_error_lists(self, table: KindTable) -> None:
        participants = [
            declared("a", needs={"space:categorical", "goal:optimize"}),
            declared("b", needs={"outputs:multi"}, supports={"outputs:multi"}),
        ]
        with pytest.raises(CompatibilityError) as caught:
            checkCompatibility(participants, table)
        report = capabilityReport(participants, table)
        assert report["unmet"] == ["goal:optimize", "space:categorical"]
        for tag in report["unmet"]:
            assert repr(tag) in str(caught.value)
        assert "'outputs:multi'" not in str(caught.value)


class TestTagsAreChecked:
    def test_an_unknown_need_is_refused(self, table: KindTable) -> None:
        with pytest.raises(RegistryError) as caught:
            capabilityReport([declared("goal 'x_v1'", needs={"goal:optimise"})], table)
        assert "goal:optimise" in str(caught.value)
        assert "goal 'x_v1'" in str(caught.value)

    def test_an_unknown_support_is_refused(self, table: KindTable) -> None:
        with pytest.raises(RegistryError) as caught:
            capabilityReport([declared("problem", supports={"space:unheard_of"})], table)
        assert "space:unheard_of" in str(caught.value)

    def test_a_malformed_tag_is_refused(self, table: KindTable) -> None:
        with pytest.raises(RegistryError):
            capabilityReport([declared("problem", needs={"Not A Tag"})], table)

    def test_the_first_bad_tag_in_the_order_given_is_reported(self, table: KindTable) -> None:
        participants = [
            declared("first", supports={"space:nope_one"}),
            declared("second", needs={"space:nope_two"}),
        ]
        with pytest.raises(RegistryError) as caught:
            capabilityReport(participants, table)
        assert "space:nope_one" in str(caught.value)

    def test_the_report_refuses_what_the_check_refuses(self, table: KindTable) -> None:
        participants = [declared("p", needs={"goal:optimize"}, supports={"space:nope"})]
        with pytest.raises(RegistryError) as from_check:
            checkCompatibility(participants, table)
        with pytest.raises(RegistryError) as from_report:
            capabilityReport(participants, table)
        assert str(from_report.value) == str(from_check.value)


class TestReading:
    def test_each_participant_is_read_once(self, table: KindTable) -> None:
        reads = {"needs": 0, "supports": 0}

        class Counting:
            label = "counting"

            @property
            def needs(self) -> frozenset[str]:
                reads["needs"] += 1
                return frozenset({"goal:optimize"})

            @property
            def supports(self) -> frozenset[str]:
                reads["supports"] += 1
                return frozenset({"goal:optimize"})

        capabilityReport([Counting()], table)
        assert reads == {"needs": 1, "supports": 1}

    def test_a_generator_of_participants_is_consumed_once(self, table: KindTable) -> None:
        report = capabilityReport(
            (declared(label, needs={"goal:optimize"}) for label in ("a", "b")), table
        )
        assert [entry["label"] for entry in report["participants"]] == ["a", "b"]

    def test_the_default_table_is_the_process_wide_one(self) -> None:
        # The registered goals and policies declare tags of the real vocabulary.
        import planexs.goals
        import planexs.policies  # noqa: F401

        report = capabilityReport(
            [
                declared("goal", supports={"goal:optimize"}),
                declared("a", needs={"goal:optimize"}),
            ]
        )
        assert report["unmet"] == []
        assert report["needs"][0]["description"] == (
            KindTable.default().vocabulary.describe("goal:optimize")
        )


class TestResult:
    def test_the_report_is_plain_json_data(self, table: KindTable) -> None:
        report = capabilityReport(
            [
                declared("acquisition", needs={"goal:optimize", "space:categorical"}),
                declared("goal", supports={"goal:optimize"}),
            ],
            table,
        )
        assert json.loads(json.dumps(report)) == report

    def test_the_lists_are_lists_and_the_labels_are_strings(self, table: KindTable) -> None:
        report = capabilityReport([declared("a", needs={"goal:optimize"})], table)
        assert isinstance(report["participants"], list)
        assert isinstance(report["participants"][0]["needs"], list)
        assert isinstance(report["needs"][0]["needed_by"], list)
        assert isinstance(report["unmet"], list)
        assert type(report["needs"][0]["tag"]) is str

    def test_each_call_gives_a_new_report(self, table: KindTable) -> None:
        participants = [declared("a", needs={"goal:optimize"})]
        first = capabilityReport(participants, table)
        first["participants"].clear()
        first["needs"][0]["needed_by"].append("tampered")
        second = capabilityReport(participants, table)
        assert second["participants"][0]["label"] == "a"
        assert second["needs"][0]["needed_by"] == ["a"]

    def test_the_participants_are_not_changed(self, table: KindTable) -> None:
        participant = declared("a", needs={"goal:optimize"}, supports={"outputs:single"})
        capabilityReport([participant], table)
        assert participant.needs == frozenset({"goal:optimize"})
        assert participant.supports == frozenset({"outputs:single"})
