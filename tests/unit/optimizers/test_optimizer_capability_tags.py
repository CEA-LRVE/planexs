"""Unit tests for the capability tags of the optimizers layer (roadmap task P5-11,
specification 5.12).

The layer's five tags are the features of a problem that an optimizer has to handle: an
optimizer passes them as `supports`, and the problem will need them (roadmap task P6-05). They
are registered next to the kind, because a registry rejects a tag that is not in the
vocabulary, and the optimizers are the first components to declare them.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
from optimizer_fakes import defineFake

import planexs.optimizers  # noqa: F401
from planexs.core.CapabilityVocabulary import CapabilityVocabulary
from planexs.core.KindTable import KindTable
from planexs.core.RegistryError import RegistryError
from planexs.optimizers.optimizerRegistry import optimizerRegistry

#: The tags registered with the kind, by group.
OWN_TAGS = {
    "space": ["space:categorical", "space:conditional"],
    "constraints": ["constraints:linear", "constraints:equality", "constraints:nonlinear"],
}

ALL_TAGS = [tag for group in OWN_TAGS.values() for tag in group]

#: The tag of the acquisition layer that an optimizer needs from the acquisition.
ACQUISITION_TAG = "acquisition:differentiable"


class TestTheTagsAreInTheVocabulary:
    def test_the_layer_registers_exactly_these_five(self) -> None:
        assert ALL_TAGS == [
            "space:categorical",
            "space:conditional",
            "constraints:linear",
            "constraints:equality",
            "constraints:nonlinear",
        ]

    @pytest.mark.parametrize("tag", ALL_TAGS)
    def test_each_tag_is_registered_with_a_one_line_description(self, tag: str) -> None:
        vocabulary = CapabilityVocabulary.default()

        assert tag in vocabulary
        description = vocabulary.describe(tag)
        assert description.strip()
        assert description.splitlines() == [description]
        assert description.endswith(".")

    @pytest.mark.parametrize("group", list(OWN_TAGS))
    def test_every_tag_of_each_group_is_listed_under_it(self, group: str) -> None:
        listed = CapabilityVocabulary.default().tags(group)

        assert set(OWN_TAGS[group]) <= set(listed)

    def test_the_groups_exist(self) -> None:
        assert set(OWN_TAGS) <= set(CapabilityVocabulary.default().groups())

    def test_the_descriptions_tell_the_tags_apart(self) -> None:
        vocabulary = CapabilityVocabulary.default()

        descriptions = [vocabulary.describe(tag) for tag in ALL_TAGS]

        assert len(set(descriptions)) == len(ALL_TAGS)

    @pytest.mark.parametrize("tag", ALL_TAGS)
    def test_each_description_says_what_the_search_space_has(self, tag: str) -> None:
        # The compatibility check prints it next to an unmet need, "Need 'space:categorical'
        # (The search space has unordered choices.)", so it describes the feature of the
        # problem and not what an optimizer does.
        assert CapabilityVocabulary.default().describe(tag).startswith("The search space has")

    @pytest.mark.parametrize("tag", ALL_TAGS)
    def test_a_tag_is_registered_once_and_cannot_be_registered_again(self, tag: str) -> None:
        with pytest.raises(RegistryError, match="already registered"):
            CapabilityVocabulary.default().register(tag, "Another meaning.")

    def test_the_tag_of_the_acquisition_layer_is_not_registered_a_second_time(self) -> None:
        # It belongs to the acquisition layer, which the registry imports for it: registering
        # it here too would be an error.
        assert ACQUISITION_TAG in CapabilityVocabulary.default()
        with pytest.raises(RegistryError, match="already registered"):
            CapabilityVocabulary.default().register(ACQUISITION_TAG, "Another meaning.")


class TestTheTagsBelongToThisLayer:
    def test_importing_the_acquisition_layer_alone_does_not_register_them(self) -> None:
        # They arrive with the first components that declare them, the optimizers, and not
        # before: the domain and the acquisition layer, which describe the features, do not
        # register tags that nothing declares.
        program = (
            "import planexs.acquisition\n"
            "from planexs.core.CapabilityVocabulary import CapabilityVocabulary\n"
            "vocabulary = CapabilityVocabulary.default()\n"
            f"for tag in {ALL_TAGS!r}:\n"
            "    print(tag in vocabulary)\n"
        )

        result = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, check=False
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout.split() == ["False"] * 5


class TestTheRegistryValidatesTheTagsOfAnEntry:
    @pytest.mark.parametrize("tag", ALL_TAGS)
    def test_each_tag_is_accepted_as_a_support(
        self, tag: str, isolatedOptimizerKind: KindTable
    ) -> None:
        defineFake("supports_it_v1", supports=frozenset({tag}))

        assert optimizerRegistry().lookup("supports_it_v1").supports == {tag}

    @pytest.mark.parametrize("tag", ALL_TAGS)
    def test_each_tag_is_accepted_as_a_need(
        self, tag: str, isolatedOptimizerKind: KindTable
    ) -> None:
        defineFake("needs_it_v1", needs=frozenset({tag}), supports=frozenset())

        assert optimizerRegistry().lookup("needs_it_v1").needs == {tag}

    def test_an_optimizer_may_need_a_tag_of_the_acquisition_layer(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        defineFake("gradient_v1", needs=frozenset({ACQUISITION_TAG}))

        assert optimizerRegistry().lookup("gradient_v1").needs == {ACQUISITION_TAG}

    def test_an_optimizer_may_declare_all_five_at_once(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        defineFake(
            "everything_v1",
            needs=frozenset({ACQUISITION_TAG}),
            supports=frozenset(ALL_TAGS),
        )

        entry = optimizerRegistry().lookup("everything_v1")
        assert entry.supports == set(ALL_TAGS)
        assert entry.needs == {ACQUISITION_TAG}

    def test_a_misspelled_tag_is_refused_and_the_tags_of_its_group_are_listed(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        with pytest.raises(RegistryError) as caught:
            defineFake("typo_v1", supports=frozenset({"space:categorcal"}))

        assert "Unknown capability tag 'space:categorcal'" in caught.value.message
        assert "space:categorical" in caught.value.message  # the right spelling is listed
        assert "space:conditional" in caught.value.message
        assert caught.value.field_path == "supports"
        assert caught.value.component == "acquisition_optimizer 'typo_v1'"
        assert "typo_v1" not in optimizerRegistry()  # nothing was registered

    def test_a_misspelled_need_is_refused_too(self, isolatedOptimizerKind: KindTable) -> None:
        with pytest.raises(RegistryError) as caught:
            defineFake("typo_v1", needs=frozenset({"constraints:nonlinar"}))

        assert caught.value.field_path == "needs"
        assert "constraints:nonlinear" in caught.value.message

    def test_a_tag_in_the_plural_is_not_the_tag(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        # `constraints:linear` is the tag, and the group is not a synonym of it.
        with pytest.raises(RegistryError, match="Unknown capability tag 'constraint:linear'"):
            defineFake("typo_v1", supports=frozenset({"constraint:linear"}))

    def test_a_tag_of_an_unknown_group_lists_the_groups(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        with pytest.raises(RegistryError, match="Known groups"):
            defineFake("typo_v1", supports=frozenset({"batches:supported"}))

    def test_a_malformed_tag_is_refused(self, isolatedOptimizerKind: KindTable) -> None:
        with pytest.raises(RegistryError, match="not a well-formed capability tag"):
            defineFake("typo_v1", supports=frozenset({"Space-Categorical"}))

    def test_a_tag_that_is_registered_nowhere_is_refused_even_when_it_looks_right(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        # The isolated vocabulary is a copy: a tag has to be in it to be declared.
        with pytest.raises(RegistryError, match="Unknown capability tag 'space:continuous'"):
            defineFake("typo_v1", supports=frozenset({"space:continuous"}))

    def test_a_plugin_may_extend_the_vocabulary_and_declare_its_own_tag(
        self, isolatedOptimizerKind: KindTable
    ) -> None:
        isolatedOptimizerKind.vocabulary.register(
            "space:permutation", "The search space has permutations."
        )

        defineFake("permutations_v1", supports=frozenset({"space:permutation"}))

        assert optimizerRegistry().lookup("permutations_v1").supports == {"space:permutation"}
