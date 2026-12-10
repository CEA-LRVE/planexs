"""The optional `surrogate` operation of the policy contract (roadmap task P6-14).

`AbstractPolicy.surrogate` is how `Study.surrogate()` reaches the model that a policy uses
(specification 5.13). It is optional: a policy that fits no surrogate keeps the default, which
refuses in words that name the policy and the way out, and a composed policy overrides it with
its cached surrogate. The override itself is tested with the real components in
`tests/unit/study/test_study_surrogate.py`, where it is reached through a study.
"""

from __future__ import annotations

from typing import Any

import pytest
from policy_fakes import FakeBehaviour, makeGoal, makeProblem, makeView

import planexs.policies  # noqa: F401
from planexs.core.ConfigError import ConfigError
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.policies.AbstractPolicy import AbstractPolicy
from planexs.policies.ComposedPolicy import ComposedPolicy
from planexs.policies.RandomPolicy import RandomPolicy
from planexs.policies.RandomPolicyConfig import RandomPolicyConfig


def randomPolicy() -> RandomPolicy:
    """The real opaque policy, which fits no surrogate."""
    return RandomPolicy.fromConfig(
        RandomPolicyConfig(),
        problem=makeProblem(),
        goal=makeGoal(),
        runtime=RuntimeConfig(),
    )


class TestTheDefault:
    def test_it_is_not_abstract_so_a_policy_with_no_surrogate_overrides_nothing(self) -> None:
        assert "surrogate" not in AbstractPolicy.__abstractmethods__

    def test_a_minimal_policy_can_be_built_and_has_the_default(self) -> None:
        policy = FakeBehaviour(config=None)

        assert type(policy).surrogate is AbstractPolicy.surrogate

    def test_it_refuses_in_words_that_name_the_policy(self) -> None:
        policy = randomPolicy()

        with pytest.raises(ConfigError) as caught:
            policy.surrogate(makeView())

        assert policy.label in str(caught.value)
        assert "random_policy_v1" in str(caught.value)
        assert caught.value.field_path == "surrogate"

    def test_the_suggestion_says_how_to_ask_for_a_surrogate_anyway(self) -> None:
        with pytest.raises(ConfigError) as caught:
            randomPolicy().surrogate(makeView())

        assert "study.surrogate(" in str(caught.value)
        assert "single_task_gp_v1" in str(caught.value)

    def test_asking_changes_nothing_about_the_policy(self) -> None:
        policy = randomPolicy()
        before: dict[str, Any] = policy.exportState()

        with pytest.raises(ConfigError):
            policy.surrogate(makeView())

        assert policy.exportState() == before


class TestTheComposedPolicy:
    def test_it_overrides_the_default(self) -> None:
        assert ComposedPolicy.surrogate is not AbstractPolicy.surrogate

    def test_random_search_keeps_the_default(self) -> None:
        assert RandomPolicy.surrogate is AbstractPolicy.surrogate
