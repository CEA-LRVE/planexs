"""The study: a problem, a goal, a policy and the history of the trials."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.RngTree import RngTree
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.policies.AbstractPolicy import AbstractPolicy
from planexs.policies.chooseRecipe import chooseRecipe
from planexs.policies.resolvePolicy import resolvePolicy
from planexs.study.History import History


class Study:
    """What a caller drives: a problem, a goal, a policy and the history of the trials
    (specification 5.2, 5.9; ADR-0009, ADR-0013).

    Building a study does everything that can fail before a run starts, in this order, and
    stops at the first failure with an error that names the problem and how to fix it
    (specification 3.6):

    1. checks that the goal fits the problem (`AbstractGoal.validateAgainst`): the outcomes it
       names exist and are of a suitable kind;
    2. reads the runtime settings and the seed;
    3. resolves the policy. When the caller gives none, the goal's recipes are tried in order
       of preference and the first whose components are compatible with the problem and the
       goal is taken (`chooseRecipe`), and a recipe that is not compatible is skipped, never
       repaired. When the caller gives one, it is resolved and checked, and is never replaced:
       if it is incompatible the study is not built, and no recipe takes over (ADR-0013,
       decision 3). Resolving fills in every default and every nested component, and the
       compatibility check reports every unmet need together, with who needs it and which
       registered components would meet it;
    4. creates the policy from its resolved configuration, for the problem, the goal and the
       runtime settings.

    **The policy is fixed.** It is the one that was resolved here, whether it was given or
    chosen, and the study never switches to another, whatever data it holds afterwards
    (ADR-0013, decision 5). Its resolved configuration is `resolvedPolicyConfig()`: the whole
    configuration with every default written out, a plain JSON-compatible dictionary, which is
    what a snapshot stores. It is never silently different from the policy that runs. Which
    recipe produced it, if one did, is `recipe_position`.

    **The study owns the history** (`History`): every trial in every state, in an append-only
    list, with ids from a counter and a version that changes at each change of a trial's
    state. Nothing outside the study changes it. This class only reads it so far; the
    operations that change it (ask, tell, fail, abandon, attach) are separate roadmap tasks.

    **The seed** feeds every random stream of the study through the derivation of `RngTree`
    (specification 3.7, 5.11). When none is given, entropy is drawn from the operating system,
    and `seed` returns it, so that it can be recorded and the study can be rebuilt.

    A study is built with keywords after the first two arguments:
    `Study(problem, goal, policy=..., seed=..., runtime=...)`.

    Args:
        problem: What can be varied and what is measured.
        goal: What the study is for. It must fit the problem.
        policy: The configuration of the policy: a mapping with the `type` of a registered
            policy, as a configuration file gives it, or a validated configuration object.
            `None`, the default, means the first compatible recipe of the goal. The policy
            can be a composed one, or an opaque one such as random search or a plugin's own.
        seed: The study seed, a non-negative integer. `None` draws one from the operating
            system.
        runtime: The precision, the device and the determinism of the study: a
            `RuntimeConfig`, or a mapping that validates as one. `None` means the defaults of
            `RuntimeConfig`.

    Attributes:
        problem: The problem of the study.
        goal: The goal of the study.
        runtime: The runtime settings, with every default filled in.
        seed: The study seed: the one given, or the entropy drawn when none was.
        policy: The policy, built from its resolved configuration.
        recipe_position: Where the recipe that produced the policy stands among the goal's
            recipes, counted from 0 in the order of preference (a larger number says that the
            recipes before it were incompatible and were skipped), or `None` when the caller
            gave the policy.
        history_version: The version of the history: it grows at each change of a trial's
            state and at nothing else, and is 0 for a study with no trial.
    """

    def __init__(
        self,
        problem: Problem,
        goal: AbstractGoal[Any],
        *,
        policy: Mapping[str, Any] | ComponentConfig | None = None,
        seed: int | None = None,
        runtime: RuntimeConfig | Mapping[str, Any] | None = None,
    ) -> None:
        """Builds the study: validates the goal, resolves the policy and creates it.

        Raises:
            ConfigError: if `problem` is not a `Problem`, `goal` not a goal, `policy` or
                `runtime` not a mapping or a configuration, the goal does not fit the problem,
                the seed is not a non-negative integer, or the policy or the runtime settings
                do not validate. The message names the field and a way to fix it.
            CompatibilityError: if the policy that was given, or every recipe of the goal when
                none was, has a need that no participant meets. The message lists every unmet
                need, who has it and which registered components would meet it.
            RegistryError: if a component declares a capability tag that is malformed or not
                in the vocabulary, a defect of the component.
        """
        _requireInstance(problem, Problem, "problem", "build it with `Problem(...)`")
        _requireInstance(
            goal,
            AbstractGoal,
            "goal",
            "build it from a registered goal, such as `OptimizeGoal(...)`",
        )
        goal.validateAgainst(problem)
        settings = _runtimeSettings(runtime)
        self._random_sources = RngTree(seed)

        if policy is None:
            chosen = chooseRecipe(goal, problem)
            resolved, position = chosen.policy, chosen.position
        elif isinstance(policy, Mapping | ComponentConfig):
            resolved = resolvePolicy(policy, problem=problem, goal=goal)
            position = None
        else:
            raise ConfigError(
                f"The policy of a study must be a mapping with a 'type' or a validated "
                f"configuration, but got {type(policy).__name__}.",
                component="study",
                field_path="policy",
                suggestion="give a mapping such as {'type': 'random_policy_v1', ...}, or "
                "leave the policy out to use the first compatible recipe of the goal",
            )

        self._problem = problem
        self._goal = goal
        self._runtime = settings
        self._resolved_policy = resolved
        self._recipe_position = position
        self._policy: AbstractPolicy[Any] = resolved.entry.builder(
            resolved.config, problem=problem, goal=goal, runtime=settings
        )
        self._history = History()

    @property
    def problem(self) -> Problem:
        """The problem of the study (a stored value: cheap, snake_case)."""
        return self._problem

    @property
    def goal(self) -> AbstractGoal[Any]:
        """The goal of the study (a stored value: cheap, snake_case)."""
        return self._goal

    @property
    def runtime(self) -> RuntimeConfig:
        """The runtime settings, with every default filled in (a stored value: cheap,
        snake_case)."""
        return self._runtime

    @property
    def seed(self) -> int:
        """The study seed: the one given, or the entropy drawn from the operating system when
        none was, which is what to record to rebuild the study (a stored value: cheap,
        snake_case)."""
        return self._random_sources.entropy

    @property
    def policy(self) -> AbstractPolicy[Any]:
        """The policy, built from its resolved configuration and never replaced (a stored
        value: cheap, snake_case)."""
        return self._policy

    @property
    def recipe_position(self) -> int | None:
        """Where the recipe that produced the policy stands among the goal's recipes, or
        `None` when the caller gave the policy (a stored value: cheap, snake_case)."""
        return self._recipe_position

    @property
    def history_version(self) -> int:
        """The version of the history, which grows at each change of a trial's state and at
        nothing else (a stored value: cheap, snake_case)."""
        return self._history.version

    def trials(self) -> tuple[Trial, ...]:
        """Every trial of the study, in every state, in the order they were made.

        It copies the list, so it is a method and not a property (specification 10.2), and the
        copy does not follow the study: a trial made afterwards is not in it.

        Returns:
            A new tuple, empty for a study with no trial.
        """
        return self._history.trials()

    def resolvedPolicyConfig(self) -> dict[str, Any]:
        """The resolved configuration of the policy: complete and JSON-compatible.

        Every default is written out and every nested component is written in full with its
        own `type`, so that the dictionary alone says what runs, and a later change of a
        default in the code cannot change a study that stored it (specification 3.4, 5.11).
        `json.dumps` writes it, and resolving it again through the `policy` registry gives an
        equal configuration. It is what a snapshot stores for the policy, whether the policy
        was given or chosen from a recipe (ADR-0013, decision 4).

        Returns:
            A new dictionary, so that a caller who changes it does not change the study.
        """
        return toResolvedConfig(self._resolved_policy.config)


def _requireInstance(value: object, expected: type, name: str, how: str) -> None:
    """Checks the type of an argument of the study, so that a mistake is reported with its
    name at the study and not as an `AttributeError` inside a later step.

    Args:
        value: The argument.
        expected: The class it must be an instance of.
        name: The name of the argument, for the error.
        how: What to do instead, for the suggestion.

    Raises:
        ConfigError: if `value` is not an instance of `expected`.
    """
    if not isinstance(value, expected):
        raise ConfigError(
            f"A study needs its {name} to be a {expected.__name__}, but got "
            f"{type(value).__name__}.",
            component="study",
            field_path=name,
            suggestion=how,
        )


def _runtimeSettings(runtime: RuntimeConfig | Mapping[str, Any] | None) -> RuntimeConfig:
    """Reads the runtime settings of a study, with every default filled in.

    Args:
        runtime: The settings, a `RuntimeConfig`, a mapping that validates as one, or `None`
            for the defaults.

    Returns:
        The settings.

    Raises:
        ConfigError: if it is neither, or the mapping does not validate (the message names the
            field, for example `dtype`).
    """
    if runtime is None:
        return RuntimeConfig()
    if isinstance(runtime, RuntimeConfig):
        return runtime
    if isinstance(runtime, Mapping):
        return validateConfig(RuntimeConfig, runtime, label="the runtime settings")
    raise ConfigError(
        f"The runtime settings of a study must be a RuntimeConfig or a mapping, but got "
        f"{type(runtime).__name__}.",
        component="study",
        field_path="runtime",
        suggestion="give a mapping such as {'dtype': 'float32'}, or leave it out for the "
        "defaults",
    )
