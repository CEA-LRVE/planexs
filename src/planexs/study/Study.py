"""The study: a problem, a goal, a policy and the history of the trials."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TypeVar

from pydantic import BaseModel, JsonValue

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ConfigError import ConfigError
from planexs.core.RngTree import RngTree
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.core.validateConfig import validateConfig
from planexs.domain.Observation import Observation
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.policies.AbstractPolicy import AbstractPolicy
from planexs.policies.chooseRecipe import chooseRecipe
from planexs.policies.resolvePolicy import resolvePolicy
from planexs.study.exportComponentStates import exportComponentStates
from planexs.study.History import History
from planexs.study.importComponentStates import importComponentStates

SettingsT = TypeVar("SettingsT", bound=BaseModel)


class Study:
    """What a caller drives: a problem, a goal, a policy and the history of the trials
    (specification 5.2, 5.9; ADR-0009, ADR-0013).

    Building a study does everything that can fail before a run starts, in this order, and
    stops at the first failure with an error that names the problem and how to fix it
    (specification 3.6):

    1. checks that the goal fits the problem (`AbstractGoal.validateAgainst`): the outcomes it
       names exist and are of a suitable kind;
    2. reads the runtime settings, the settings of the parameterization check and the seed;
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
    state. Nothing outside the study changes it.

    **A pending trial is reported by its id** (specification 5.4, FR23), in any order, with
    one of three operations: `tell` completes it with an observation, `fail` records why the
    evaluation produced none, and `abandon` withdraws it. Each does the same in the same
    order. It looks up the trial and checks that it is pending (`TrialStateError` otherwise,
    whatever else is wrong with the call), checks what was reported, replaces the record in
    the history, which raises `history_version` by one, and then tells the policy
    (`AbstractPolicy.trialChanged`) of the new record and of the state it left. So a refused
    call changes nothing and tells nothing, the policy hears of changes in the order they are
    made, and the history already holds a change when the policy hears of it. A policy must
    not raise for a legal change; if one does, its error reaches the caller and the change
    stays recorded, because the history is never rewritten.

    **Data gathered outside the study** enters with `attach` (specification 5.4, FR3): a
    parameterization with what was measured, or with why nothing was, becomes a new trial
    that is already completed or failed. The parameterization is checked against the problem,
    with the tolerances of `parameterization_check`, and the observation against the
    outcomes. Attaching never touches another trial, so replicates are trials of their own. A
    caller who has a result for a suggestion but lost its id finds it with `findPending` and
    reports it by id.

    **What a component remembers** beyond the history is its own to say (specification 5.9,
    5.11). `componentStates()` asks for it and files it under the path of the component, which
    is what a snapshot stores; `restoreComponentStates()` gives it back to a study that has
    just been built from the same configuration. Today the policy, at the path `policy`, is
    the one component that can hold a state. A state is opaque to the study.

    Making pending trials (ask) is a separate roadmap task.

    **The seed** feeds every random stream of the study through the derivation of `RngTree`
    (specification 3.7, 5.11). When none is given, entropy is drawn from the operating system,
    and `seed` returns it, so that it can be recorded and the study can be rebuilt.

    A study is built with keywords after the first two arguments:
    `Study(problem, goal, policy=..., seed=..., runtime=..., parameterization_check=...)`.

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
        parameterization_check: The tolerances with which the study checks a
            parameterization against the problem: a `ParameterizationCheckConfig`, or a
            mapping that validates as one. `None` means its defaults.

    Attributes:
        problem: The problem of the study.
        goal: The goal of the study.
        runtime: The runtime settings, with every default filled in.
        parameterization_check: The tolerances of the parameterization check, with every
            default filled in.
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
        parameterization_check: ParameterizationCheckConfig | Mapping[str, Any] | None = None,
    ) -> None:
        """Builds the study: validates the goal, resolves the policy and creates it.

        Raises:
            ConfigError: if `problem` is not a `Problem`, `goal` not a goal, `policy`,
                `runtime` or `parameterization_check` not a mapping or a configuration, the
                goal does not fit the problem, the seed is not a non-negative integer, or the
                policy or one of the settings does not validate. The message names the field
                and a way to fix it.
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
        settings = _settings(
            RuntimeConfig,
            runtime,
            field="runtime",
            label="the runtime settings",
            example="{'dtype': 'float32'}",
        )
        check = _settings(
            ParameterizationCheckConfig,
            parameterization_check,
            field="parameterization_check",
            label="the parameterization check settings",
            example="{'constraint_tolerance': 1e-4}",
        )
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
        self._parameterization_check = check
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
    def parameterization_check(self) -> ParameterizationCheckConfig:
        """The tolerances of the parameterization check, with every default filled in (a
        stored value: cheap, snake_case)."""
        return self._parameterization_check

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

    def tell(
        self,
        trial_id: int,
        values: Mapping[str, object],
        *,
        noise_std: Mapping[str, object] | None = None,
    ) -> Trial:
        """Completes a pending trial with what its evaluation measured.

        The study builds the observation with `Observation.create`, which checks it against
        the outcomes of the problem: one value for every outcome and no other name, each
        legal for the kind of its outcome, and a noise standard deviation only where the kind
        has one. The history version grows by one and the policy is told.

        Args:
            trial_id: The id of a pending trial of this study.
            values: Maps outcome name to the observed value, as the caller measured it (a
                label of a binary outcome can be `True` or `1`).
            noise_std: Maps outcome name to the known standard deviation of its value, in the
                units of the outcome, for the outcomes where it is known. `None` means it is
                known for none.

        Returns:
            The completed trial, which holds the observation.

        Raises:
            TrialStateError: if no trial has this id, or the trial is not pending.
            ObservationError: if `values` or `noise_std` is not a mapping, or the observation
                does not match the outcomes.
            OutcomeValueError: if a value is not legal for the kind of its outcome (`nan` for
                a continuous one, say). An evaluation that gave no number is reported with
                `fail`.
        """
        self._requireMove(trial_id, TrialState.completed)
        observation = Observation.create(self._problem.outcomes, values, noise_std)
        return self._move(trial_id, TrialState.completed, observation=observation)

    def fail(self, trial_id: int, reason: str) -> Trial:
        """Records that the evaluation of a pending trial produced no observation, and why.

        The history version grows by one and the policy is told.

        Args:
            trial_id: The id of a pending trial of this study.
            reason: Why the evaluation failed. Must not be blank. It is kept as written.

        Returns:
            The failed trial, which holds the reason.

        Raises:
            TrialStateError: if no trial has this id, or the trial is not pending.
            ConfigError: if `reason` is not a string, or is blank.
        """
        self._requireMove(trial_id, TrialState.failed)
        _requireReason(reason)
        return self._move(trial_id, TrialState.failed, reason=reason)

    def abandon(self, trial_id: int) -> Trial:
        """Withdraws a pending trial: its evaluation is not expected any more.

        The trial stays in the history. The history version grows by one and the policy is
        told. A result that arrives afterwards cannot complete it.

        Args:
            trial_id: The id of a pending trial of this study.

        Returns:
            The abandoned trial.

        Raises:
            TrialStateError: if no trial has this id, or the trial is not pending.
        """
        return self._move(trial_id, TrialState.abandoned)

    def attach(
        self,
        parameters: Mapping[str, object],
        values: Mapping[str, object] | None = None,
        *,
        noise_std: Mapping[str, object] | None = None,
        reason: str | None = None,
    ) -> Trial:
        """Records an evaluation that was made outside the study, as a new trial.

        Give `values` for an evaluation that measured the outcomes, which makes a completed
        trial, or `reason` for one that produced nothing, which makes a failed trial: one of
        the two, never both. The parameterization is checked against the problem and the
        observation against its outcomes, as for `tell`. The history version grows by one and
        the policy is told of a new trial (`trialChanged` with no previous state).

        Every call makes a new trial with a new id, so the same parameterization can be
        attached several times (replicates). It never completes a pending trial, even one
        with the same parameters: to report a suggestion, `tell` or `fail` it by its id, and
        `findPending` gives the id back.

        Args:
            parameters: Parameter name to value, legal for the problem
                (`Problem.validateParameterization`). It is stored as given: a computed
                (derived) parameter that is left out is not filled in, and one that is given
                is checked for its type and not recomputed.
            values: Maps outcome name to the observed value, as in `tell`.
            noise_std: Maps outcome name to the known standard deviation of its value, as in
                `tell`. Only with `values`.
            reason: Why the evaluation failed. Must not be blank.

        Returns:
            The new trial, completed or failed.

        Raises:
            ConfigError: if both or neither of `values` and `reason` are given, `noise_std`
                comes without `values`, or `reason` is not a non-blank string.
            ParameterizationError: if the parameterization is not legal for the problem.
            ObservationError: if `values` or `noise_std` is not a mapping, or the observation
                does not match the outcomes.
            OutcomeValueError: if a value is not legal for the kind of its outcome.
        """
        _requireOneReport(values, noise_std, reason)
        self._problem.validateParameterization(parameters, self._parameterization_check)
        if values is None:
            _requireReason(reason)
            trial = self._history.add(parameters, state=TrialState.failed, reason=reason)
        else:
            observation = Observation.create(self._problem.outcomes, values, noise_std)
            trial = self._history.add(
                parameters, state=TrialState.completed, observation=observation
            )
        self._policy.trialChanged(trial, None)
        return trial

    def findPending(self, parameters: Mapping[str, object]) -> Trial | None:
        """The pending trial with exactly these parameters, for a caller who lost its id.

        Exactly means the same names with equal values, with no tolerance: give them as the
        trial holds them, computed (derived) parameters included if it has them. Equal numbers
        are equal whatever their type (`2` and `2.0`). When several pending trials have these
        parameters, the one made first is returned, so that telling it and asking again gives
        the next.

        It reads the history and changes nothing.

        Args:
            parameters: Parameter name to value, legal for the problem.

        Returns:
            The oldest pending trial with these parameters, or `None` when there is none.

        Raises:
            ParameterizationError: if the parameterization is not legal for the problem, so
                that a misspelled name is reported and not mistaken for a trial that is not
                there.
        """
        self._problem.validateParameterization(parameters, self._parameterization_check)
        wanted = dict(parameters)
        return next(
            (
                trial
                for trial in self._history.trials()
                if trial.state is TrialState.pending and dict(trial.parameters) == wanted
            ),
            None,
        )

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

    def componentStates(self) -> dict[str, JsonValue]:
        """The state of each component of the study that has one, by component path: what the
        `component_states` field of a snapshot holds (specification 5.11; ADR-0014 decision
        6).

        The path is the one that keys the random stream of the component: `policy` for the
        policy. A component that exports an empty dictionary has no state and has no entry, so
        a study whose policy keeps none gives an empty dictionary. It reads the components
        and changes neither them nor the study.

        Returns:
            A new dictionary of plain JSON data, as a repository would read it back.

        Raises:
            ConfigError: if a component exports something that a snapshot cannot hold. The
                message names the component and the offending value.
        """
        return exportComponentStates(self._statefulComponents())

    def restoreComponentStates(self, states: Mapping[str, JsonValue]) -> None:
        """Gives the states of a snapshot back to the components of the study.

        It is for a study that has just been built from the configuration that the states were
        exported with, so that it continues as the saved one would have (specification 5.11).
        Each state replaces what its component holds, and a component with no entry is left as
        it is. It adds no trial, raises no version and tells the policy of no change: a state
        already holds what its component made of the history.

        Args:
            states: The states by component path, as `componentStates` gave them and a
                snapshot stores them.

        Raises:
            ConfigError: if a path names no component of this study (it is reported and never
                skipped), a state is not a mapping, or a component refuses its state.
        """
        importComponentStates(self._statefulComponents(), states)

    def _statefulComponents(self) -> dict[str, AbstractPolicy[Any]]:
        """The components of the study that can hold a state, each under its path.

        Returns:
            The policy, at `policy`: the one kind whose contract exports and imports a state
            (specification 6).
        """
        return {"policy": self._policy}

    def _requireMove(self, trial_id: int, target: TrialState) -> None:
        """Checks that a trial of the study can move to `target`, before what the move
        needs is looked at.

        Args:
            trial_id: The id of the trial.
            target: The state it would move to.

        Raises:
            TrialStateError: if no trial has this id, or the lifecycle forbids the move.
        """
        self._history.get(trial_id).requireMoveTo(target)

    def _move(
        self,
        trial_id: int,
        target: TrialState,
        *,
        observation: Observation | None = None,
        reason: str | None = None,
    ) -> Trial:
        """Moves a trial to another state in the history, then tells the policy.

        It is the one route by which an operation changes the state of a trial, so that no
        change goes unnoticed by the policy.

        Args:
            trial_id: The id of the trial.
            target: The state to move to.
            observation: What the evaluation measured, for a move to completed.
            reason: Why the evaluation failed, for a move to failed.

        Returns:
            The trial in its new state.

        Raises:
            TrialStateError: if no trial has this id, or the lifecycle forbids the move.
        """
        previous = self._history.get(trial_id).state
        moved = self._history.transition(
            trial_id, target, observation=observation, reason=reason
        )
        self._policy.trialChanged(moved, previous)
        return moved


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


def _requireReason(reason: object) -> None:
    """Checks the reason of a failure, so that a bad one is a planexs error that names it
    and not the validation error of the trial record.

    Args:
        reason: The argument.

    Raises:
        ConfigError: if it is not a string, or is blank.
    """
    if not isinstance(reason, str) or not reason.strip():
        raise ConfigError(
            f"A failed trial needs a reason that is a non-blank string, but got {reason!r}.",
            component="study",
            field_path="reason",
            suggestion="say why the evaluation produced no observation (a pending trial that "
            "was never evaluated is withdrawn with `abandon`)",
        )


def _requireOneReport(values: object, noise_std: object, reason: object) -> None:
    """Checks that `attach` was told one thing: what was measured, or why nothing was.

    Args:
        values: The measured values, or `None`.
        noise_std: Their noise standard deviations, or `None`.
        reason: Why the evaluation failed, or `None`.

    Raises:
        ConfigError: if both or neither of `values` and `reason` are given, or `noise_std`
            comes without `values`.
    """
    if (values is None) == (reason is None):
        given = "neither" if values is None else "both"
        raise ConfigError(
            "Attached data needs either the values that were measured or the reason why "
            f"nothing was, but got {given}.",
            component="study",
            field_path="values",
            suggestion="give `values` for a completed trial, or `reason` for a failed one",
        )
    if values is None and noise_std is not None:
        raise ConfigError(
            "A noise standard deviation describes a measured value, and a failed evaluation "
            "has none.",
            component="study",
            field_path="noise_std",
            suggestion="leave `noise_std` out, or give the `values` that were measured",
        )


def _settings(
    schema: type[SettingsT],
    given: SettingsT | Mapping[str, Any] | None,
    *,
    field: str,
    label: str,
    example: str,
) -> SettingsT:
    """Reads one group of settings of a study, with every default filled in.

    Args:
        schema: The configuration schema of the group.
        given: The settings, an instance of `schema`, a mapping that validates as one, or
            `None` for the defaults.
        field: The name of the argument of the study, for the error.
        label: What the settings are, as an error names them.
        example: A mapping that would be accepted, for the suggestion.

    Returns:
        The settings.

    Raises:
        ConfigError: if it is neither, or the mapping does not validate (the message names the
            field, for example `dtype`).
    """
    if given is None:
        return schema()
    if isinstance(given, schema):
        return given
    if isinstance(given, Mapping):
        return validateConfig(schema, given, label=label)
    raise ConfigError(
        f"{label[0].upper()}{label[1:]} of a study must be a {schema.__name__} or a mapping, "
        f"but got {type(given).__name__}.",
        component="study",
        field_path=field,
        suggestion=f"give a mapping such as {example}, or leave it out for the defaults",
    )
