"""The study: a problem, a goal, a policy and the history of the trials."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any, Self, TypeVar, overload

from pydantic import BaseModel, JsonValue

from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.analyses.AnalysisResult import AnalysisResult
from planexs.analyses.AnalysisState import AnalysisState
from planexs.config.StudyConfig import StudyConfig
from planexs.core.checkCompatibility import checkCompatibility
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.ConfigError import ConfigError
from planexs.core.ResolvedComponent import ResolvedComponent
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
from planexs.goals.goalRegistry import goalRegistry
from planexs.persistence.AbstractRepository import AbstractRepository
from planexs.persistence.EnvironmentDifference import EnvironmentDifference
from planexs.persistence.ReproducibilityMetadata import ReproducibilityMetadata
from planexs.policies.AbstractPolicy import AbstractPolicy
from planexs.policies.chooseRecipe import chooseRecipe
from planexs.policies.gatherParticipants import gatherParticipants
from planexs.policies.resolvePolicy import resolvePolicy
from planexs.policies.StudyStateView import StudyStateView
from planexs.stopping.AbstractStoppingCriterion import AbstractStoppingCriterion
from planexs.stopping.stoppingRegistry import stoppingRegistry
from planexs.study.buildSnapshot import buildSnapshot
from planexs.study.checkSuggestions import checkSuggestions
from planexs.study.describeStudy import describeStudy
from planexs.study.exportComponentStates import exportComponentStates
from planexs.study.History import History
from planexs.study.importComponentStates import importComponentStates
from planexs.study.resolveComponentList import resolveComponentList
from planexs.study.resolveGivenComponent import resolveGivenComponent
from planexs.study.resolveRepository import resolveRepository
from planexs.study.restoreHistory import restoreHistory
from planexs.study.StudyStopDecision import StudyStopDecision
from planexs.study.StudySurrogateProvider import StudySurrogateProvider
from planexs.surrogates.buildSurrogate import buildSurrogate
from planexs.surrogates.BuildSurrogateConfig import BuildSurrogateConfig
from planexs.surrogates.resolveSurrogateConfig import resolveSurrogateConfig
from planexs.surrogates.Surrogate import Surrogate
from planexs.surrogates.SurrogateCache import SurrogateCache
from planexs.surrogates.surrogateRegistry import surrogateRegistry

SettingsT = TypeVar("SettingsT", bound=BaseModel)

logger = logging.getLogger(__name__)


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
    4. resolves the analyses and the stopping criteria (below): the analyses the caller gave,
       or the default analyses of the goal, and the criteria the caller gave. A mistake in
       the configuration of either is reported with its path (`stopping[1].n_trials`), and
       every criterion is checked for compatibility with the problem, the goal and the policy,
       as the policy is;
    5. creates the policy from its resolved configuration, for the problem, the goal and the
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

    **A study is a configuration, and a configuration is a study** (specification 5.12, FR18,
    FR26). `toConfig()` writes the resolved configuration: the problem, the goal, the policy
    that runs, the seed, the runtime settings and the tolerances of the parameterization check,
    every default written out, as plain JSON-compatible data that `writeConfig` saves as JSON
    or YAML. `Study.fromConfig` builds the study that such a mapping (or a `StudyConfig`)
    describes, with an empty history, so `toConfig`, `fromConfig` and `toConfig` again give
    the same configuration. `describe()` says what the study resolved to, for a reader: the
    goal, the policy and which recipe produced it, the components nested in the policy, and
    the capability report. The history is not part of a configuration: it is attached, or
    told, afterwards, and the snapshot of specification 5.11 holds it.

    **What a component remembers** beyond the history is its own to say (specification 5.9,
    5.11). `componentStates()` asks for it and files it under the path of the component, which
    is what a snapshot stores; `restoreComponentStates()` gives it back to a study that has
    just been built from the same configuration. Today the policy, at the path `policy`, is
    the one component that can hold a state. A state is opaque to the study.

    **The surrogate** (specification 5.6, 5.13, FR16, FR22) is reached with `surrogate()`:
    the fitted `Surrogate` for the completed trials the study holds now. With no argument
    it is the policy's own, and `surrogate().model` is the native BoTorch model that the
    policy is using, never a different one: the study asks the policy for it
    (`AbstractPolicy.surrogate`) and the policy keeps it in its cache, keyed by the history
    version and the resolved configuration of its surrogate, so the same history gives the
    very same object, and asking for it does not refit. An ask records its points as pending
    trials, which raises the version, so after an ask the surrogate is a new fit of the same
    completed trials: the one that the next ask will use. Fitting it uses the stream of the
    next ask, so reading the model between asks never changes what the next ask suggests.
    With a configuration as the argument, that
    surrogate is fitted to the study's trials instead (a different kernel, a classifier of
    a binary outcome), through a cache of the study's own, and the policy and its cache are
    left alone. A study whose policy has no surrogate (random search) needs that argument.
    Too few completed trials is a `ModelNotReadyError`. The surrogate does not need a
    study: `buildSurrogate` fits one from a problem, a configuration and a list of
    observations. Whatever is obtained this way is outside what planexs validates or keeps
    in sync (specification 5.13).

    **Asking** (specification 5.2, FR10, FR23) is `ask(n)`. The study gives the policy a
    read-only view of itself (`StudyStateView`: the problem, the goal, every trial in every
    state, the history version, the index of the ask and the random sources) and receives `n`
    suggestions. It checks the whole batch against the problem (`checkSuggestions`, with the
    tolerances of `parameterization_check`), and only then records each point as a new
    pending trial with the next id, counts the ask, tells the policy of each new trial
    (`AbstractPolicy.trialChanged` with no previous state) and returns the trials. A
    suggestion that the problem refuses, or a batch of the wrong size, is a `PolicyError` that
    names the policy, and nothing is recorded. Asking never requires the earlier suggestions
    to have been reported: the pending trials are in the next view, which is what makes
    batches and workers that ask while others are still evaluating first-class. The trials
    are reported by id, with `tell`, `fail` and `abandon`.

    **Analyses** (specification 5.10, FR6, FR22; ADR-0013, decision 6) are run with
    `analyze`. An analysis is a registered component, given by name (`"best_observed_v1"`), by
    a mapping with its `type` and settings, or by a validated configuration, and it computes a
    typed, serializable result from the state of the study: the problem, the goal, every trial
    in every state, the version of the history, the number of asks made and the random sources
    of the seed. It never changes the study, and it can be run at any time, between asks and
    while trials are pending. With no argument, `analyze` runs the study's own analyses: the
    ones the caller configured, or else the default analyses of the goal, which are the ones
    that answer it (the best observed point for an optimize goal, the level-set estimate for a
    level-set goal, the leave-one-out diagnostics of the model for an explore goal). The study
    keeps them resolved, like its policy, so a later release that changes what a goal proposes
    does not change a study that exists.

    An analysis that reads a model asks for it from the study, which fits it on demand and
    keeps it in the cache that `surrogate()` uses, so analyses that ask in a row share one
    fit and one that does not ask pays for none. By default the model is the policy's own
    (`surrogate()`); a study whose policy has none (random search), or a caller who wants
    another (a classifier of a binary outcome, an exact GP of another kernel), names one with
    `surrogate=`, as `surrogate(config)` does.

    **An analysis is checked before it runs.** Its needs, the capability tags it declares
    (a Gaussian posterior, a goal of a given type), must be met by a component of the study:
    the problem, the goal, or a component of the policy, or the surrogate that was named for
    the run in place of the policy's own. If one is not, `analyze` raises a
    `CompatibilityError` that lists every unmet need, who has it and which registered
    components would meet it, before the history is read or a model is fitted
    (specification 3.6, 5.12). It is checked when it runs, and not when the study is built,
    because the model that it reads can be named at the call.

    **Stopping criteria** (specification 5.10, FR28) are the study's `stopping` setting:
    registered components that look at the same state and answer continue or stop, with a
    reason. `shouldStop()` evaluates them and answers with a `StudyStopDecision`: the study
    can stop as soon as any one criterion says so. The study reports the answer and never
    stops the caller's loop itself. Unlike an analysis, a criterion is checked when the study
    is built, because nothing can change what it reads afterwards. A criterion that reads the
    model (`level_set_resolved_v1`) asks for the policy's own surrogate, from the same cache
    as `surrogate()`, so it needs a policy that has one, and a study driven by random search
    is refused when it is built. A study configured with no criterion never says that it can
    stop.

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
        analyses: The analyses that `analyze` runs when it is given none: a list of mappings
            with the `type` of a registered analysis, as a configuration file gives them, or
            of validated configurations. `None`, the default, means the default analyses of
            the goal. An empty list means none.
        stopping: The stopping criteria that `shouldStop` evaluates: a list in the same form
            as `analyses`. `None`, the default, means none.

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
        ask_count: The number of asks made so far, which is the index of the next ask.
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
        analyses: Sequence[Mapping[str, Any] | ComponentConfig] | None = None,
        stopping: Sequence[Mapping[str, Any] | ComponentConfig] | None = None,
        name: str | None = None,
    ) -> None:
        """Builds the study: validates the goal, resolves the policy and creates it.

        Raises:
            ConfigError: if `problem` is not a `Problem`, `goal` not a goal, `name` neither
                `None` nor a text that says something, `policy`,
                `runtime` or `parameterization_check` not a mapping or a configuration, the
                goal does not fit the problem, the seed is not a non-negative integer, or the
                policy or one of the settings does not validate, or `analyses` or `stopping`
                is not a list of component configurations or one of them does not validate.
                The message names the field, with the position in the list, and a way to fix
                it.
            CompatibilityError: if the policy that was given, or every recipe of the goal when
                none was, has a need that no participant meets, or a stopping criterion has
                one. The message lists every unmet need, who has it and which registered
                components would meet it.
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
        _requireName(name)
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
        self._analyses: tuple[ResolvedComponent[ComponentEntry], ...] = resolveComponentList(
            analysisRegistry(),
            goal.defaultAnalyses() if analyses is None else analyses,
            field="analyses",
        )
        self._stopping: tuple[ResolvedComponent[ComponentEntry], ...] = resolveComponentList(
            stoppingRegistry(), () if stopping is None else stopping, field="stopping"
        )
        self._criteria: tuple[AbstractStoppingCriterion[Any], ...] = tuple(
            criterion.entry.builder(
                criterion.config, problem=problem, goal=goal, runtime=settings
            )
            for criterion in self._stopping
        )
        checkCompatibility([*gatherParticipants(problem, goal, resolved), *self._criteria])
        self._policy: AbstractPolicy[Any] = resolved.entry.builder(
            resolved.config, problem=problem, goal=goal, runtime=settings
        )
        self._name = name
        self._reproducibility = ReproducibilityMetadata.captureEnvironment(
            self._random_sources.entropy, seed_given=seed is not None
        )
        self._environment_differences: tuple[EnvironmentDifference, ...] = ()
        self._history = History()
        self._ask_count = 0
        self._explicit_surrogates = SurrogateCache()

    @property
    def name(self) -> str | None:
        """The name the caller gave the study, or `None` (a stored value: cheap, snake_case).

        A label for the people who keep several studies: nothing in a study depends on it.
        """
        return self._name

    @property
    def reproducibility(self) -> ReproducibilityMetadata:
        """Where the study came from: its seed, the versions of the libraries it was created
        with and when (a stored value: cheap, snake_case).

        It describes the environment that created the study, not the one that last saved it:
        it is captured when the study is built and a loaded study keeps the record of its
        snapshot (ADR-0014 decision 4).
        """
        return self._reproducibility

    @property
    def environment_differences(self) -> tuple[EnvironmentDifference, ...]:
        """The packages whose installed version differs from the one the study was created
        with, found when it was loaded (a stored value: cheap, snake_case).

        Empty for a study that was built and not loaded, and for one loaded into the
        environment that created it. A difference is information and never a failure, and it
        was logged at `WARNING` when the study was loaded (specification 5.11).
        """
        return self._environment_differences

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

    @property
    def ask_count(self) -> int:
        """The number of asks made so far, which is also the index of the next ask: every
        random stream of an ask is keyed by it (a stored value: cheap, snake_case).

        An ask that is refused is not counted, so the index is the number of asks that gave
        trials.
        """
        return self._ask_count

    def trials(self) -> tuple[Trial, ...]:
        """Every trial of the study, in every state, in the order they were made.

        It copies the list, so it is a method and not a property (specification 10.2), and the
        copy does not follow the study: a trial made afterwards is not in it.

        Returns:
            A new tuple, empty for a study with no trial.
        """
        return self._history.trials()

    def ask(self, n: int = 1) -> list[Trial]:
        """Asks the policy for `n` parameterizations to evaluate, and records them as pending
        trials (specification 5.2, FR10, FR23).

        In this order:

        1. `n` is checked: a whole number of one or more.
        2. The policy is given a read-only view of the study (`StudyStateView`) and returns
           `n` suggestions. Every trial in every state is in the view, the pending ones
           included, so a second ask before any `tell` is answered with points that
           complement the pending ones, and a batch (`n` above one) with points that
           complement each other. The index of the ask in the view is `ask_count`, which
           keys every random stream.
        3. The whole batch is checked (`checkSuggestions`): `n` suggestions, each a
           `Suggestion`, each legal for the problem with the tolerances of
           `parameterization_check`. The study does not take a policy on trust, whatever kind
           it is (ADR-0013, decision 2).
        4. Each suggestion becomes a pending trial with the next id and the metadata of the
           suggestion (a composed policy tags its phase), in the order the policy gave them.
           The history version grows by one for each.
        5. The ask is counted: `ask_count` grows by one, once for the batch.
        6. The policy is told of each new trial, in order (`trialChanged(trial, None)`).

        **Nothing is recorded unless everything passes.** If the policy raises, or returns a
        batch that step 3 refuses, no trial is made, no id is used, the history version and
        `ask_count` do not change and the policy is told of nothing, so the call can simply be
        repeated. An error that the policy raises itself (a design that leaves no feasible
        point, say) reaches the caller unchanged. A policy that raises in `trialChanged`
        leaves the trials recorded, as for `tell`: its contract forbids it.

        The caller evaluates the points wherever and whenever it likes and reports each by
        its id: `tell`, `fail` or `abandon`. A point whose result is lost can be found again
        with `findPending`.

        Args:
            n: The number of suggestions, a whole number of one or more (a NumPy integer is
                accepted, a `bool` is not). The default is one point.

        Returns:
            The new pending trials, a new list of `n` in the order of the suggestions. They
            are immutable records: `trials()` and the next view hold them in their later
            states.

        Raises:
            ConfigError: if `n` is not a whole number of one or more.
            PolicyError: if the policy did not return a list of `n` suggestions, or a
                suggestion is not a `Suggestion` or is not legal for the problem. The message
                names the policy and the suggestion at fault.
            ModelNotReadyError: not by the composed policy, which falls back to its design,
                but possibly by a policy of another kind that needs data that the study does
                not have yet.
            RuntimeError: if the policy cannot produce points, as `AbstractPolicy.suggest`
                says (a space with no feasible point, or one that the pending points have
                used up).
        """
        count = _requireCount(n)
        suggestions = checkSuggestions(
            self._policy,
            self._policy.suggest(self._stateView(), count),
            n=count,
            problem=self._problem,
            options=self._parameterization_check,
        )
        trials = [
            self._history.add(suggestion.parameters, metadata=suggestion.metadata)
            for suggestion in suggestions
        ]
        self._ask_count += 1
        for trial in trials:
            self._policy.trialChanged(trial, None)
        return trials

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

    def surrogate(
        self, config: Mapping[str, Any] | ComponentConfig | None = None
    ) -> Surrogate:
        """The fitted surrogate for the completed trials the study holds now.

        It is a method, not a property, because the first call after a trial changes state
        fits a model (specification 10.2). With no argument it is **the policy's
        surrogate**: the study asks the policy for it, and `surrogate().model` is the
        native BoTorch model that the policy is using, so a prediction made from it is the
        model's view of the data the policy has just chosen from (specification 5.13).
        Calling it again with no trial changed returns the same object without refitting.
        The cache is keyed by the history version, and an ask records its points as pending
        trials, which raises it: so the first call after an ask fits again, to the same
        completed trials, and the object is not the one that ask used; it is the one that the
        next ask will use, if no trial changes in between. The fit, when this call makes it,
        draws from the stream of the next ask (the one the next ask would use for it), so
        reading the model never changes the suggestions that follow, and the next ask reuses
        this fit.

        With `config` it is a surrogate **of your choosing**, fitted to the same completed
        trials: another kernel, an exact GP on a study driven by random search, a
        classifier of a binary outcome. It is fitted with the runtime settings and the
        parameterization check of the study, the default encoder settings (`EncoderConfig`)
        and the study seed (the stream `surrogate`, not the policy's), through a cache of
        the study's own that keeps the latest one, keyed by the history version and the
        resolved configuration. The policy, its surrogate and its cache are not touched.
        The same data and configuration give the same surrogate as `buildSurrogate` with
        the study's trials.

        Only completed trials are fitted (a pending, failed or abandoned trial has no
        observation), including data that was attached from outside. Either surrogate
        checks the points it is asked about (`Surrogate.predict`, `Surrogate.sample`) with
        the tolerances of the study's own parameterization check, so a point that the study
        accepted, an attached one say, can be asked about.

        Args:
            config: The configuration of the surrogate to fit: a mapping whose `type` is the
                registered name of a surrogate (for example `{'type': 'single_task_gp_v1'}`),
                or a validated configuration object. `None`, the default, means the policy's
                own surrogate.

        Returns:
            The fitted surrogate, covering every outcome of the problem.

        Raises:
            ModelNotReadyError: if the study holds too few completed trials for the surrogate
                to fit. It is not an invalid request: asking again after more trials have
                been completed can succeed.
            ConfigError: if `config` is neither a mapping nor a configuration, names no
                registered surrogate or does not validate (the message carries the path of
                the field), or if no `config` is given and the policy has no surrogate.
            SurrogateContextError: if the trials cannot be turned into the data of a fit.
        """
        if config is None:
            return self._policy.surrogate(self._stateView())
        resolved = resolveSurrogateConfig(config)
        trials = self._history.trials()
        options = BuildSurrogateConfig(
            runtime=self._runtime,
            parameterization_check=self._parameterization_check,
            seed=self.seed,
        )
        return self._explicit_surrogates.getOrBuild(
            self._history.version,
            resolved,
            lambda: buildSurrogate(self._problem, resolved, trials, options),
        )

    @overload
    def analyze(
        self,
        analysis: str | Mapping[str, Any] | ComponentConfig,
        *,
        surrogate: Mapping[str, Any] | ComponentConfig | None = None,
    ) -> AnalysisResult: ...

    @overload
    def analyze(
        self,
        analysis: None = None,
        *,
        surrogate: Mapping[str, Any] | ComponentConfig | None = None,
    ) -> tuple[AnalysisResult, ...]: ...

    def analyze(
        self,
        analysis: str | Mapping[str, Any] | ComponentConfig | None = None,
        *,
        surrogate: Mapping[str, Any] | ComponentConfig | None = None,
    ) -> AnalysisResult | tuple[AnalysisResult, ...]:
        """Runs an analysis on the state of the study, or the study's own analyses when none
        is named (specification 5.10, FR6, FR22; ADR-0013, decision 6).

        The analysis reads the study as it is now: the problem, the goal, every trial in
        every state, the history version, the number of asks made and the random sources of
        the seed. It never changes the study, and it can be run at any time, between asks and
        while trials are pending. The same study state, analysis and settings give the same
        result (specification 3.7); a stochastic analysis draws its numbers from the study's
        seed, keyed by its own path, and never from a global state.

        **Before anything runs, the analysis is checked** (specification 3.6, 5.12). The
        analysis is built from its resolved configuration, and the needs it declares must be
        met by the components of the study: the problem, the goal and the components of the
        policy, with `surrogate` in place of the policy's own when it is given. A need that
        nothing meets raises a `CompatibilityError` that lists every unmet need of every
        analysis of the call together, who has it and which registered components would meet
        it, and nothing has been read or fitted. When several analyses are run, the check
        covers all of them first, so that none runs if one cannot.

        The model, for an analysis that reads one, comes from the study's cache, as
        `surrogate()` does: the policy's own, or the one fitted on `surrogate`. It is fitted
        at the first request and shared by the analyses of the call; an analysis that does not
        ask for it never pays for a fit.

        Args:
            analysis: What to run. A string is the registered name of an analysis, run with the
                defaults of its schema (`"best_observed_v1"`). A mapping with the `type` of an
                analysis and its settings, or a validated configuration object, runs it with
                those. `None`, the default, runs the study's own analyses, in order: the ones
                it was configured with, or else the default analyses of its goal.
            surrogate: The surrogate that the analyses read, for this call only: a mapping
                with the `type` of a registered surrogate (for example
                `{'type': 'single_task_gp_v1'}`), or a validated configuration. `None`, the
                default, means the policy's own, which a study driven by random search does
                not have. It is not kept: the policy, its cache and the study's configuration
                are not touched.

        Returns:
            For one analysis, its result. For none named, a tuple with the result of each of
            the study's analyses, in order, empty if the study has none.

        Raises:
            ConfigError: if `analysis` or `surrogate` names nothing that is registered or does
                not validate (the message carries the path of the field, starting with
                `analysis` or `surrogate`), or an analysis cannot be run on this study (a goal
                of a type it does not answer, a search space it cannot be applied to).
            CompatibilityError: if a need of an analysis is not met by the study's components.
            RegistryError: if a component declares a capability tag that is malformed or not
                in the vocabulary, a defect of the component.
            ModelNotReadyError: if an analysis asks for the model and the study holds too few
                completed trials for one to be fitted. It is not an invalid request: asking
                again after more trials have been completed can succeed.
        """
        explicit = (
            None
            if surrogate is None
            else resolveGivenComponent(surrogateRegistry(), surrogate, path="surrogate")
        )
        if analysis is None:
            chosen = self._analyses
        else:
            given = {"type": analysis} if isinstance(analysis, str) else analysis
            chosen = (resolveGivenComponent(analysisRegistry(), given, path="analysis"),)
        analyses: list[AbstractAnalysis[Any, Any]] = [
            item.entry.builder(
                item.config, problem=self._problem, goal=self._goal, runtime=self._runtime
            )
            for item in chosen
        ]
        checkCompatibility(
            [
                *gatherParticipants(
                    self._problem, self._goal, self._resolved_policy, surrogate=explicit
                ),
                *analyses,
            ]
        )
        explicit_config = None if explicit is None else explicit.config
        provider = StudySurrogateProvider(lambda: self.surrogate(explicit_config))
        state = self._analysisState()
        results = tuple(item.compute(state, provider) for item in analyses)
        return results if analysis is None else results[0]

    def shouldStop(self) -> StudyStopDecision:
        """Says whether the study can stop, from the stopping criteria it is configured with
        (specification 5.10, FR28).

        Each criterion looks at the state of the study as it is now and answers continue or
        stop, with a reason (`StopDecision`). The study can stop as soon as any one of them
        says so, and it continues only while every one says to: the answer is `stop=True` if
        and only if at least one decision says `stop`. It holds the decision of each
        criterion, in the order they are configured, and a reason that names the criteria
        that said so (or, when none did, every criterion's reason, so that a caller can see
        how far each is from firing). A study configured with no criterion answers
        `stop=False`, and says that it has none.

        A criterion that reads the model asks for the policy's own surrogate, which is fitted
        at the first request and kept (`surrogate()` shares the cache), so asking whether to
        stop and then asking for the next suggestions fits one model, not two, and a
        criterion that reads only the trials never pays for a fit.

        The study reports the answer and never stops the caller's loop by itself: what to do
        with it is the caller's choice. Reading the state changes nothing, and asking twice
        with no change of a trial in between gives the same answer.

        Returns:
            The decision, which carries the history version it was made on.
        """
        state = self._analysisState()
        provider = StudySurrogateProvider(lambda: self.surrogate())
        decisions = [criterion.evaluate(state, provider) for criterion in self._criteria]
        return StudyStopDecision.combine(decisions, history_version=state.history_version)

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

    @classmethod
    def fromConfig(cls, config: StudyConfig | Mapping[str, Any]) -> Self:
        """Builds the study that a configuration describes, with an empty history
        (specification 5.12, FR18; ADR-0011).

        The configuration is a `StudyConfig`, or a mapping that validates as one: what
        `readConfig` gives for a JSON or YAML file, or what `toConfig` wrote. It is validated
        as a whole, so every problem is reported together with the path of its field, a
        component named by its `type` is looked up in its registry and a nested one is
        resolved to any depth. The goal is then built from its configuration, and the rest
        goes to `Study` as its arguments, so the study checks it in the order its own
        constructor documents. A configuration with no `policy` takes the first compatible
        recipe of the goal; one that gives it is checked and never replaced (ADR-0013); one
        with no `seed` draws it from the operating system, and `seed` says which.

        Args:
            config: The configuration of the study. A mapping is not modified.

        Returns:
            The study, with no trial.

        Raises:
            ConfigError: if `config` is not a mapping or a `StudyConfig`, does not validate
                (an unknown field, a missing `problem` or `goal`, a goal or policy that is not
                registered, a bad value), or the study refuses what it holds (the goal does
                not fit the problem, a seed that is not allowed). The message names the field.
            CompatibilityError: if the policy that was given, or every recipe of the goal when
                none was, has a need that no participant meets.
            RegistryError: if a component declares a capability tag that is malformed or not
                in the vocabulary, a defect of the component.
        """
        parts = (
            config
            if isinstance(config, StudyConfig)
            else validateConfig(StudyConfig, config, label="the study configuration")
        )
        goal = goalRegistry().lookup(parts.goal.type).builder(parts.goal)
        return cls(
            parts.problem,
            goal,
            policy=parts.policy,
            seed=parts.seed,
            runtime=parts.runtime,
            parameterization_check=parts.parameterization_check,
            analyses=parts.analyses,
            stopping=parts.stopping,
            name=parts.name,
        )

    def toConfig(self) -> dict[str, Any]:
        """The resolved configuration of the study: complete and JSON-compatible
        (specification 3.4, 5.12, FR26).

        It has the keys of `StudyConfig`, in its order: `name`, `problem`, `goal`, `policy`,
        `seed`, `runtime`, `parameterization_check`, `analyses` and `stopping`. Every default
        is written out and every nested component is written in full with its own `type`, so
        the dictionary alone says what runs, and a later change of a default or of a recipe in
        the code cannot change a study that was built from it. The policy is always the one
        that runs, whether it was given or chosen from a recipe, and the seed is always a
        number: the one that was given, or the entropy that was drawn when none was, so that
        the configuration rebuilds the same random streams. The analyses are always the list
        that the study runs, also when the default analyses of the goal produced it, for the
        same reason as the policy: what a goal proposes is not part of what a stored study
        means.
        `json.dumps` writes it, `writeConfig` saves it as JSON or YAML, and `Study.fromConfig`
        of it builds a study whose `toConfig` is equal to this one.

        It describes the study as it was configured and says nothing of the trials: they are
        not configuration. Which recipe produced the policy is `describe()`'s to say, and is
        not part of the configuration, because what a study rebuilds its policy from is the
        policy and never a reference to a recipe (ADR-0013, decision 4).

        Returns:
            A new dictionary, so that a caller who changes it does not change the study.
        """
        return toResolvedConfig(
            StudyConfig(
                name=self._name,
                problem=self._problem,
                goal=self._goal.config,
                policy=self._resolved_policy.config,
                seed=self.seed,
                runtime=self._runtime,
                parameterization_check=self._parameterization_check,
                analyses=[item.config for item in self._analyses],
                stopping=[item.config for item in self._stopping],
            )
        )

    def describe(self) -> dict[str, Any]:
        """Says what the study resolved to, as readable data (specification 5.9, 5.12, FR26;
        ADR-0013, decision 4).

        The answer is plain JSON-compatible data, so it can be printed or written as YAML with
        `dumpConfig`. It has the keys `goal`, `policy`, `components` and `capabilities`:

        - `goal` and `policy` give the registered `type` and one-line `description` of each and
          its resolved `config`. The policy also says where it came from: `origin` is
          `"recipe"` when the first compatible recipe of the goal produced it and `"given"`
          when the caller gave it, and `recipe_position` is the position of that recipe among
          the goal's recipes, counted from 0 in the order of preference (`None` for a given
          policy), so a number above 0 says that the recipes before it were incompatible;
        - `components` lists the components nested in the policy, at any depth, each with its
          `kind`, `type`, `description` and the capability tags it `needs` and `supports`;
        - `capabilities` is the report of the compatibility check (`capabilityReport`): what
          each participant (the problem, the goal, the policy and its components) needs and
          supports, and for each needed tag who needs it and who supports it.

        It reads the study and changes nothing. The recipe is known by the position recorded
        when the study was built, and the recipes are not asked for again.

        Returns:
            A new dictionary.

        Raises:
            RegistryError: if a component declares a capability tag that is malformed or not
                in the vocabulary (a defect of the component).
        """
        return describeStudy(
            self._problem,
            self._goal,
            self._resolved_policy,
            recipe_position=self._recipe_position,
        )

    def save(
        self, repository: AbstractRepository[Any] | Mapping[str, Any] | ComponentConfig
    ) -> None:
        """Saves the study to a repository as one snapshot document (specification 5.11, FR11,
        FR12; ADR-0014).

        The document holds everything that a study is and everything that has happened to it,
        as plain data: the name, the problem, the goal, the resolved policy, analyses and
        stopping criteria, the runtime settings and the tolerances of the parameterization
        check, every trial in every state (a pending trial is stored as pending), the version
        of the history, the number of asks made so far, the state that each component keeps of
        its own (`componentStates`), where the study came from (`reproducibility`) and the
        manifest of the registered components in use, with the plugin that provided each. The
        configuration is written resolved, as `toConfig` writes it, so a later release that
        changes a default or a recipe cannot change what the document means. What is not
        stored is derived from it and is rebuilt on demand: the fitted surrogate and the
        tensors made of the trials (ADR-0014 decision 8).

        Saving reads the study and changes nothing in it: not the history, not the counters,
        not the components. It replaces the document that the repository holds, whole or not
        at all (`AbstractRepository`). The reproducibility record is the one captured when the
        study was built, so a study that is loaded, continued and saved again still says where
        it began.

        Args:
            repository: Where to save. A repository object, or the configuration of one: a
                mapping whose `type` is the registered name of a repository, as in
                `{"type": "json_v1", "path": "study.json"}`, or a validated configuration.
                A path alone is not a repository, because the study picks no medium on its
                own (specification 3.3).

        Raises:
            ConfigError: if `repository` is a path or another thing that is not a repository
                or its configuration, names no registered repository or does not validate; if
                a component exported a state that a snapshot cannot hold; or if the medium
                cannot be written. The message names the field or the medium, and the
                document that was stored before is then unchanged.
        """
        target = resolveRepository(repository)
        snapshot = buildSnapshot(
            name=self._name,
            problem=self._problem,
            goal=self._goal,
            policy=self._resolved_policy,
            analyses=self._analyses,
            stopping=self._stopping,
            runtime=self._runtime,
            parameterization_check=self._parameterization_check,
            recipe_position=self._recipe_position,
            trials=self._history.trials(),
            history_version=self._history.version,
            ask_count=self._ask_count,
            component_states=self.componentStates(),
            reproducibility=self._reproducibility,
        )
        target.save(snapshot)
        logger.info(
            "Saved the study to %s: %d trials, %d asks.",
            target.location,
            len(snapshot.trials),
            snapshot.ask_count,
        )

    @classmethod
    def load(
        cls, repository: AbstractRepository[Any] | Mapping[str, Any] | ComponentConfig
    ) -> Self:
        """Rebuilds a study from the snapshot that a repository holds, and nothing else
        (specification 5.11, FR11, FR12; ADR-0014).

        The document is read as plain data and checked before anything is built, in this
        order: it is brought to the current format version if it is older (a newer one is
        refused, naming both versions), the registered components that it names are checked
        against the registries (every missing one is reported together, each with the plugin
        that provided it when that is known), and it is validated as a snapshot. Loading never
        imports a plugin and executes no code from the document; a component that is missing
        is reported, and importing its plugin is the caller's act (`loadPlugins`).

        The study is then built from the configuration that the document holds, through
        `fromConfig`, so it is checked as a built study always is. That configuration is
        resolved and is used as it is: no recipe is run, the goal is not asked for its default
        analyses, and no default of the installed version is applied to a field that the
        document holds (ADR-0014 decision 2). Then what has happened to the study is put back
        without replaying it:

        - **the history**, every trial in the state it was saved in and the version of the
          history, after each trial is checked against the problem: its parameterization must
          be legal and its observation must be for the problem's outcomes;
        - **the ask counter**, which keys every random stream, so that the next ask draws from
          the streams that an uninterrupted study would;
        - **the name, the recipe position and the reproducibility record**, as they were: the
          record says where the study began and is not replaced by the environment that
          loaded it;
        - **the state of each component**, given back by `restoreComponentStates`.

        No component is told of any trial: the state that a policy keeps of the history is in
        the snapshot, and telling it again would count the trials twice. A pending trial is
        pending, and the loaded study accepts `tell`, `fail` and `abandon` for it as the saved
        one did. The first ask after a load refits the surrogate, because the cache is empty:
        the fit is derived from the history, the configuration and the seed (ADR-0014 decision
        8).

        A difference between the libraries that created the study and the ones installed now
        is logged at `WARNING` and kept as `environment_differences`; it never stops the load.

        Args:
            repository: Where to load from, as for `save`: a repository object, or a mapping
                with the registered `type` of one and its settings, or a validated
                configuration.

        Returns:
            The study, with the history, the counters and the component states of the
            snapshot. It shares nothing with the repository.

        Raises:
            ConfigError: if `repository` is not a repository or its configuration, nothing is
                stored or the medium cannot be read, the document is not a valid snapshot (an
                unknown or missing field, a wrong type, a format version this planexs does not
                read, a configuration that does not validate against the installed schemas),
                a trial is not legal for the problem, or a state is filed under a path that
                names no component. The message names the medium and the path of the field.
            RegistryError: if the document names a component that is not registered here. The
                message lists every such component with its plugin when known.
            CompatibilityError: if the stored policy or a stored criterion has a need that no
                participant of the study meets in this environment.
        """
        source = resolveRepository(repository)
        loaded = source.loadWithReport()
        snapshot = loaded.snapshot
        parts = validateConfig(
            StudyConfig,
            {
                "name": snapshot.name,
                "problem": snapshot.problem,
                "goal": snapshot.goal,
                "policy": snapshot.policy,
                "seed": snapshot.reproducibility.seed_entropy,
                "runtime": snapshot.runtime,
                "parameterization_check": snapshot.parameterization_check,
                "analyses": list(snapshot.analyses),
                "stopping": list(snapshot.stopping),
            },
            label=f"the study stored in {source.location}",
        )
        study = cls.fromConfig(parts)
        study._history = restoreHistory(
            snapshot.trials,
            snapshot.history_version,
            problem=study._problem,
            check=study._parameterization_check,
            where=source.location,
        )
        study._ask_count = snapshot.ask_count
        study._recipe_position = snapshot.recipe_position
        study._reproducibility = snapshot.reproducibility
        study._environment_differences = loaded.environment_differences
        study.restoreComponentStates(snapshot.component_states)
        logger.info(
            "Loaded the study from %s: %d trials, %d asks.",
            source.location,
            len(snapshot.trials),
            snapshot.ask_count,
        )
        return study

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

    def _stateView(self) -> StudyStateView:
        """The read-only view of the study that a policy is given, for the next ask.

        It holds a copy of the history as it is now, so a trial that changes afterwards is not
        in it, and the tolerances of the study's parameterization check, which a policy hands
        to the surrogate it fits. Its ask index is the number of asks made so far, which is
        the index of the ask that would come next, so a stream that the view derives is the
        stream that the next ask would draw from.

        Returns:
            A new view.
        """
        return StudyStateView(
            problem=self._problem,
            goal=self._goal,
            trials=self._history.trials(),
            history_version=self._history.version,
            ask_index=self._ask_count,
            random_sources=self._random_sources,
            parameterization_check=self._parameterization_check,
        )

    def _analysisState(self) -> AnalysisState:
        """The read-only state of the study that an analysis or a stopping criterion is given.

        It holds a copy of the history as it is now, so a trial that changes afterwards is not
        in it. Its ask index is the number of asks made so far, as the policy's view has it, so
        a stream that it derives is the stream that the next ask would draw from, and an
        analysis that is run twice with no ask in between draws the same numbers.

        Returns:
            A new state.
        """
        return AnalysisState(
            problem=self._problem,
            goal=self._goal,
            trials=self._history.trials(),
            history_version=self._history.version,
            ask_index=self._ask_count,
            random_sources=self._random_sources,
        )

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


def _requireName(name: object) -> None:
    """Checks that the name of a study is `None` or a text that says something.

    Args:
        name: What the caller gave as the name of the study.

    Raises:
        ConfigError: if it is neither `None` nor a string, or the string is blank. A blank
            name is not a name: `None` says that the study has none.
    """
    if name is None or (isinstance(name, str) and name.strip()):
        return
    raise ConfigError(
        f"The name of a study must be a text that says something, or None for a study that "
        f"has none, but got {name!r}.",
        component="study",
        field_path="name",
        suggestion="give a name such as 'yield-campaign-3', or leave it out",
    )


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


def _requireCount(n: object) -> int:
    """Checks the number of points that an ask wants, so that a bad one is reported by the
    study with its name and not by the policy, which an opaque one may not do.

    Args:
        n: The argument.

    Returns:
        The number as a Python `int`.

    Raises:
        ConfigError: if it is not a whole number of one or more (a `bool` is not one).
    """
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
        raise ConfigError(
            f"An ask needs the number of points to be a whole number of one or more, but got "
            f"{n!r}.",
            component="study",
            field_path="n",
            suggestion="ask for one point or more, for example `study.ask(3)`",
        )
    return int(n)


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
