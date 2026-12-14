"""The contract of the `stopping` kind of components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Generic, Self, TypeVar

from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Problem import Problem
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.stopping.StopDecision import StopDecision
from planexs.stopping.stoppingRegistry import stoppingRegistry

ConfigT = TypeVar("ConfigT", bound=ComponentConfig)


class AbstractStoppingCriterion(ABC, Generic[ConfigT]):
    """A registered evaluation of the state of a study that answers continue or stop, with a
    reason (specification 5.10, 6; FR28).

    A trial budget, no recent improvement and a resolved level set are criteria; the catalogue
    is open. A concrete criterion is a subclass of this class, registered under a permanent
    name with `registerStopping` together with the configuration schema that holds its
    settings, and it declares what it needs and supports.

    It has one operation, `evaluate`, which receives the read-only state of the study
    (`AnalysisState`, the same view that an analysis gets: the problem, the goal, every trial
    in every state, the version of the history, the ask index and the random sources) and,
    for a criterion that reads the model, a `SurrogateProvider`, and returns a `StopDecision`.

    **A criterion never changes the study, and never stops it.** It reads the state and
    returns a value; the history is as it was before. The study reports the answer and the
    caller decides what to do with it: no criterion has a way to end the caller's loop
    (FR28). A criterion is a function of its configuration and the state: the same inputs
    give the same decision (specification 3.7), and a criterion that needs a random number
    takes it from the sources of the state (`AnalysisState.seedFor` and `generatorFor`), never
    from a global state.

    **It sees the state, and the model only if it asks.** Most criteria read the trials and
    nothing else (`max_trials_v1`, `no_improvement_v1`) and ignore the provider. One that has
    to read the model, such as `level_set_resolved_v1`, which stops on a resolved level set,
    asks the provider for it, as an analysis does, and so pays for a fit only when it needs
    one; the study fits at the first request and keeps the surrogate, so the criterion reads
    the same model that the policy uses and that the analyses read (specification 5.13). The
    specification's table of kinds gives a criterion "the read-only study state" and an
    analysis the state and, on demand, a surrogate: this is the addition that the table does
    not show, made by roadmap task P7-10 because a resolved level set cannot be read from the
    trials. The parameter is optional so that a criterion that never reads the model, and a
    caller that has no study (a test), can leave it out; `Study.shouldStop` always passes it,
    and a criterion that needs the model and is given none says so with a `ConfigError`.

    **Construction.** The registry entry's builder is `fromConfig`. A criterion is built for a
    problem and a goal, and with the runtime settings of the study, like an analysis: what it
    builds from its configuration can depend on them. The default keeps only the
    configuration. A builder is free of side effects at import and registration time, and
    deterministic given its configuration and its inputs (specification 6).

    **Capability tags.** A criterion is a participant of the compatibility check
    (`Participant`): it has a `label`, and the tags it `needs` some participant to support and
    `supports` itself (specification 5.12). The default is the tags of the registry entry,
    which describe the criterion *type*; a criterion whose tags depend on its configuration
    overrides the two properties, as a goal does. A criterion that answers a level-set goal
    declares the goal tag it needs, so that the study refuses it with any other goal before
    it is evaluated.

    Args:
        config: The validated configuration of the criterion, an instance of the schema it is
            registered with.

    Attributes:
        config: The configuration the criterion was made with. It is a read-only attribute.
    """

    def __init__(self, config: ConfigT) -> None:
        """Keeps the validated configuration."""
        self._config = config

    @property
    def config(self) -> ConfigT:
        """The configuration this criterion was made with (stored: cheap, snake_case)."""
        return self._config

    @classmethod
    def fromConfig(
        cls,
        config: ConfigT,
        *,
        problem: Problem,
        goal: AbstractGoal[Any],
        runtime: RuntimeConfig,
    ) -> Self:
        """The builder of a registered criterion: makes the criterion object that a validated
        configuration describes, for a problem and a goal.

        This is what the registry entry stores as its builder, so
        `resolveComponent(registry, {...})` followed by
        `entry.builder(config, problem=..., goal=..., runtime=...)` gives the criterion. The
        study calls it when it evaluates its criteria, after the goal has been validated
        against the problem.

        The default keeps the configuration and ignores the rest. A criterion that needs the
        problem, the goal or the runtime settings to be built overrides this method.

        Args:
            config: The configuration, an instance of the schema that the criterion is
                registered with.
            problem: What can be varied and what is measured.
            goal: What the study is for.
            runtime: The precision, the device and the determinism of the study.

        Returns:
            The criterion, an instance of the class this is called on.
        """
        del problem, goal, runtime  # for the criteria that override this: see the docstring
        return cls(config)

    @property
    def label(self) -> str:
        """Who this criterion is, as an error message of the compatibility check names it, for
        example `stopping 'max_trials_v1'` (a string built from the stored name: cheap,
        snake_case).
        """
        return f"stopping {self._config.type!r}"

    @property
    def needs(self) -> frozenset[str]:
        """The capability tags this criterion needs some participant to support, for its own
        configuration (a lookup of the entry's tags: cheap, snake_case).

        The default is what the registry entry declares for the type. A criterion whose needs
        depend on its configuration overrides this, and reports only tags that the entry
        declares.
        """
        return stoppingRegistry().lookup(self._config.type).needs

    @property
    def supports(self) -> frozenset[str]:
        """The capability tags this criterion supports, for its own configuration (a lookup of
        the entry's tags: cheap, snake_case).

        The default is what the registry entry declares for the type. A criterion whose tags
        depend on its configuration overrides this, and reports only tags that the entry
        declares. The declaration must be truthful (specification 5.12).
        """
        return stoppingRegistry().lookup(self._config.type).supports

    @abstractmethod
    def evaluate(
        self, state: AnalysisState, provider: SurrogateProvider | None = None
    ) -> StopDecision:
        """Evaluates the criterion on the state of a study.

        The criterion reads the state and returns a value, and changes nothing. The decision
        names the criterion, with `criterion=self.config.type`, and carries the history
        version of the state it was made on, with `history_version=state.history_version`.
        It gives a reason whichever way it answers.

        Args:
            state: The read-only state of the study: the problem, the goal, every trial, the
                version of the history, the ask index and the random sources.
            provider: How to ask the study for its fitted surrogate, if the criterion reads
                the model. A criterion that reads only the trials ignores it. The study
                always passes one, and it is `None` only when no study is evaluating the
                criterion, so a criterion that needs the model and gets `None` raises a
                `ConfigError`.

        Returns:
            The decision, an immutable value.

        Raises:
            ConfigError: if the state is one that the criterion cannot be evaluated on, for
                example a goal of a type it does not answer, or if the criterion needs the
                model and `provider` is `None`. The error names the criterion.
        """
