"""The `composed_v1` policy: a design, then a model (design phase)."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Self

from pydantic import JsonValue

from planexs.core.ConfigError import ConfigError
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.designs.AbstractDesign import AbstractDesign
from planexs.designs.DesignContext import DesignContext
from planexs.designs.designRegistry import designRegistry
from planexs.domain.Problem import Problem
from planexs.domain.TrialState import TrialState
from planexs.encoding.EncodedConstraints import EncodedConstraints
from planexs.encoding.SearchSpaceEncoder import SearchSpaceEncoder
from planexs.encoding.torch_runtime import torchGenerator
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.policies.AbstractPolicy import AbstractPolicy
from planexs.policies.ComposedPolicyConfig import ComposedPolicyConfig
from planexs.policies.registerPolicy import registerPolicy
from planexs.policies.StudyStateView import StudyStateView
from planexs.policies.Suggestion import Suggestion

logger = logging.getLogger(__name__)

#: The path of the stream that the nested design draws from, as the specification names a
#: component (specification 5.11): the design of the policy.
_DESIGN_PATH = "policy.design"


@registerPolicy(
    "composed_v1",
    config=ComposedPolicyConfig,
    description="A design, then a surrogate, an acquisition and an acquisition optimizer.",
)
class ComposedPolicy(AbstractPolicy[ComposedPolicyConfig]):
    """The composed policy: it uses a design until a model has data, then a surrogate, an
    acquisition and an optimizer (specification 5.9, 4, ADR-0013).

    **Staged.** This class has the *design phase* of the policy, and only that: until the model
    phase is added (roadmap task P6-04) every ask is answered by the design, whatever the
    history holds, and `model_phase_start` of the configuration is read by nobody yet. The
    suggestions say so: each is tagged with the phase `design`. The policy is built and tested
    on its own, and no recipe uses it before the model phase exists.

    **Where the points come from.** The design is a component, selected by name in the
    configuration (`design`) and obtained through the `design` registry, so that the policy
    never names one implementation. The policy hands the design a context with the encoder of
    the problem, the constraints rewritten on the encoded columns and a generator derived for
    the ask, and decodes what it proposes. The design guarantees that every point satisfies
    the constraints and decodes to a legal parameterization (specification 5.8), so every
    suggestion is legal and feasible. The policy always asks for as many points as it was
    asked for (`n`), and not for the design's own size: a warm start with enough data has
    already skipped the design phase through `model_phase_start`.

    **Duplicates.** The duplicate rule of the configuration (`duplicates`) says which earlier
    trials a suggestion must differ from, by their state: by default every trial, pending,
    completed, failed and abandoned, so that no experiment is suggested twice, and so that a
    batch, or a worker that asks while others are still evaluating, never receives a point
    that is already being evaluated (specification 5.2, FR10, FR23). Two points are the same
    when the decoded parameterizations are equal, because that is what the caller evaluates:
    in a finite space two draws often land on the same one. When `pending` is among the
    states, the points of the batch being built count as pending from the moment they are
    chosen, so the points of one batch differ from each other. A point that repeats one of
    those trials is dropped and replaced by a new draw, from a new stream, up to
    `duplicates.max_redraws` times, and the policy raises an error if the draws run out before
    the batch is complete. With no state to avoid, every draw is kept.

    **Randomness.** Every number comes from the sources of the view (specification 3.7): the
    first draw uses the stream of `policy.design` for the ask, and the redraws use streams of
    their own, `policy.design.redraw.1` and so on, so that a redraw never offers again the
    points that were repeats. The same study seed, ask index and history give the same
    suggestions, and the policy never touches a global random state.

    **State.** It keeps none: what it decides is read from the view, so `exportState` gives an
    empty dictionary and `importState` accepts one. The model phase keeps its surrogate in the
    cache of the study, which is rebuilt from the history, and not in the policy.

    **Capability tags.** The entry declares none. The tags of the components that the policy
    is made of are reported by the compatibility check of the study, which gathers the
    components as participants (roadmap task P6-05), and the policy itself needs nothing from
    the other participants and supports nothing on its own.

    **Logging.** Each ask logs at INFO the phase and the components it used (specification 8).

    Args:
        config: The validated configuration of the policy.
        runtime: The precision, the device and the determinism of the study.
        encoder: The encoder of the problem's search space, built with the settings of the
            configuration.
        constraints: The constraints of the search space, rewritten on the encoded columns.
        design: The design that the points are drawn from.
    """

    def __init__(
        self,
        config: ComposedPolicyConfig,
        *,
        runtime: RuntimeConfig,
        encoder: SearchSpaceEncoder,
        constraints: EncodedConstraints,
        design: AbstractDesign[Any],
    ) -> None:
        """Keeps the configuration and what the draws are made with."""
        super().__init__(config)
        self._runtime = runtime
        self._encoder = encoder
        self._constraints = constraints
        self._design = design

    @classmethod
    def fromConfig(
        cls,
        config: ComposedPolicyConfig,
        *,
        problem: Problem,
        goal: AbstractGoal[Any],
        runtime: RuntimeConfig,
    ) -> Self:
        """Builds the policy for a problem: its encoder, its constraints and its design.

        The design is looked up in the `design` registry by the `type` of the nested
        configuration and built from it. Nothing is drawn here.

        Args:
            config: The validated configuration.
            problem: What can be varied and what is measured: its search space is what the
                points are drawn in.
            goal: What the study is for. Not used by the design phase.
            runtime: The precision, the device and the determinism of the study.

        Returns:
            The policy.

        Raises:
            RegistryError: if the nested design is not registered.
        """
        del goal  # the design phase does not look at what the study is for
        space = problem.search_space
        encoder = SearchSpaceEncoder(space, runtime, config.encoder)
        constraints = EncodedConstraints(space, encoder, config.sampling)
        design = designRegistry().lookup(config.design.type).builder(config.design)
        return cls(
            config, runtime=runtime, encoder=encoder, constraints=constraints, design=design
        )

    def suggest(self, view: StudyStateView, n: int) -> list[Suggestion]:
        """Suggests `n` parameterizations from the design, avoiding the trials that the
        duplicate rule names.

        Args:
            view: The read-only state of the study. Only its problem, its trials, its ask
                index and its random sources are read.
            n: The number of suggestions, one or more.

        Returns:
            Exactly `n` suggestions, each legal and feasible, none equal to a trial in a
            state of `duplicates.avoid_states` (or, with `pending` among them, to another
            suggestion of the batch), each tagged with the phase `design` and the registered
            name of the design.

        Raises:
            ConfigError: if `n` is not a whole number of one or more.
            RuntimeError: if the design leaves no feasible point to propose, or if after
                `duplicates.max_redraws` redraws fewer than `n` parameterizations that are new
                were found (the space is too small for the batch, or nearly all of it is
                taken).
        """
        self._requireCount(n)
        suggestions = self._suggestFromDesign(view, n)
        logger.info(
            "%s: ask %d, phase design, design %r, %d suggestion(s)",
            self.label,
            view.ask_index,
            self.config.design.type,
            len(suggestions),
        )
        return suggestions

    def exportState(self) -> dict[str, JsonValue]:
        """The state of the policy: none, so an empty dictionary.

        Returns:
            A new empty dictionary.
        """
        return {}

    def importState(self, state: Mapping[str, JsonValue]) -> None:
        """Takes back the state that `exportState` gave, which is empty.

        Args:
            state: The state to take back.

        Raises:
            ConfigError: if the state is not empty: it was not made by this policy.
        """
        if state:
            raise ConfigError(
                f"The {self.label} keeps no state, but was given one with the keys "
                f"{sorted(state)!r}.",
                component=self.label,
                field_path="state",
                suggestion="import only a state that the same policy exported",
            )

    def _suggestFromDesign(self, view: StudyStateView, n: int) -> list[Suggestion]:
        """The design phase: `n` points from the design that do not repeat an avoided trial.

        Args:
            view: The read-only state of the study.
            n: The number of suggestions, one or more.

        Returns:
            Exactly `n` suggestions tagged with the phase `design`.

        Raises:
            RuntimeError: if the draws run out before `n` new points are found.
        """
        rule = self.config.duplicates
        avoided = set(rule.avoid_states)
        taken = (
            {_keyOf(trial.parameters) for trial in view.trialsIn(*avoided)}
            if avoided
            else set()
        )
        # A point is pending from the moment it is chosen, so the points of the batch differ
        # from each other exactly when pending trials are avoided.
        batch_is_pending = TrialState.pending in avoided
        metadata = {"phase": "design", "design": self.config.design.type}
        chosen: list[Suggestion] = []
        for redraw in range(rule.max_redraws + 1):
            path = _DESIGN_PATH if redraw == 0 else f"{_DESIGN_PATH}.redraw.{redraw}"
            context = DesignContext(
                problem=view.problem,
                encoder=self._encoder,
                constraints=self._constraints,
                trials=view.trials,
                generator=torchGenerator(view.seedFor(path), self._runtime),
            )
            for row in self._design.propose(context, n - len(chosen)):
                parameters = self._encoder.decode(row)
                key = _keyOf(parameters)
                if key in taken:
                    continue
                if batch_is_pending:
                    taken.add(key)
                chosen.append(Suggestion(parameters=parameters, metadata=metadata))
            if len(chosen) == n:
                return chosen
        states = ", ".join(state.value for state in rule.avoid_states)
        raise RuntimeError(
            f"The {self.label} found only {len(chosen)} of the {n} parameterizations asked "
            f"for that differ from the trials in the states ({states}) and from each other, "
            f"after {rule.max_redraws} redraws of the design {self.config.design.type!r}. "
            f"The search space may be too small for the batch, or nearly all of it has been "
            f"taken. Wait for pending trials to be told, ask for fewer points, raise "
            f"'duplicates.max_redraws', or allow repeats by listing fewer states in "
            f"'duplicates.avoid_states'."
        )

    def _requireCount(self, n: object) -> None:
        """Checks that the number of suggestions asked for is a whole number of one or more.

        Args:
            n: The number to check.

        Raises:
            ConfigError: if it is not.
        """
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ConfigError(
                f"The {self.label} needs the number of suggestions to be a whole number of "
                f"one or more, but got {n!r}.",
                component=self.label,
                field_path="n",
                suggestion="ask for one suggestion or more",
            )


def _keyOf(parameters: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    """A hashable form of a parameterization, so that two of them can be compared and kept.

    Args:
        parameters: The parameterization: a mapping from parameter name to value.

    Returns:
        The pairs of name and value, in the order of the names.
    """
    return tuple(sorted(parameters.items()))
