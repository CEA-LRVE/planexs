"""Fakes for the tests of `Study.analyze` and `Study.shouldStop` (roadmap task P7-11).

A *probe* is a registered analysis or stopping criterion that does nothing useful and records
what it was given: whether it ran, the state it read, and (for an analysis) the provider it was
handed. The tests of the study use the real components wherever the question is what they
compute, and a probe wherever the question is what the study did around them: that it checked
the components before running them, what it handed them, and in which order.

Kept in a module of its own and not in `conftest.py`, so that the test files can import what is
not a fixture. The tags a probe declares are real ones from the vocabulary, so a study that is
built with it is checked against the same tags as in production.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import Field, create_model

from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.AnalysisResult import AnalysisResult
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.registerAnalysis import registerAnalysis
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.core.ComponentConfig import ComponentConfig
from planexs.domain.TrialState import TrialState
from planexs.stopping.AbstractStoppingCriterion import AbstractStoppingCriterion
from planexs.stopping.registerStopping import registerStopping
from planexs.stopping.StopDecision import StopDecision

#: The name of the random stream that a probe draws from.
PROBE_STREAM = "probe"


class ProbeResult(AnalysisResult):
    """What a probe analysis saw of the state it was given."""

    label: str = ""
    ask_index: int = 0
    n_completed: int = 0
    n_pending: int = 0
    n_trials: int = 0
    draw: float = 0.0
    observations: int | None = None
    surrogate_id: int | None = None


def probeConfig(name: str, *fields: str) -> type[ComponentConfig]:
    """A configuration schema for a probe, every field described, `type` pinned to `name`.

    Args:
        name: The registered name the schema is for.
        *fields: Which extra fields it has: `use_model` (analyses) and `stop` (criteria).
    """
    extra: dict[str, Any] = {
        "label": (str, Field(default="", description="A mark that tells two probes apart."))
    }
    if "use_model" in fields:
        extra["use_model"] = (
            bool,
            Field(default=False, description="Whether the analysis asks for the surrogate."),
        )
    if "stop" in fields:
        extra["stop"] = (
            bool,
            Field(default=False, description="Whether the criterion says to stop."),
        )
    schema: type[ComponentConfig] = create_model(
        f"{name.title().replace('_', '')}Config",
        __base__=ComponentConfig,
        type=(Literal[name], Field(default=name, description=f"The registered name, {name}.")),  # type: ignore[valid-type]
        **extra,
    )
    return schema


def defineProbeAnalysis(
    name: str = "probe_analysis_v1",
    *,
    needs: frozenset[str] = frozenset(),
    supports: frozenset[str] = frozenset(),
) -> type[AbstractAnalysis[Any, ProbeResult]]:
    """Registers a probe analysis in the (swapped) registry and returns its class.

    The class has `ran`, a list that gets one `(state, provider)` pair each time `compute` is
    called, so a test can tell whether the analysis ran, and with what.

    Args:
        name: The registered name.
        needs: The tags the entry declares as needed.
        supports: The tags the entry declares as supported.

    Returns:
        The registered class.
    """

    @registerAnalysis(
        name,
        config=probeConfig(name, "use_model"),
        description="A probe analysis for tests.",
        needs=needs,
        supports=supports,
    )
    class ProbeAnalysis(AbstractAnalysis[Any, ProbeResult]):
        """Records what it was given and summarizes the state."""

        ran: ClassVar[list[tuple[AnalysisState, SurrogateProvider]]] = []

        def compute(self, state: AnalysisState, provider: SurrogateProvider) -> ProbeResult:
            """Records the call, draws one number from its own stream and, with `use_model`,
            asks the provider for the surrogate.
            """
            type(self).ran.append((state, provider))
            observations: int | None = None
            surrogate_id: int | None = None
            if self.config.use_model:
                surrogate = provider.surrogate()
                observations = surrogate.status.n_observations
                surrogate_id = id(surrogate)
            return ProbeResult(
                analysis=self.config.type,
                history_version=state.history_version,
                label=self.config.label,
                ask_index=state.ask_index,
                n_completed=len(state.trialsIn(TrialState.completed)),
                n_pending=len(state.trialsIn(TrialState.pending)),
                n_trials=len(state.trials),
                draw=float(state.generatorFor(PROBE_STREAM).random()),
                observations=observations,
                surrogate_id=surrogate_id,
            )

    return ProbeAnalysis


def defineProbeCriterion(
    name: str = "probe_stopping_v1",
    *,
    needs: frozenset[str] = frozenset(),
    supports: frozenset[str] = frozenset(),
) -> type[AbstractStoppingCriterion[Any]]:
    """Registers a probe stopping criterion in the (swapped) registry and returns its class.

    It says what its `stop` field says, and records the state it was given in `seen`.

    Args:
        name: The registered name.
        needs: The tags the entry declares as needed.
        supports: The tags the entry declares as supported.

    Returns:
        The registered class.
    """

    @registerStopping(
        name,
        config=probeConfig(name, "stop"),
        description="A probe stopping criterion for tests.",
        needs=needs,
        supports=supports,
    )
    class ProbeCriterion(AbstractStoppingCriterion[Any]):
        """Says what it is told to say, and records the state."""

        seen: ClassVar[list[AnalysisState]] = []
        providers: ClassVar[list[SurrogateProvider | None]] = []

        def evaluate(
            self, state: AnalysisState, provider: SurrogateProvider | None = None
        ) -> StopDecision:
            """Records the state and the provider, and answers with the configured decision."""
            type(self).seen.append(state)
            type(self).providers.append(provider)
            completed = len(state.trialsIn(TrialState.completed))
            return StopDecision(
                criterion=self.config.type,
                history_version=state.history_version,
                stop=self.config.stop,
                reason=f"{self.config.label or 'probe'} saw {completed} completed trials.",
            )

    return ProbeCriterion
