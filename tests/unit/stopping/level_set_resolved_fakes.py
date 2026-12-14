"""Fakes shared by the tests of `level_set_resolved_v1` (roadmap task P7-10).

The criterion decides from a level-set estimate, so most of its tests feed it a **stand-in
estimate**: a hand-built `LevelSetEstimateResult` with exactly the number of candidates and of
uncertain candidates that a test wants, returned by a registered stand-in analysis that the
criterion has nested as its `estimate`. The expected answers are then worked out by hand from
the two numbers written in the test, never by fitting a model. The stand-in analysis asks its
provider for the surrogate, as the real estimate does, so that the way the criterion handles a
history that is too short, and a fit that is flagged low-data, is the way it is handled for
real.

Kept in a module of its own and not in `conftest.py`, so that the test files can import what is
not a fixture.
"""

from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import Field, create_model

from planexs import Real, SearchSpace
from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.AnalysisResult import AnalysisResult
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.LevelSetEstimateResult import LevelSetEstimateResult
from planexs.analyses.LevelSetPoint import LevelSetPoint
from planexs.analyses.registerAnalysis import registerAnalysis
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.resolveComponent import resolveComponent
from planexs.core.RngTree import RngTree
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Outcome import Outcome
from planexs.domain.Problem import Problem
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.LevelSetGoal import LevelSetGoal
from planexs.goals.LevelSetGoalConfig import LevelSetGoalConfig
from planexs.goals.OptimizeGoal import OptimizeGoal
from planexs.goals.OptimizeGoalConfig import OptimizeGoalConfig
from planexs.stopping.LevelSetResolved import LevelSetResolved
from planexs.stopping.stoppingRegistry import stoppingRegistry
from planexs.surrogates.FitStatus import FitStatus
from planexs.surrogates.Surrogate import Surrogate

#: The level of the goals below, and the one the stand-in estimates are classified at.
LEVEL = 0.5

#: The name that the stand-in analysis is registered under.
STAND_IN = "standin_estimate_v1"


def makeProblem(kind: str = "continuous") -> Problem:
    """A problem with one real parameter `x` in `[0, 1]` and one outcome `y`."""
    return Problem(
        search_space=SearchSpace([Real("x", 0.0, 1.0)]),
        outcomes=[Outcome(name="y", type=kind)],
    )


def makeGoal(level: float | None = LEVEL) -> AbstractGoal[Any]:
    """A level-set goal on `y`, at `level` (the default of the goal when `None`)."""
    return LevelSetGoal(LevelSetGoalConfig(outcome="y", level=level))


def makeOptimizeGoal() -> AbstractGoal[Any]:
    """A goal that this criterion cannot answer: maximizing `y`."""
    return OptimizeGoal(OptimizeGoalConfig(outcomes={"y": "maximize"}))


def makeState(
    *,
    goal: AbstractGoal[Any] | None = None,
    problem: Problem | None = None,
    history_version: int = 0,
) -> AnalysisState:
    """A state with no trial: the stand-in estimate does not read them, and a real estimate is
    only run by the tests that fit a model and attach their own data.
    """
    return AnalysisState(
        problem=makeProblem() if problem is None else problem,
        goal=makeGoal() if goal is None else goal,
        trials=[],
        history_version=history_version,
        ask_index=0,
        random_sources=RngTree(7),
    )


def standInEstimate(
    n_candidates: int,
    n_uncertain: int,
    *,
    history_version: int = 0,
    analysis: str = STAND_IN,
    outcome: str = "y",
    level: float = LEVEL,
) -> LevelSetEstimateResult:
    """A level-set estimate of `n_candidates` candidates, `n_uncertain` of them uncertain.

    The uncertain candidates have a band of one standard deviation that holds the level, and
    the others lie wholly above it; every band and label is written out here and then checked
    by the result itself when it is built.

    Args:
        n_candidates: How many candidates, at least 1.
        n_uncertain: How many of them are uncertain, between 0 and `n_candidates`.
        history_version: The history version that the result says it was made on.
        analysis: The name that the result gives as its analysis.
        outcome: The outcome that the result says it describes.
        level: The level of the goal, which the stand-in treats as the latent level too.
    """
    points: list[LevelSetPoint] = []
    for position in range(n_candidates):
        uncertain = position < n_uncertain
        mean, std = (level, 0.2) if uncertain else (level + 1.0, 0.1)
        points.append(
            LevelSetPoint(
                parameters={"x": position / n_candidates},
                mean=mean,
                std=std,
                lower=mean - std,
                upper=mean + std,
                label="uncertain" if uncertain else "above",
            )
        )
    nearest = sorted(points, key=lambda point: abs(point.mean - level))
    return LevelSetEstimateResult(
        analysis=analysis,
        history_version=history_version,
        outcome=outcome,
        level=level,
        latent_level=level,
        space="latent",
        band_width=1.0,
        candidate_source="sample",
        n_above=n_candidates - n_uncertain,
        n_below=0,
        n_uncertain=n_uncertain,
        candidates=tuple(points),
        boundary=(nearest[0],),
    )


class OtherResult(AnalysisResult):
    """A result that is not a level-set estimate, for a stand-in that gives the wrong thing."""

    note: str = "not an estimate"


class StandInSurrogate:
    """The part of a `Surrogate` that the criterion reads: the fit status."""

    def __init__(self, *, n_observations: int = 12, low_data: bool = False) -> None:
        self.status = FitStatus(n_observations=n_observations, is_low_data=low_data)


class StandInProvider:
    """A provider that counts how often it is asked, and gives the same stand-in surrogate each
    time, or raises the error it was given.
    """

    def __init__(
        self,
        *,
        n_observations: int = 12,
        low_data: bool = False,
        error: Exception | None = None,
    ) -> None:
        self.calls = 0
        self._error = error
        self._surrogate = StandInSurrogate(n_observations=n_observations, low_data=low_data)

    def surrogate(self) -> Surrogate:
        """Counts the call, then raises the error or gives the stand-in surrogate."""
        self.calls += 1
        if self._error is not None:
            raise self._error
        return self._surrogate  # type: ignore[return-value]


def defineStandInEstimate(
    name: str = STAND_IN,
    *,
    needs: frozenset[str] = frozenset(),
) -> type[AbstractAnalysis[Any, AnalysisResult]]:
    """Registers the stand-in estimate in the (swapped) registry and returns its class.

    Its configuration says how many candidates and how many uncertain ones to report, and
    `returns` says whether it gives an estimate (`"estimate"`) or a result of another kind
    (`"other"`). It asks its provider for the surrogate, as the real estimate does, and it
    records each call in `ran`, so a test can tell whether it ran and with which state.

    Args:
        name: The registered name.
        needs: The tags the entry declares as needed.

    Returns:
        The registered class.
    """
    schema: type[ComponentConfig] = create_model(
        "StandInEstimateConfig",
        __base__=ComponentConfig,
        type=(Literal[name], Field(default=name, description="The registered name.")),  # type: ignore[valid-type]
        n_candidates=(int, Field(default=100, ge=1, description="How many candidates.")),
        n_uncertain=(int, Field(default=0, ge=0, description="How many are uncertain.")),
        returns=(
            Literal["estimate", "other"],
            Field(default="estimate", description="What kind of result to give."),
        ),
    )

    @registerAnalysis(
        name,
        config=schema,
        description="A stand-in level-set estimate for tests.",
        needs=needs,
    )
    class StandInEstimate(AbstractAnalysis[Any, AnalysisResult]):
        """Asks for the surrogate, records the call and gives the configured estimate."""

        ran: ClassVar[list[AnalysisState]] = []

        def compute(self, state: AnalysisState, provider: SurrogateProvider) -> AnalysisResult:
            """Records the state, asks the provider, and gives the stand-in result."""
            type(self).ran.append(state)
            provider.surrogate()
            if self.config.returns == "other":
                return OtherResult(
                    analysis=self.config.type, history_version=state.history_version
                )
            return standInEstimate(
                self.config.n_candidates,
                self.config.n_uncertain,
                history_version=state.history_version,
                analysis=self.config.type,
            )

    return StandInEstimate


def makeCriterion(
    threshold: float,
    *,
    estimate: dict[str, Any] | None = None,
    stop_on_low_data_fit: bool | None = None,
    goal: AbstractGoal[Any] | None = None,
    problem: Problem | None = None,
) -> LevelSetResolved:
    """The criterion, made the way a study makes one: resolve a mapping, then call the builder.

    Args:
        threshold: The share of uncertain candidates below which the level set is resolved.
        estimate: The nested estimate analysis, as a mapping with its `type`, or `None` for the
            default of the schema.
        stop_on_low_data_fit: The setting, or `None` for the default.
        goal: The goal of the study, a level-set goal by default.
        problem: The problem of the study, the default problem if none is given.
    """
    data: dict[str, Any] = {
        "type": "level_set_resolved_v1",
        "uncertain_fraction_threshold": threshold,
    }
    if estimate is not None:
        data["estimate"] = estimate
    if stop_on_low_data_fit is not None:
        data["stop_on_low_data_fit"] = stop_on_low_data_fit
    resolved = resolveComponent(stoppingRegistry(), data)
    criterion = resolved.entry.builder(
        resolved.config,
        problem=makeProblem() if problem is None else problem,
        goal=makeGoal() if goal is None else goal,
        runtime=RuntimeConfig(),
    )
    assert isinstance(criterion, LevelSetResolved)
    return criterion
