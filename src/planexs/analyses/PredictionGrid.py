"""The `prediction_grid_v1` analysis: the surrogate's prediction on a grid or a slice."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Self

from planexs.analyses.AbstractAnalysis import AbstractAnalysis
from planexs.analyses.AnalysisState import AnalysisState
from planexs.analyses.GridAxis import GridAxis
from planexs.analyses.gridAxisLevels import gridAxisLevels
from planexs.analyses.gridParameterizations import gridParameterizations
from planexs.analyses.OutcomeGrid import OutcomeGrid
from planexs.analyses.PredictionGridConfig import PredictionGridConfig
from planexs.analyses.PredictionGridResult import PredictionGridResult
from planexs.analyses.registerAnalysis import registerAnalysis
from planexs.analyses.resolveFixedParameters import resolveFixedParameters
from planexs.analyses.SurrogateProvider import SurrogateProvider
from planexs.core.ConfigError import ConfigError
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.ParameterizationError import ParameterizationError
from planexs.domain.parameters.Parameter import Parameter
from planexs.domain.parameters.ParameterValueError import ParameterValueError
from planexs.domain.Problem import Problem
from planexs.encoding.ParameterEncoding import LevelValue
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.surrogates.Surrogate import Surrogate


@registerAnalysis(
    "prediction_grid_v1",
    config=PredictionGridConfig,
    description=(
        "The mean and standard deviation that the surrogate predicts for each outcome on a "
        "grid or a slice of the search space: chosen parameters varied, the others held fixed."
    ),
    needs=frozenset({"posterior:marginal_normal"}),
)
class PredictionGrid(AbstractAnalysis[PredictionGridConfig, PredictionGridResult]):
    """What the surrogate predicts at the points of a grid or a slice of the search space
    (specification 5.10; FR7, FR8).

    Predicting at a parameterization is an operation of the surrogate (`Surrogate.predict`,
    FR7), and this analysis adds the one thing that operation does not do: it chooses the
    parameterizations. The caller names the parameters to vary (the `axes`), and the analysis
    evaluates the surrogate at every combination of their values, with every other searched
    parameter held at one value. One axis is a slice along a line, two are a slice through a
    plane (a map of the model), and naming every searched parameter is the full grid. It is an
    analysis of the surrogate and not of the history: it needs no goal, and it runs with no
    loop (FR22).

    **The values of an axis** come from the axis (`PredictionAxisConfig`): the values it
    gives, or, for a range, a spread over its whole domain that follows its scale (evenly
    spaced in the logarithm for a log-scaled range) and is rounded onto its grid, or, for a
    choice, all its levels. Values that rounding made equal are kept once, and the result
    lists the values that the axis really took (`GridAxis`).

    **The other parameters are held at one value**: the one in `fixed`, or else the default of
    the parameter (FR13). A parameter that has neither is an error that names it, and is never
    given a value silently, because any rule for choosing one (the midpoint, the best observed
    point) is a different question. The one exception is a conditional parameter, which
    exists only when a choice takes a given value: it needs a value only at the points where
    it exists, and a point that needs one that has none is an error. The result lists every
    value that was held and where it came from (`FixedParameter`), so it says which slice it
    is a slice of.

    **The points** are parameterizations on natural values, as the encoder decodes them: a
    parameter that has a single value is added, a derived one is computed, and a conditional
    one is absent where its choice does not switch it on, so two points of the grid that
    differ only in such a parameter have the same prediction. A point that breaks a
    constraint of the search space is not a legal point of the problem and is not evaluated:
    its entries are `None` and `is_feasible` is `False` there. A grid with no feasible point
    is an error that gives the first violation, and one larger than `max_points` is refused
    before anything is computed.

    **What the numbers describe** is what the `prediction` options say, and the result
    states it (specification 3.11): the space (`"latent"` or `"response"`), whether the
    standard deviation includes the observation noise, and how many observations the
    surrogate was fitted on, with the builder's judgement of whether that is too few. The
    options are those of `Surrogate.predict` and are passed to it as they are, so a request
    that it refuses, such as noise for a binary outcome, is refused with its own error.

    **Cost and randomness.** The surrogate predicts all the points that satisfy the constraints
    in one batched call, and every point is also built, checked and encoded one by one, which
    is the larger part of the cost. No random number is drawn: the same state and the same
    surrogate give the same result. The goal of the state is not read, and the surrogate is
    asked for once, after the configuration has been checked against the problem.

    Needs `posterior:marginal_normal`, which the surrogate declares (a mean and a standard
    deviation at each point): the compatibility check refuses it for a surrogate without one,
    before it runs.

    Args:
        config: The validated configuration.
        runtime: The runtime settings of the study, which choose the precision with which a
            range is swept. `None` means `RuntimeConfig()`, the defaults of the schema.
    """

    def __init__(
        self, config: PredictionGridConfig, *, runtime: RuntimeConfig | None = None
    ) -> None:
        """Keeps the configuration and the runtime settings."""
        super().__init__(config)
        self._runtime = RuntimeConfig() if runtime is None else runtime

    @classmethod
    def fromConfig(
        cls,
        config: PredictionGridConfig,
        *,
        problem: Problem,
        goal: AbstractGoal[Any],
        runtime: RuntimeConfig,
    ) -> Self:
        """The builder of the registered analysis: keeps the configuration and the runtime
        settings, which choose the precision with which a range is swept.

        Args:
            config: The configuration.
            problem: What can be varied and what is measured. It is checked when the analysis
                is computed, against the state it is given, and not kept.
            goal: What the study is for. It is not read.
            runtime: The precision, the device and the determinism of the study.

        Returns:
            The analysis.
        """
        del problem, goal  # not needed to build: the state gives the problem when it runs
        return cls(config, runtime=runtime)

    def compute(
        self, state: AnalysisState, provider: SurrogateProvider
    ) -> PredictionGridResult:
        """The prediction of every reported outcome at every point of the grid.

        Args:
            state: The read-only state of the study. Its problem must have the parameters that
                the configuration names. Its goal is not read.
            provider: Gives the surrogate fitted to the history. It is asked once, after the
                configuration has been checked against the problem.

        Returns:
            The result: the axes, the values the other parameters were held at, which points
            satisfy the constraints, and the mean and standard deviation of each outcome.

        Raises:
            ConfigError: if the configuration names a parameter that does not exist, is
                computed or has a single value, gives a value that is not legal for its
                parameter, asks for `n_points` of a choice, leaves a searched parameter with no
                value, needs a conditional parameter that has none, asks for a grid larger than
                `max_points` or one with no feasible point, or names an outcome that the
                surrogate does not model. The message names the analysis and the field.
            Exception: whatever the provider raises when it cannot give a surrogate, for
                example `ModelNotReadyError` for a history with too few completed trials, and
                what `Surrogate.predict` raises for a request that it refuses.
        """
        declared = self._requireLegalConfiguration(state)
        surrogate = provider.surrogate()
        names = self._reportedOutcomes(surrogate)
        encoder = surrogate.encoder
        axes = self._axes(declared, surrogate)
        held, fixed, unset = resolveFixedParameters(
            declared,
            encoder,
            [axis.parameter for axis in axes],
            self.config.fixed,
            component=self.label,
        )
        points = gridParameterizations(encoder, axes, held, unset, component=self.label)
        violations = [_violation(surrogate.problem, point) for point in points]
        is_feasible = tuple(violation is None for violation in violations)
        if not any(is_feasible):
            raise ConfigError(
                f"No point of the grid of {len(points)} satisfies the constraints of the "
                f"search space, so there is nothing to evaluate. The first point fails with: "
                f"{violations[0]}",
                component=self.label,
                field_path="fixed",
                suggestion="hold the parameters that do not vary at values that the "
                "constraints allow, or change the axes",
            )
        prediction = surrogate.predict(
            [point for point, ok in zip(points, is_feasible, strict=True) if ok],
            self.config.prediction,
        )
        return PredictionGridResult(
            analysis=self.config.type,
            history_version=state.history_version,
            space=prediction.space,
            includes_observation_noise=prediction.includes_observation_noise,
            n_observations=surrogate.status.n_observations,
            is_low_data=surrogate.status.is_low_data,
            axes=tuple(axes),
            fixed=fixed,
            is_feasible=is_feasible,
            outcomes=tuple(
                OutcomeGrid(
                    outcome=name,
                    mean=_spread(prediction.mean[name], is_feasible),
                    std=_spread(prediction.std[name], is_feasible),
                )
                for name in names
            ),
        )

    def _requireLegalConfiguration(self, state: AnalysisState) -> dict[str, Parameter]:
        """Checks what the configuration says against the problem, before a model is fitted.

        Everything that can be checked from the problem alone is checked here: that every axis
        and every fixed value names a parameter of the search space that is not computed, and
        that every value that is given is legal for its parameter. What needs the encoder
        (whether a parameter is searched, how many values a choice has) is checked once the
        surrogate has been asked for.

        Args:
            state: The state of the study.

        Returns:
            The parameters of the search space, by name.

        Raises:
            ConfigError: naming the field, if a name is not a parameter or is computed, or a
                value is not legal for its parameter.
        """
        declared = {
            parameter.name: parameter for parameter in state.problem.search_space.parameters
        }
        for position, axis in enumerate(self.config.axes):
            path = f"axes[{position}]"
            parameter = self._requireVariable(declared, axis.parameter, f"{path}.parameter")
            for index, value in enumerate(axis.values or ()):
                self._requireLegalValue(parameter, value, f"{path}.values[{index}]")
        for name, value in self.config.fixed.items():
            parameter = self._requireVariable(declared, name, f"fixed.{name}")
            self._requireLegalValue(parameter, value, f"fixed.{name}")
        return declared

    def _requireVariable(
        self, declared: Mapping[str, Parameter], name: str, field_path: str
    ) -> Parameter:
        """Finds a parameter that the configuration names, and checks that it is not computed.

        Args:
            declared: The parameters of the search space, by name.
            name: The name that the configuration gives.
            field_path: The field that gives it, for the error.

        Returns:
            The parameter.

        Raises:
            ConfigError: if there is no such parameter, listing those there are, or it is
                computed from others, so that it has no value of its own to vary or hold.
        """
        if name not in declared:
            raise ConfigError(
                f"The parameter {name!r} is not in the search space {list(declared)!r}.",
                component=self.label,
                field_path=field_path,
                suggestion="check the spelling, or name a parameter of the search space",
            )
        if declared[name].is_computed:
            raise ConfigError(
                f"The parameter {name!r} is computed from other parameters, so it has no "
                "value of its own to vary or to hold.",
                component=self.label,
                field_path=field_path,
                suggestion="vary or hold the parameters that it is computed from",
            )
        return declared[name]

    def _requireLegalValue(
        self, parameter: Parameter, value: LevelValue, field_path: str
    ) -> None:
        """Checks that a value that the configuration gives is legal for its parameter.

        Args:
            parameter: The parameter.
            value: The value.
            field_path: The field that gives it, for the error.

        Raises:
            ConfigError: carrying what the parameter says about the value, if it is not legal.
        """
        try:
            parameter.validateValue(value)
        except ParameterValueError as error:
            raise ConfigError(
                error.message,
                component=self.label,
                field_path=field_path,
                suggestion=error.suggestion,
            ) from error

    def _axes(self, declared: Mapping[str, Parameter], surrogate: Surrogate) -> list[GridAxis]:
        """The axes of the grid, with the values each takes, and the check of its size.

        Args:
            declared: The parameters of the search space, by name.
            surrogate: The surrogate, whose encoder says how each parameter is encoded.

        Returns:
            The axes, in the order of the configuration.

        Raises:
            ConfigError: if an axis cannot be built (see `gridAxisLevels`) or the grid would
                hold more than `max_points` points.
        """
        axes = [
            GridAxis(
                parameter=axis.parameter,
                values=gridAxisLevels(
                    axis,
                    declared[axis.parameter],
                    surrogate.encoder,
                    self._runtime,
                    default_points=self.config.n_axis_points,
                    max_points=self.config.max_points,
                    component=self.label,
                    field_path=f"axes[{position}]",
                ),
            )
            for position, axis in enumerate(self.config.axes)
        ]
        size = math.prod(len(axis.values) for axis in axes)
        if size > self.config.max_points:
            shape = " x ".join(str(len(axis.values)) for axis in axes)
            raise ConfigError(
                f"The grid would hold {shape} = {size} points, more than the "
                f"{self.config.max_points} that it may.",
                component=self.label,
                field_path="max_points",
                suggestion="vary fewer parameters, give fewer points to an axis, or raise "
                "max_points",
            )
        return axes

    def _reportedOutcomes(self, surrogate: Surrogate) -> list[str]:
        """The outcomes to report: those that were asked for, or all that the model has.

        Args:
            surrogate: The surrogate.

        Returns:
            The names, in the order asked for, or in the order of the model's outputs.

        Raises:
            ConfigError: if a name that was asked for is not modelled. The message lists those
                that are.
        """
        modelled = list(surrogate.outcome_names)
        wanted = modelled if self.config.outcomes is None else list(self.config.outcomes)
        missing = [name for name in wanted if name not in modelled]
        if missing:
            raise ConfigError(
                f"The {self.label} was asked to report {missing!r}, but the surrogate "
                f"models only {modelled!r}.",
                component=self.label,
                field_path="outcomes",
                suggestion="name outcomes that the surrogate models, or leave 'outcomes' "
                "unset",
            )
        return wanted


def _violation(
    problem: Problem, point: Mapping[str, LevelValue]
) -> ParameterizationError | None:
    """Whether a point of the grid is legal for the problem, and if not, why.

    The points are built from legal values, so what can be wrong with one is a constraint that
    it breaks.

    Args:
        problem: The problem.
        point: The parameterization of a point of the grid.

    Returns:
        `None` if the point is legal, else the error that says what is wrong with it.
    """
    try:
        problem.validateParameterization(point)
    except ParameterizationError as error:
        return error
    return None


def _spread(values: Sequence[float], is_feasible: Sequence[bool]) -> tuple[float | None, ...]:
    """Puts the values predicted at the feasible points back at their place in the grid.

    Args:
        values: One value for each feasible point, in the order of the grid.
        is_feasible: For each point of the grid, whether it was evaluated.

    Returns:
        One entry for each point of the grid: the value, or `None` where it was not evaluated.
    """
    evaluated = iter(values)
    return tuple(next(evaluated) if ok else None for ok in is_feasible)
