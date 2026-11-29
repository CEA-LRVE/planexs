"""The configuration schema of the `botorch_relaxed_v1` optimizer."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from planexs.core.ComponentConfig import ComponentConfig
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig


class BotorchRelaxedConfig(ComponentConfig):
    """The configuration of the `botorch_relaxed_v1` optimizer: the engine's gradient-based
    search on the relaxed encoding.

    It is the stored form of the optimizer (what a configuration file says), and
    `BotorchRelaxedOptimizer.fromConfig` builds the optimizer from it (specification 5.8,
    5.12). Every number that the search and its fallback decide with is a field here and is
    written nowhere else (specification 3.4): how many restarts the search makes, how many
    raw candidates it picks them from, how many iterations a restart may take, how many random
    feasible points the fallback looks at, and the settings of the sampler that draws feasible
    points (`sampling`).

    The defaults are the values that the legacy alpha layer used before they became settings,
    so that a study that sets nothing searches exactly as it did. A study stores its settings
    in its resolved configuration, so a later change of a default never alters how an old
    study searches.

    Attributes:
        type: The registered name, always `"botorch_relaxed_v1"`.
        num_restarts: The restarts of each search, in restarts.
        raw_samples: The raw candidates that the restarts are picked from, in candidates.
        max_iterations: The iteration cap of each restart, in iterations.
        fallback_pool_size: The random feasible points that the fallback scores, in points.
        sampling: The settings of the feasible-point sampler.
    """

    type: Literal["botorch_relaxed_v1"] = Field(
        default="botorch_relaxed_v1",
        description=(
            "The registered name of this optimizer, always 'botorch_relaxed_v1'. It selects "
            "the 'botorch_relaxed_v1' entry of the 'acquisition_optimizer' registry, so that "
            "a stored optimizer says which one it is (specification 5.8). It is the only "
            "value the field accepts."
        ),
    )
    num_restarts: int = Field(
        default=10,
        ge=1,
        description=(
            "How many times the gradient-based search restarts from a different starting "
            "point, in restarts per point searched for. An acquisition function has several "
            "local maxima, and a restart that starts in another basin finds another one; the "
            "best of the restarts is kept. More restarts find a better maximum and cost "
            "proportionally more time. It must be at least 1, and at most 'raw_samples', "
            "which the restarts are picked from. The default is 10, the value of the "
            "legacy alpha layer, kept so that a study that sets nothing searches as it did."
        ),
    )
    raw_samples: int = Field(
        default=512,
        ge=1,
        description=(
            "How many candidate points are scored before the search starts, in candidates "
            "per point searched for. The engine draws this many starting candidates, "
            "evaluates the acquisition at each, and starts its 'num_restarts' restarts from "
            "the most promising ones, so a larger number spreads the restarts over better "
            "regions at the price of one evaluation of the acquisition per candidate. It "
            "must be at least 'num_restarts'. The default is 512, the value of the legacy "
            "alpha layer, kept so that a study that sets nothing searches as it did: about "
            "51 candidates for each of the 10 restarts of the default."
        ),
    )
    max_iterations: int = Field(
        default=200,
        ge=1,
        description=(
            "The largest number of iterations of the gradient-based search of one restart, "
            "in iterations of the engine's optimizer. A restart stops when it has converged "
            "or when it has made this many iterations, whichever is first, so the setting "
            "bounds the time of a search whose acquisition is slow to converge, at the price "
            "of a maximum that is not fully reached. The default is 200, the value of the "
            "legacy alpha layer, kept so that a study that sets nothing searches as it did."
        ),
    )
    fallback_pool_size: int = Field(
        default=512,
        ge=1,
        description=(
            "How many random feasible points the fallback scores, in points. The fallback is "
            "the last resort when the search ends at a point that breaks a constraint once "
            "it is rounded onto valid values, and no neighbouring rounding repairs it: the "
            "optimizer then draws this many feasible points, scores each with the "
            "acquisition, and returns the best, with a warning in the log. A larger pool "
            "finds a better point and costs one evaluation of the acquisition for each. The "
            "default is 512: the legacy alpha layer used the value of 'raw_samples' for the "
            "pool, which is 512 by default, and the two are separate settings now, so that "
            "a change of one does not silently change the other."
        ),
    )
    sampling: FeasibleSamplingConfig = Field(
        default_factory=FeasibleSamplingConfig,
        description=(
            "The settings of the feasible-point sampler that the optimizer draws with: the "
            "starting points of the search inside nonlinear constraints, the burn-in and "
            "thinning of the hit-and-run chain that draws them inside linear constraints, "
            "and the random points of the fallback pool, with the schema and the defaults of "
            "a study's 'sampling' settings. They matter only for a search space with "
            "constraints. The fallback keeps only the points that satisfy the constraints "
            "of the study, with their own tolerance, so a larger 'feasibility_tolerance' "
            "here than there does not let a point through."
        ),
    )

    @model_validator(mode="after")
    def _checkRestartsFitRawSamples(self) -> Self:
        """Checks that the raw candidates are at least as many as the restarts picked from
        them.

        Returns:
            The configuration, unchanged.

        Raises:
            ValueError: if `raw_samples` is smaller than `num_restarts`. The message says
                which two numbers, and how to fix it.
        """
        if self.raw_samples < self.num_restarts:
            raise ValueError(
                f"raw_samples ({self.raw_samples}) must be at least num_restarts "
                f"({self.num_restarts}): the restarts are picked from the raw candidates. "
                "Raise raw_samples or lower num_restarts."
            )
        return self
