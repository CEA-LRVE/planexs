"""Writes the state of a study down as a snapshot document."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import JsonValue

from planexs.analyses.analysisRegistry import analysisRegistry
from planexs.core.ComponentEntry import ComponentEntry
from planexs.core.ResolvedComponent import ResolvedComponent
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.core.toResolvedConfig import toResolvedConfig
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.goals.AbstractGoal import AbstractGoal
from planexs.goals.goalRegistry import goalRegistry
from planexs.persistence.buildManifest import buildManifest
from planexs.persistence.formatVersion import CURRENT_FORMAT_VERSION
from planexs.persistence.ReproducibilityMetadata import ReproducibilityMetadata
from planexs.persistence.Snapshot import Snapshot
from planexs.policies.policyRegistry import policyRegistry
from planexs.stopping.stoppingRegistry import stoppingRegistry


def buildSnapshot(
    *,
    name: str | None,
    problem: Problem,
    goal: AbstractGoal[Any],
    policy: ResolvedComponent[ComponentEntry],
    analyses: Sequence[ResolvedComponent[ComponentEntry]],
    stopping: Sequence[ResolvedComponent[ComponentEntry]],
    runtime: RuntimeConfig,
    parameterization_check: ParameterizationCheckConfig,
    recipe_position: int | None,
    trials: Sequence[Trial],
    history_version: int,
    ask_count: int,
    component_states: dict[str, JsonValue],
    reproducibility: ReproducibilityMetadata,
) -> Snapshot:
    """Assembles the document that stores a study (specification 5.11; ADR-0014 decision 1).

    Every part is taken as the study holds it, and nothing is computed from anywhere else, so
    what is written is what the study is: the configuration of the goal, the policy, each
    analysis and each stopping criterion is written resolved, with every default and every
    nested component (`toResolvedConfig`), and is never asked of a recipe or of the goal's
    defaults again; the trials are all of them, in every state; the two counters are the ones
    that cannot be derived from the trials; the reproducibility record is the one that was
    captured when the study was built. The manifest is derived here, from the problem and from
    the configurations, and lists each registered component in use once, with its plugin when
    one provided it (`buildManifest`).

    Building the document does not write it: the repository does that, and the document is
    checked as it is built (`Snapshot`), so a number that JSON cannot hold is refused here and
    not found in a file.

    Args:
        name: The name the caller gave the study, or `None`.
        problem: The problem of the study.
        goal: The goal of the study.
        policy: The resolved policy: its entry and its validated configuration.
        analyses: The resolved analyses of the study, in order.
        stopping: The resolved stopping criteria of the study, in order.
        runtime: The runtime settings of the study.
        parameterization_check: The tolerances of the study's parameterization check.
        recipe_position: The position of the recipe that produced the policy, or `None` when
            the caller gave the policy.
        trials: Every trial of the study, in every state, in order of id.
        history_version: The version of the history.
        ask_count: The number of asks made so far.
        component_states: The state that each component exports, by component path.
        reproducibility: Where the study came from: its seed, versions and creation time.

    Returns:
        The snapshot, in the current format version.

    Raises:
        ValidationError: if what the study holds is not a valid document: a state or a
            configuration holds a number that JSON cannot write, or the counters do not fit
            the trials. A study built by the library does not hold such a thing, so this
            points at a component that exported one.
        RegistryError: if a component of the study is not in the registry of its kind, which
            only happens when the kind table was changed after the study was built.
    """
    return Snapshot(
        format_version=CURRENT_FORMAT_VERSION,
        name=name,
        problem=problem,
        goal=toResolvedConfig(goal.config),
        policy=toResolvedConfig(policy.config),
        analyses=tuple(toResolvedConfig(item.config) for item in analyses),
        stopping=tuple(toResolvedConfig(item.config) for item in stopping),
        runtime=runtime,
        parameterization_check=parameterization_check,
        recipe_position=recipe_position,
        trials=tuple(trials),
        history_version=history_version,
        ask_count=ask_count,
        component_states=component_states,
        reproducibility=reproducibility,
        manifest=buildManifest(
            problem,
            [
                (goalRegistry().kind, goal.config),
                (policyRegistry().kind, policy.config),
                *((analysisRegistry().kind, item.config) for item in analyses),
                *((stoppingRegistry().kind, item.config) for item in stopping),
            ],
        ),
    )
