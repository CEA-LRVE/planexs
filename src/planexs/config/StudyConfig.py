"""The configuration of a whole study, as a file or a mapping holds it."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

# The `analyses`, `goals`, `policies` and `stopping` imports below are for their effect: the
# `analysis`, `goal`, `policy` and `stopping` kinds are defined, and their components
# registered, by importing their packages, and a `ComponentOf` field looks its component up in
# the registry of its kind each time it validates a value (specification 5.12). Without them, a
# process that imports only this module would fail to read a goal by name.
from planexs.analyses import analysisRegistry  # noqa: F401
from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ComponentOf import ComponentOf
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.Problem import Problem
from planexs.goals import goalRegistry  # noqa: F401
from planexs.policies import policyRegistry  # noqa: F401
from planexs.stopping import stoppingRegistry  # noqa: F401


class StudyConfig(BaseModel):
    """What it takes to build a study, written as data (specification 5.12, FR18, FR26).

    A study configuration holds the parts that make a study and nothing else: its `name` if
    the caller gave it one, the `problem`, the `goal`, optionally the `policy`, the `seed`, the
    `runtime` settings, the tolerances of the parameterization check, the `analyses` that the
    study runs when it is given none and the `stopping` criteria that it evaluates. It is
    read from a Python mapping, from JSON or from YAML with the same meaning (`readConfig`
    gives the mapping, `validateConfig` reads it), and `Study.fromConfig` builds the study it
    describes. `Study.toConfig` writes the same
    shape back, with every default written out (specification 3.4), so a configuration that
    was written by a person and one that a study wrote are the same kind of document::

        problem:
          search_space:
            parameters:
              - {type: range, name: temperature, bounds: [20.0, 80.0]}
          outcomes:
            - {name: yield, type: continuous}
        goal:
          type: optimize_v1
          outcomes: {yield: maximize}
        seed: 7

    The goal and the policy are components: each is selected by its registered `type`, and
    its own fields and the components nested in it are validated against their schemas, to any
    depth, with the full path of a mistake (`policy.surrogate.kernel.nu`). So is each analysis
    and each stopping criterion, which are lists of components (`stopping[1].n_trials`). The
    problem is validated as the domain validates it, with its parameters, constraints and
    outcomes read through their registered types. An unknown field is an error, so a
    misspelled setting is never ignored.

    **What is not here.** The history of the trials is not configuration: a study built from
    a configuration is empty, and the data is attached or told afterwards (the snapshot of
    specification 5.11 holds the history), and so are the counters and the state of the
    components, which a snapshot stores and a configuration does not.

    Attributes:
        name: The name the caller gave the study, or `None` when it has none. A name is a
            label for the people who keep several studies: nothing in a study depends on it.
        problem: What can be varied and what is measured.
        goal: The configuration of the goal: what the study is for. A registered goal
            selected by its `type`. It has no default, because which goal suits a study is the
            caller's question and no default could be right (specification 3.3).
        policy: The configuration of the policy, selected by its `type`, or `None` for the
            first compatible recipe of the goal (specification 5.9). `Study.toConfig` always
            writes the policy that runs, so a study never depends on the recipes of a later
            release.
        seed: The study seed, a non-negative integer of any size, or `None` to draw one from
            the operating system when the study is built. `Study.toConfig` always writes the
            seed that the study uses, so a configuration that was written from a study
            rebuilds the same random streams.
        runtime: The precision, the device and the determinism of the study.
        parameterization_check: The tolerances with which the study checks that a
            parameterization is legal for the problem.
        analyses: The analyses that `Study.analyze` runs when it is given none, each a
            registered analysis selected by its `type`, or `None` for the default analyses of
            the goal. `Study.toConfig` always writes the list that the study runs.
        stopping: The stopping criteria that `Study.shouldStop` evaluates, each a registered
            criterion selected by its `type`. Empty when none is configured.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str | None = Field(
        default=None,
        strict=True,
        description=(
            "The name of the study, a label for the people who keep several studies, or null "
            "when it has none. It is stored in the snapshot and changes nothing about how the "
            "study behaves. The default is null: a name that the caller did not choose would "
            "mean nothing, so none is made up (ADR-0014). A name that is given must say "
            "something: it is not blank."
        ),
    )
    problem: Problem = Field(
        description=(
            "What can be varied and what is measured: the search space (its parameters and "
            "the constraints on them) and the outcomes. It has no default: it is what the "
            "study is about."
        ),
    )
    goal: Annotated[ComponentConfig, ComponentOf("goal")] = Field(
        description=(
            "What the study is for: the configuration of a registered goal, selected by its "
            "'type' (for example 'optimize_v1'). It has no default, because which goal suits "
            "a study depends on what the caller wants to know or decide."
        ),
    )
    policy: Annotated[ComponentConfig, ComponentOf("policy")] | None = Field(
        default=None,
        description=(
            "Which parameterizations to evaluate next: the configuration of a registered "
            "policy, selected by its 'type' (for example 'composed_v1'), with the components "
            "nested in it. The default is null, which means the first recipe of the goal "
            "whose components are compatible with the problem, so that a caller who states "
            "only the problem and the goal gets a working policy (specification 5.9)."
        ),
    )
    seed: int | None = Field(
        default=None,
        strict=True,
        ge=0,
        description=(
            "The study seed from which every random stream is derived, a non-negative integer "
            "of any size (a count, with no unit). The default is null, which draws a seed "
            "from the operating system when the study is built, so that two studies differ "
            "unless the caller fixes the seed to reproduce one."
        ),
    )
    runtime: RuntimeConfig = Field(
        default_factory=RuntimeConfig,
        description=(
            "The precision, the device and the determinism that every component of the study "
            "shares. The default is the default of RuntimeConfig: written once, in that "
            "schema."
        ),
    )
    parameterization_check: ParameterizationCheckConfig = Field(
        default_factory=ParameterizationCheckConfig,
        description=(
            "The tolerances of the check that a parameterization is legal for the problem. "
            "The default is the default of ParameterizationCheckConfig: written once, in that "
            "schema."
        ),
    )
    analyses: list[Annotated[ComponentConfig, ComponentOf("analysis")]] | None = Field(
        default=None,
        description=(
            "The analyses that the study runs when it is asked to analyze with no argument: "
            "a list of configurations of registered analyses, each selected by its 'type' "
            "(for example 'best_observed_v1'), with the components nested in it. The default "
            "is null, which means the default analyses of the goal, the ones that answer it, "
            "so that a caller who states only the problem and the goal gets an answer. An "
            "empty list is a study that runs none. Whether an analysis can run on the study's "
            "components is checked when it runs, not when the study is built, because the "
            "model that an analysis reads can be chosen at the call (specification 5.10)."
        ),
    )
    stopping: list[Annotated[ComponentConfig, ComponentOf("stopping")]] = Field(
        default_factory=list,
        description=(
            "The stopping criteria that the study evaluates when it is asked whether it can "
            "stop: a list of configurations of registered criteria, each selected by its "
            "'type' (for example 'max_trials_v1'). The study can stop as soon as one of them "
            "says so. The default is an empty list: a study that is configured with no "
            "criterion never says that it can stop, because only the caller knows what "
            "budget or what resolution is enough (specification 5.10, FR28)."
        ),
    )
