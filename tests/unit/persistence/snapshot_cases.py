"""Snapshots built by hand, field by field, for the tests of the persistence layer.

`fullSnapshot` is a snapshot with every field written, as the study will build one (roadmap
tasks P8-02 and P8-03). It lives here so that the tests of the document (`test_snapshot`) and
those of the repositories that store it share one definition.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from planexs import Categorical, Integer, LinearConstraint, Real, SearchSpace
from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.Observation import Observation
from planexs.domain.Outcome import Outcome
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.domain.Problem import Problem
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState
from planexs.persistence.ManifestEntry import ManifestEntry
from planexs.persistence.PluginOrigin import PluginOrigin
from planexs.persistence.ReproducibilityMetadata import ReproducibilityMetadata
from planexs.persistence.Snapshot import Snapshot

#: 128 bits, what the operating system gives when the caller gives no seed.
ENTROPY = 2**127 + 987654321


def problem() -> Problem:
    """A problem with a conditional parameter, a constraint and two kinds of outcome."""
    return Problem(
        search_space=SearchSpace(
            [
                Real("temperature", 20.0, 80.0),
                Real("rate", 1e-3, 1.0, scaling="log"),
                Integer("cycles", 1, 10),
                Categorical(
                    "model", ["linear", "tree"], dependent_parameters={"tree": ["cycles"]}
                ),
            ],
            [
                LinearConstraint(
                    {"temperature": 1.0, "cycles": 5.0}, bound=100.0, comparator="<="
                )
            ],
        ),
        outcomes=[
            Outcome(name="yield", type="continuous", description="Mass fraction."),
            Outcome(name="phase", type="binary"),
        ],
    )


def trials() -> tuple[Trial, ...]:
    """Five trials, one in each state and two completed: the shape of a study in progress."""
    parameters = {"temperature": 50.0, "rate": 0.1, "cycles": 5, "model": "linear"}
    observation = Observation(values={"yield": 0.75, "phase": 1.0}, noise_std={"yield": 0.05})
    return (
        Trial(
            id=0,
            parameters=parameters,
            state=TrialState.completed,
            observation=observation,
            metadata={"operator": "ada", "tags": ["a", {"b": [1, 2]}]},
        ),
        Trial(
            id=1,
            parameters={**parameters, "temperature": 60.0},
            state=TrialState.completed,
            observation=Observation(values={"yield": 0.8, "phase": 0.0}),
        ),
        Trial(
            id=2,
            parameters={**parameters, "temperature": 70.0},
            state=TrialState.failed,
            reason="the furnace tripped",
        ),
        Trial(
            id=3, parameters={**parameters, "temperature": 40.0}, state=TrialState.abandoned
        ),
        Trial(id=4, parameters={**parameters, "temperature": 30.0}),
    )


def fullSnapshot(**changes: Any) -> Snapshot:
    """A snapshot with every field written, built by hand, with `changes` applied."""
    fields: dict[str, Any] = {
        "format_version": 1,
        "name": "reactor study",
        "problem": problem(),
        "goal": {
            "type": "optimize",
            "objectives": [{"outcome": "yield", "direction": "maximize", "weight": 1.0}],
        },
        "policy": {
            "type": "composed",
            "design": {"type": "sobol", "size": 8, "scramble": True},
            "surrogate": {"type": "single_task_gp_v1", "noise": {"floor": 1e-6}},
            "acquisition": {"type": "log_expected_improvement", "mc_samples": None},
        },
        "analyses": [
            {"type": "loo_cross_validation", "folds": 5},
            {"type": "feature_importance", "method": "length_scale"},
        ],
        "stopping": [{"type": "max_trials", "limit": 30}],
        "runtime": RuntimeConfig(
            dtype="float32", device="cuda:0", deterministic_algorithms=True
        ),
        "parameterization_check": ParameterizationCheckConfig(
            grid_tolerance=1e-8, constraint_tolerance=1e-5
        ),
        "recipe_position": 2,
        "trials": trials(),
        "history_version": 8,
        "ask_count": 6,
        "component_states": {
            "policy": {"cursor": 3, "points": [[0.1, 0.2], [0.3, 0.4]]},
            "policy.surrogate": None,
            "policy.design": "exhausted",
        },
        "reproducibility": ReproducibilityMetadata(
            seed_entropy=ENTROPY,
            random_seed=None,
            library_versions={
                "planexs": "0.2.0",
                "torch": "2.6.0",
                "botorch": "not installed",
            },
            planexs_version="0.2.0",
            created_at=datetime(2026, 12, 6, 17, 47, 3, 500000, tzinfo=UTC),
        ),
        "manifest": [
            ManifestEntry(kind="parameter", name="range", plugin=None),
            ManifestEntry(kind="surrogate", name="single_task_gp_v1", plugin=None),
            ManifestEntry(
                kind="acquisition",
                name="thompson_batch",
                plugin=PluginOrigin(distribution="planexs-extras", version="1.4.0"),
            ),
            ManifestEntry(
                kind="outcome_kind",
                name="count_v2",
                plugin=PluginOrigin(distribution=None, version=None),
            ),
        ],
    }
    fields.update(changes)
    return Snapshot(**fields)


#: The components that `problem()` uses, which every process that has imported the domain has
#: registered: the manifest that a snapshot of that problem can be loaded with anywhere.
LOADABLE_MANIFEST = (
    ManifestEntry(kind="constraint", name="linear", plugin=None),
    ManifestEntry(kind="outcome_kind", name="binary", plugin=None),
    ManifestEntry(kind="outcome_kind", name="continuous", plugin=None),
    ManifestEntry(kind="parameter", name="choice", plugin=None),
    ManifestEntry(kind="parameter", name="range", plugin=None),
)


def loadableSnapshot(**changes: Any) -> Snapshot:
    """`fullSnapshot` with a manifest that a process can load: components of the domain only.

    The manifest of `fullSnapshot` names components that no registry of a test holds (the
    acquisition of a plugin, an outcome kind of a made-up version), as the model tests need
    it to, and loading checks the manifest against the registries. A test that saves a
    snapshot and loads it back uses this one.
    """
    return fullSnapshot(**{"manifest": list(LOADABLE_MANIFEST), **changes})


def canonicalSnapshot() -> Snapshot:
    """The loadable snapshot as validation builds it: its document read back.

    `Real`, `Integer` and `Categorical` are conveniences that build a `Range` or a `Choice`
    of their own class, and a document is read back into the `Range` and the `Choice` that the
    registry builds. A model of one class is not equal to a model of the other, so a snapshot
    that went through a document is `==` to this one and not to `loadableSnapshot()`, whose
    document is the same.
    """
    return Snapshot.model_validate_json(loadableSnapshot().model_dump_json())
