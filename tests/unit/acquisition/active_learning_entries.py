"""The seven active-learning acquisitions that the engine provides, as the tests see them.

One row for each registered entry: its name, its builder and configuration classes, the class
of the engine that it builds, the defaults of its settings, the settings that make it quick to
build and to call on the toy model, and what it declares. The tests of the entries are
parametrized over these rows, so that each entry is tested the same way and none is left out;
what is particular to one entry is tested apart. Kept in a module of its own, and not in
`conftest.py`, so that the test files can import what is not a fixture.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from botorch.acquisition.bayesian_active_learning import qBayesianActiveLearningByDisagreement
from botorch_community.acquisition.bayesian_active_learning import (
    qBayesianQueryByComittee,
    qBayesianVarianceReduction,
    qConditionalHyperparameterInformationGain,
    qExpectedPredictiveInformationGain,
    qHyperparameterInformedPredictiveExploration,
    qStatisticalDistanceActiveLearning,
)

from planexs.acquisition.BaldBuilder import BaldBuilder
from planexs.acquisition.BaldConfig import BaldConfig
from planexs.acquisition.BayesianQueryByCommitteeBuilder import BayesianQueryByCommitteeBuilder
from planexs.acquisition.BayesianQueryByCommitteeConfig import BayesianQueryByCommitteeConfig
from planexs.acquisition.BayesianVarianceReductionBuilder import (
    BayesianVarianceReductionBuilder,
)
from planexs.acquisition.BayesianVarianceReductionConfig import BayesianVarianceReductionConfig
from planexs.acquisition.ConditionalHyperparameterInformationGainBuilder import (
    ConditionalHyperparameterInformationGainBuilder,
)
from planexs.acquisition.ConditionalHyperparameterInformationGainConfig import (
    ConditionalHyperparameterInformationGainConfig,
)
from planexs.acquisition.ExpectedPredictiveInformationGainBuilder import (
    ExpectedPredictiveInformationGainBuilder,
)
from planexs.acquisition.ExpectedPredictiveInformationGainConfig import (
    ExpectedPredictiveInformationGainConfig,
)
from planexs.acquisition.HyperparameterInformedPredictiveExplorationBuilder import (
    HyperparameterInformedPredictiveExplorationBuilder,
)
from planexs.acquisition.HyperparameterInformedPredictiveExplorationConfig import (
    HyperparameterInformedPredictiveExplorationConfig,
)
from planexs.acquisition.StatisticalDistanceActiveLearningBuilder import (
    StatisticalDistanceActiveLearningBuilder,
)
from planexs.acquisition.StatisticalDistanceActiveLearningConfig import (
    StatisticalDistanceActiveLearningConfig,
)

#: What every one of the seven needs: a mixture posterior and an explore goal.
NEEDS = frozenset({"posterior:gaussian_mixture", "goal:explore"})

#: What an entry that scores a batch and takes the pending points declares.
BATCHES = frozenset({"pending:supported", "acquisition:differentiable"})


@dataclass(frozen=True)
class Entry:
    """One registered active-learning acquisition.

    Attributes:
        name: The registered name.
        builder: The builder class.
        config: The configuration class.
        engine: The class of the engine that the builder builds.
        defaults: The settings with their default values: what `config()` holds.
        quick: Settings that keep the build and the call short on the toy model.
        supports: The tags that the entry declares as supported.
        scores_batches: Whether a batch of two points has a score that is not rounding noise.
        draws_test_points: Whether the entry scores over a test set that the builder draws.
        samples: Whether the entry has a Monte Carlo sampler that the builder seeds.
    """

    name: str
    builder: type[Any]
    config: type[Any]
    engine: type[Any]
    defaults: dict[str, Any] = field(default_factory=dict)
    quick: dict[str, Any] = field(default_factory=dict)
    supports: frozenset[str] = BATCHES
    scores_batches: bool = True
    draws_test_points: bool = False
    samples: bool = False


ENTRIES: tuple[Entry, ...] = (
    Entry(
        "bald_v1",
        BaldBuilder,
        BaldConfig,
        qBayesianActiveLearningByDisagreement,
        defaults={"n_samples": 512},
        quick={"n_samples": 16},
        samples=True,
    ),
    Entry(
        "bayesian_variance_reduction_v1",
        BayesianVarianceReductionBuilder,
        BayesianVarianceReductionConfig,
        qBayesianVarianceReduction,
    ),
    Entry(
        "bayesian_query_by_committee_v1",
        BayesianQueryByCommitteeBuilder,
        BayesianQueryByCommitteeConfig,
        qBayesianQueryByComittee,
        supports=frozenset({"acquisition:differentiable"}),
        scores_batches=False,
    ),
    Entry(
        "statistical_distance_active_learning_v1",
        StatisticalDistanceActiveLearningBuilder,
        StatisticalDistanceActiveLearningConfig,
        qStatisticalDistanceActiveLearning,
        defaults={"distance_metric": "hellinger"},
    ),
    Entry(
        "expected_predictive_information_gain_v1",
        ExpectedPredictiveInformationGainBuilder,
        ExpectedPredictiveInformationGainConfig,
        qExpectedPredictiveInformationGain,
        defaults={"n_points": 512},
        quick={"n_points": 8},
        draws_test_points=True,
    ),
    Entry(
        "conditional_hyperparameter_information_gain_v1",
        ConditionalHyperparameterInformationGainBuilder,
        ConditionalHyperparameterInformationGainConfig,
        qConditionalHyperparameterInformationGain,
        defaults={"n_points": 512, "n_samples": 128},
        quick={"n_points": 8, "n_samples": 8},
        draws_test_points=True,
        samples=True,
    ),
    Entry(
        "hyperparameter_informed_predictive_exploration_v1",
        HyperparameterInformedPredictiveExplorationBuilder,
        HyperparameterInformedPredictiveExplorationConfig,
        qHyperparameterInformedPredictiveExploration,
        defaults={"n_points": 512, "n_samples": 128, "beta_tuning_samples": 32},
        quick={"n_points": 8, "n_samples": 8, "beta_tuning_samples": 4},
        draws_test_points=True,
        samples=True,
    ),
)

#: The names, for the ids of a parametrized test.
NAMES: tuple[str, ...] = tuple(entry.name for entry in ENTRIES)
