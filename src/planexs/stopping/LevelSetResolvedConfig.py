"""The configuration schema of the `level_set_resolved_v1` stopping criterion."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ComponentOf import ComponentOf


class LevelSetResolvedConfig(ComponentConfig):
    """The configuration of the `level_set_resolved_v1` stopping criterion: stop when the level
    set is resolved, that is, when the share of candidates that the model cannot place on one
    side of the level has fallen below a threshold (specification 5.10, FR20, FR28).

    It is the stored form of the criterion (what a configuration file says, as in
    `stopping: [{type: level_set_resolved_v1, uncertain_fraction_threshold: 0.02}]`), and
    `LevelSetResolved.fromConfig` builds the criterion from it (specification 5.12). The level,
    the outcome and the kind of outcome are read from the goal. How the candidates are drawn,
    how wide the band is and what counts as uncertain are the settings of the estimate, which
    is a component of its own (`estimate`), so that the criterion judges the level set by the
    very rule that the study reports it by and no setting is written twice.

    Attributes:
        type: The registered name, always `"level_set_resolved_v1"`.
        uncertain_fraction_threshold: The share of uncertain candidates below which the level
            set counts as resolved.
        estimate: The analysis that classifies the candidates, a registered component.
        stop_on_low_data_fit: Whether a fit that the surrogate flags as low-data may end the
            study.
    """

    type: Literal["level_set_resolved_v1"] = Field(
        default="level_set_resolved_v1",
        description=(
            "The registered name of this stopping criterion, always 'level_set_resolved_v1'. "
            "It selects the 'level_set_resolved_v1' entry of the 'stopping' registry, so that "
            "a stored criterion says which one it is (specification 5.10). It is the only "
            "value the field accepts."
        ),
    )
    uncertain_fraction_threshold: float = Field(
        gt=0.0,
        le=1.0,
        strict=True,
        allow_inf_nan=False,
        description=(
            "The share of the candidates of the level-set estimate that are uncertain, as a "
            "fraction between 0 and 1 with no unit, below which the level set counts as "
            "resolved. The criterion says to stop when the fraction of uncertain candidates "
            "is strictly below this value, so a fraction exactly equal to it continues, and "
            "0.02 asks for fewer than 2 candidates in 100 to be uncertain. A candidate is "
            "uncertain when the whole band of the model around it, as wide as the estimate's "
            "'band_width', does not lie on one side of the level (the rule of the 'estimate' "
            "analysis, which this criterion does not change). For a binary outcome that band "
            "lies on the latent function of the classifier, which stays wide until many "
            "labels have been seen, so the same threshold asks for many more labels there "
            "than for a continuous outcome, and a narrower 'band_width' in 'estimate' is the "
            "usual remedy. A number above 0 and at most 1, "
            "written as a number: a boolean and a string are refused, and 0 is refused "
            "because no estimate can have a fraction below it, so the criterion would never "
            "stop. It has no default: how much of the space may stay uncertain depends on the "
            "number of parameters, on how wide the band is and on how sharp the boundary is, "
            "which no library default could know, and a threshold that nobody chose would "
            "silently end a study too early or never."
        ),
    )
    estimate: Annotated[ComponentConfig, ComponentOf("analysis")] = Field(
        default_factory=lambda: {"type": "level_set_estimate_v1"},
        validate_default=True,
        description=(
            "The analysis that classifies the candidates and gives the fraction that is "
            "uncertain: the component of the 'analysis' registry to use, written as a mapping "
            "whose 'type' is its registered name and whose other fields are that analysis's "
            "own settings (its band width, its number of candidates, its grid, its sampling). "
            "It "
            "must return a level-set estimate, and it must not need more of the study than "
            "this criterion declares (a level-set goal and a surrogate with a normal "
            "marginal): either is refused when the study is built. The default is "
            "'level_set_estimate_v1' with its own defaults, which is the estimate that "
            "`Study.analyze` runs for a level-set goal, so that the criterion stops on the "
            "level set that the study reports. To stop on a finer or a coarser reading, set "
            "its 'band_width' or its 'n_candidates' here."
        ),
    )
    stop_on_low_data_fit: bool = Field(
        default=False,
        strict=True,
        description=(
            "Whether the criterion may say to stop on a model that the surrogate itself flags "
            "as fitted on too little data, a flag. When False, the default, a low-data fit "
            "never ends the study: the criterion says to continue and says why, because the "
            "uncertainty of a model fitted on a handful of points is not to be trusted "
            "(specification 3.11) and a model that is sure of itself for lack of evidence "
            "would resolve the level set at once. What counts as low-data is the surrogate's "
            "own setting ('low_data_threshold'), not this criterion's. When True the flag is "
            "ignored and only the fraction decides. The default is False, the safe side for "
            "a criterion that ends a study."
        ),
    )
