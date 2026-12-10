"""The options of `buildSurrogate`, as a configuration schema."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from planexs.core.RuntimeConfig import RuntimeConfig
from planexs.domain.ParameterizationCheckConfig import ParameterizationCheckConfig
from planexs.encoding.EncoderConfig import EncoderConfig


class BuildSurrogateConfig(BaseModel):
    """The options that `buildSurrogate` takes (specification 3.4, 5.6, 10.8).

    Everything that a surrogate fitted with no study still has to decide, and that a study
    would otherwise have decided for it: the precision and the device of the fit, how the
    search space is encoded, how strictly the observations are checked against the problem,
    and the seed of the fit. They travel in an options object and not in defaulted arguments
    of `buildSurrogate`, so that each value is reachable, documented and stored in one place,
    and so that a later option is a new field and not a new signature.

    This class has no `type` field, is not registered in any kind and is not a
    `ComponentConfig`, like `PredictionConfig` and `EncoderConfig`. Each of its fields is
    itself a configuration of the library, so a mapping that validates as this class has the
    same meaning in Python, JSON and YAML, and an error carries the full path of the field
    (for example `runtime.dtype`).

    A configuration is frozen: build a new one to change a setting.

    Attributes:
        runtime: The precision, the device and the determinism of the fit.
        encoder: The settings of the encoder that maps the search space to the unit cube.
        parameterization_check: The tolerances with which each observed parameterization is
            checked against the problem.
        seed: The seed of the fit, or `None` to draw one from the operating system.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    runtime: RuntimeConfig = Field(
        default_factory=RuntimeConfig,
        description=(
            "The runtime settings of the fit: the numeric precision, the device and the "
            "deterministic-algorithms flag, a `RuntimeConfig`. The tensors of the fit and the "
            "surrogate that comes out of it live there. The default is the default of "
            "`RuntimeConfig` (double precision on the CPU, decision D-12), the same as for a "
            "study that is given none, so that a surrogate fitted here and one fitted by a "
            "study on the same data agree."
        ),
    )
    encoder: EncoderConfig = Field(
        default_factory=EncoderConfig,
        description=(
            "The settings of the encoder that maps the parameterizations of the search space "
            "to the unit cube the surrogate works on, an `EncoderConfig`: how a choice whose "
            "ordering is not stated is read, how many columns an ordinal parameter may take, "
            "and the tolerance of the grid. The default is the default of `EncoderConfig`, "
            "the encoding that the composed policy uses unless its configuration says "
            "otherwise."
        ),
    )
    parameterization_check: ParameterizationCheckConfig = Field(
        default_factory=ParameterizationCheckConfig,
        description=(
            "The tolerances with which each completed observation's parameterization is "
            "checked against the problem before it is fitted, a "
            "`ParameterizationCheckConfig`: how far a value of a stepped range may be from "
            "its grid and how much a constraint may be violated. The default is the default "
            "of that class, the check that `Study.attach` applies to data gathered outside "
            "a study. The data of a table is outside data too, and a row that the problem "
            "refuses is reported with its trial and not as a failure deep inside the "
            "encoder."
        ),
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        strict=True,
        description=(
            "The seed of the fit, a non-negative integer, or `None`. The fit's own random "
            "choices (the restarts of a hyperparameter fit, the inducing points of a "
            "classifier) draw from one stream derived from it, so that the same seed, data "
            "and configuration give the same surrogate in every process (specification "
            "3.7). `None`, the default, draws entropy from the operating system, as a study "
            "does when it is given no seed (specification 5.11); the entropy is logged at "
            "INFO, and passing it back as the seed rebuilds the same fit. There is no fixed "
            "default number: a hidden seed would make every unseeded fit look reproducible "
            "when it is not."
        ),
    )
