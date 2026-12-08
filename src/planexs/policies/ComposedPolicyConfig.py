"""The configuration schema of the `composed_v1` policy."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from planexs.core.ComponentConfig import ComponentConfig
from planexs.core.ComponentOf import ComponentOf
from planexs.encoding.EncoderConfig import EncoderConfig
from planexs.encoding.FeasibleSamplingConfig import FeasibleSamplingConfig
from planexs.policies.DuplicateRuleConfig import DuplicateRuleConfig


class ComposedPolicyConfig(ComponentConfig):
    """The configuration of the `composed_v1` policy: a design, then a surrogate with an
    acquisition and an acquisition optimizer (specification 5.9, 5.12).

    It is the stored form of the policy (what a configuration file says), and the composed
    policy is built from it (roadmap tasks P6-03 and P6-04). The policy is made of four
    components, each of a kind of its own and each selected by name like any other component
    (specification 3.3): the `design` that proposes points until a model has enough data, the
    `surrogate` that is fitted to the history, the `acquisition` that scores candidate points
    and the `acquisition_optimizer` that searches for the points that score best. Each is
    written as a mapping whose `type` is the registered name, with the component's own
    settings beside it, and is resolved to the validated configuration of that component, to
    any depth, when this schema is validated: an unknown name or a wrong setting is an error
    at the path of the field, for example `acquisition.beta`. The resolved configuration
    holds every default of every nested component (specification 3.4, 5.11), so a later
    change of a default never alters how a stored study behaves. This schema does not import
    the components that it names (the policy that is built from it does): validating it needs
    the kinds to be defined and the components to be registered, which importing their
    packages does.

    **No default component.** None of the four has a default. Which design, surrogate,
    acquisition and optimizer suit a study depends on its goal and on its problem, and that is
    what a goal's recipe knows (specification 5.7): a caller who gives no policy gets the
    recipe's configuration of this schema, and a caller who writes a policy states all four.
    A default here would be a recipe in disguise, and a hidden one (specification 3.4).

    The other settings are the policy values of the composed policy itself. `model_phase_start`
    is the switching rule (specification 5.9: "uses the design until a configured amount of
    data exists, then switches to the model-based phase"), and `duplicates` is the rule that
    keeps a suggestion from repeating an earlier trial, with the number of redraws that it
    allows. `encoder` and `sampling` are the settings of the encoding of the search space and
    of the feasible-point sampler that every component of the policy works with, held here as
    `RandomPolicyConfig` holds them: the policy builds the encoder and the constraints from
    them, since no other part of a study defines where those settings live (roadmap task
    P6-09 builds the study and may move them there).

    Both phases are implemented (roadmap tasks P6-03 and P6-04): the policy suggests from the
    design until `model_phase_start` trials are completed, and from the surrogate, the
    acquisition and the optimizer after that, falling back to the design while the surrogate
    cannot be fitted.

    Attributes:
        type: The registered name, always `"composed_v1"`.
        design: The design that proposes points before a model is fitted.
        surrogate: The surrogate that is fitted to the history in the model phase.
        acquisition: The acquisition that scores candidate points in the model phase.
        acquisition_optimizer: The optimizer that searches for the points that score best.
        model_phase_start: The number of completed trials from which the model phase begins.
            Never `None` once the configuration is validated.
        duplicates: The rule that keeps a suggestion from repeating an earlier trial.
        encoder: The settings of the encoder that lays out the search space.
        sampling: The settings of the feasible-point sampler and of the feasibility check.
    """

    type: Literal["composed_v1"] = Field(
        default="composed_v1",
        description=(
            "The registered name of this policy, always 'composed_v1'. It selects the "
            "'composed_v1' entry of the 'policy' registry, so that a stored policy says which "
            "one it is (specification 5.9). It is the only value the field accepts."
        ),
    )
    design: Annotated[ComponentConfig, ComponentOf("design")] = Field(
        description=(
            "The design that proposes points before a model is fitted: a component of the "
            "'design' registry, written as a mapping whose 'type' is the registered name of "
            "the design (for example 'sobol_v1' for a space-filling sequence, or 'random_v1' "
            "for independent uniform points) and whose other fields are that design's own "
            "settings, 'n_points' among them. It is required: how long a model-free phase is "
            "worth its cost depends on the problem and on the budget (a handful of costly "
            "experiments against hundreds of cheap trials), and only the caller, or the "
            "recipe of the goal, knows."
        ),
    )
    surrogate: Annotated[ComponentConfig, ComponentOf("surrogate")] = Field(
        description=(
            "The surrogate that is fitted to the completed trials in the model phase: a "
            "component of the 'surrogate' registry, written as a mapping whose 'type' is the "
            "registered name of the surrogate (for example 'single_task_gp_v1' for an exact "
            "Gaussian process on continuous outcomes, or 'variational_gp_classifier_v1' for a "
            "binary outcome) and whose other fields are its own settings, its kernel, its "
            "likelihood and its fitting procedure among them. It is required: it has to "
            "suit the kind of the outcomes, which the goal and the problem decide."
        ),
    )
    acquisition: Annotated[ComponentConfig, ComponentOf("acquisition")] = Field(
        description=(
            "The acquisition that scores candidate points in the model phase: a component of "
            "the 'acquisition' registry, written as a mapping whose 'type' is the registered "
            "name of the acquisition (for example 'qlog_nei_v1' for noisy expected "
            "improvement, or 'straddle_v1' for the boundary of a level set) and whose other "
            "fields are its own settings. It is required: what makes a point worth "
            "evaluating is what the goal wants, optimizing, finding a boundary or learning "
            "the outcomes, and the acquisition has to match it."
        ),
    )
    acquisition_optimizer: Annotated[ComponentConfig, ComponentOf("acquisition_optimizer")] = (
        Field(
            description=(
                "The optimizer that searches the encoded space for the points that maximize "
                "the acquisition under the constraints: a component of the "
                "'acquisition_optimizer' registry, written as a mapping whose 'type' is the "
                "registered name of the optimizer (for example 'botorch_mixed_v1' for a "
                "gradient-based search that enumerates the categorical assignments) and "
                "whose other fields are its own settings, its restarts and its fallbacks "
                "among them. It is required: it has to handle the search space (categorical "
                "parameters, equality constraints, nonlinear constraints) and the "
                "acquisition (a gradient-based search needs a differentiable one), and the "
                "compatibility check refuses a combination that cannot work (specification "
                "5.12)."
            ),
        )
    )
    model_phase_start: int = Field(
        default=None,  # type: ignore[assignment]  # filled in from the design when validated
        ge=1,
        strict=True,
        description=(
            "The number of completed trials from which the model phase begins, a count of "
            "trials. While the study holds fewer completed trials than this the policy "
            "suggests points from the design, and from this many on it fits the surrogate and "
            "optimizes the acquisition. Pending, failed and abandoned trials do not count, "
            "because they give the model no observation; data attached from outside counts, "
            "so a warm start with enough observations has no design phase. Left out, it is "
            "the 'n_points' of the design: the model-free phase lasts as long as the design "
            "says, and the number is written out in the resolved configuration, so that it "
            "does not depend on the design's schema afterwards. A design whose schema has no "
            "'n_points' needs this to be given. Lower values hand over to the model earlier, "
            "with fewer points to fit (the surrogate may need more than this to fit at all, "
            "and the policy then keeps using the design, see 'min_observations' of the "
            "surrogate); higher values keep the study exploring without a model for longer. "
            "At least 1, because a model cannot be fitted to no data."
        ),
    )
    duplicates: DuplicateRuleConfig = Field(
        default_factory=DuplicateRuleConfig,
        description=(
            "The rule that keeps a suggestion from repeating an earlier trial: which states "
            "of earlier trials a suggestion must differ from, with the schema and the "
            "defaults of 'DuplicateRuleConfig' (by default all four states, so that no "
            "parameterization is suggested twice). A suggestion is a duplicate of a trial "
            "when every value of its parameterization equals the trial's, exactly. Give "
            "'avoid_states' a shorter list to allow replicates of completed trials, which a "
            "noisy outcome wants."
        ),
    )

    encoder: EncoderConfig = Field(
        default_factory=EncoderConfig,
        description=(
            "The settings of the encoder that lays out the search space for every component "
            "of the policy, with the schema and the defaults of a study's 'encoder' settings "
            "(for example, which choices count as ordered, which decides whether a choice is "
            "one ordered column or one column per level). The policy builds the encoder from "
            "them and from the runtime settings of the study, which hold the precision and "
            "the device, and gives it to the design, and in the model phase to the "
            "surrogate, the acquisition and the optimizer, so that they all work on the same "
            "encoding."
        ),
    )
    sampling: FeasibleSamplingConfig = Field(
        default_factory=FeasibleSamplingConfig,
        description=(
            "The settings of the feasible-point sampler and of the feasibility check that "
            "the design is given, with the schema and the defaults of a study's 'sampling' "
            "settings (the rounds of candidates, the hit-and-run chain inside linear "
            "constraints, the tolerance). They matter only for a search space with "
            "constraints."
        ),
    )

    @model_validator(mode="after")
    def _fillTheModelPhaseStart(self) -> Self:
        """Writes the number of points of the design into `model_phase_start` when it was
        left out, so that the stored configuration holds the number and not a rule for
        finding it.

        The count of the design is its `n_points`, which both built-in designs require and
        which `RandomPolicyConfig` documents as part of every design schema. The design
        contract does not enforce it, so a design that has none is refused here, with the
        way to fix it, and not discovered when the policy asks for its first point.

        Returns:
            The configuration itself, with `model_phase_start` set.

        Raises:
            ValueError: naming `model_phase_start`, if it was left out and the design has no
                `n_points` that is a whole number of at least 1.
        """
        if self.model_phase_start is None:
            n_points = getattr(self.design, "n_points", None)
            if isinstance(n_points, bool) or not isinstance(n_points, int) or n_points < 1:
                raise ValueError(
                    f"model_phase_start is not set, and the design {self.design.type!r} has "
                    "no 'n_points' of at least 1 to take it from: set model_phase_start to "
                    "the number of completed trials from which the model phase begins"
                )
            self.model_phase_start = n_points
        return self
