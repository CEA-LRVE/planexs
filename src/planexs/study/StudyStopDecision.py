"""What `Study.shouldStop` answers: whether the study can stop, and why."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from planexs.stopping.StopDecision import StopDecision

#: What the answer says when no criterion is configured: nothing can say the study may stop, so
#: it says so, and that is the reason (a decision always has one).
_NO_CRITERION = "No stopping criterion is configured, so nothing says that the study can stop."


class StudyStopDecision(BaseModel):
    """The answer of a study to "can I stop?": the combination of the decisions of its
    stopping criteria (specification 5.10, FR28).

    A decision is a value, not an action. The study reports it and never stops the caller's
    loop by itself: what to do with a `stop` of `True` is the caller's choice.

    **The rule that combines the criteria is one `stop` is enough.** A stopping criterion
    names a sufficient reason to stop (a trial budget that is used up, an improvement that has
    stopped, a level set that is resolved), so the study can stop as soon as any of them says
    so, and it continues only while every one of them says to. Nothing else combines them: no
    criterion outweighs another, and the order they were configured in does not change the
    answer, only the order of the sentences in the reason. A study with no criterion
    configured has nothing that says to stop, so it answers `stop=False`, and says why.

    **The reason names who said what.** Each sentence of it is a criterion's own reason,
    written with the registered name of the criterion in front (`max_trials_v1: ...`), so a
    caller who reads only the reason knows which criterion fired. When the study can stop, the
    reason has the sentences of the criteria that said so and of no other; when it continues,
    it has the sentence of every criterion, so that a caller can see how far each is from
    firing. `decisions` holds each criterion's own `StopDecision`, in the order the criteria
    are configured, for a caller who wants the data and not the sentences.

    Like the decision of a criterion, it says what it describes: `history_version` is the
    version of the study's history that every decision in it was made on, so a reader who
    keeps one can tell whether the study has changed since. It is built with keywords, or from
    the decisions with `combine`. It is immutable and compared by value, and
    `model_dump(mode="json")` gives plain JSON-compatible data. It is checked when it is built:
    `stop` must be the combination of the decisions, and each decision must have been made on
    the version of the history it names.

    Attributes:
        history_version: The version of the study's history that the decision was made on.
        stop: `True` when at least one criterion says that the study can stop, `False`
            otherwise, and always `False` when no criterion is configured.
        reason: What the answer rests on, in sentences with the numbers in them. Never blank.
        decisions: The decision of each configured criterion, in the order configured. Empty
            when none is configured.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    history_version: int = Field(
        ge=0,
        strict=True,
        description=(
            "The version of the study's history that the decision was made on. Two states "
            "with the same version hold the same trials in the same states, so a decision is "
            "out of date exactly when the study's version is another one."
        ),
    )
    stop: bool = Field(
        strict=True,
        description=(
            "True when at least one stopping criterion says that the study can stop, False "
            "otherwise, and always False when no criterion is configured. It is advice: the "
            "study never stops the caller's loop by itself."
        ),
    )
    reason: str = Field(
        strict=True,
        description=(
            "What the answer rests on: the reason of each criterion that says to stop, or, "
            "when none does, the reason of every criterion, each written with the registered "
            "name of the criterion in front. It is never empty or blank."
        ),
    )
    decisions: tuple[StopDecision, ...] = Field(
        description=(
            "The decision of each configured stopping criterion, in the order the criteria "
            "are configured. Empty when none is configured."
        ),
    )

    @field_validator("reason")
    @classmethod
    def _requireAReasonThatSaysSomething(cls, value: str) -> str:
        """Refuses a reason that is only white space.

        Args:
            value: The reason.

        Returns:
            The reason, as given.

        Raises:
            ValueError: if it has no character that is not white space.
        """
        if not value.strip():
            raise ValueError(
                "The reason of a decision must say something, but it is blank. Write what the "
                "answer rests on, with the numbers in it."
            )
        return value

    @model_validator(mode="after")
    def _requireTheDecisionsToAddUp(self) -> Self:
        """Checks that `stop` is the combination of the decisions, and that every decision was
        made on the version of the history that this one names.

        Returns:
            The decision itself.

        Raises:
            ValueError: if `stop` is not what the decisions give, or a decision belongs to
                another version of the history.
        """
        fired = any(decision.stop for decision in self.decisions)
        if self.stop != fired:
            raise ValueError(
                f"stop is {self.stop}, but the decisions give {fired}: the study can stop "
                "exactly when at least one criterion says so. Build the decision with "
                "`StudyStopDecision.combine`."
            )
        stale = [
            d.criterion for d in self.decisions if d.history_version != self.history_version
        ]
        if stale:
            raise ValueError(
                f"The decision is for history version {self.history_version}, but the "
                f"decisions of {stale!r} were made on another one."
            )
        return self

    @classmethod
    def combine(cls, decisions: Sequence[StopDecision], *, history_version: int) -> Self:
        """Combines the decisions of the stopping criteria into the study's one.

        The study can stop when at least one decision says `stop`. The reason joins the
        sentences of the decisions that say so, or of all of them when none does, each in the
        form `<criterion>: <reason>`, in the order given.

        Args:
            decisions: The decision of each configured criterion, in the order configured.
                Empty when none is configured.
            history_version: The version of the history that every one of them was made on.

        Returns:
            The combined decision.

        Raises:
            ValueError: if a decision was made on another version of the history (pydantic's
                `ValidationError` is one), or `history_version` is not a non-negative integer.
        """
        if not decisions:
            return cls(
                history_version=history_version,
                stop=False,
                reason=_NO_CRITERION,
                decisions=(),
            )
        fired = [decision for decision in decisions if decision.stop]
        told = fired or list(decisions)
        reason = " ".join(f"{decision.criterion}: {decision.reason}" for decision in told)
        return cls(
            history_version=history_version,
            stop=bool(fired),
            reason=reason,
            decisions=tuple(decisions),
        )
