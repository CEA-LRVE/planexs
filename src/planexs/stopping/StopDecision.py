"""What a stopping criterion answers: continue or stop, and why."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StopDecision(BaseModel):
    """The answer of a stopping criterion: whether the study can stop, and the reason
    (specification 5.10, 6; FR28).

    A decision is a value, not an action. The study reports it and never stops the caller's
    loop by itself: what to do with a `stop` of `True` is the caller's choice. It says what it
    describes, as the result of an analysis does: the registered name of the criterion that
    made it (`criterion`) and the version of the study's history that it was made on
    (`history_version`), so a reader who keeps a decision can tell where it came from and
    whether the study has changed since.

    **Both answers have a reason.** A decision to continue says why as well (for example how
    far the study is from its limit), because a caller who asks "should I stop?" and gets
    `False` with nothing to read cannot tell a criterion that is far from firing from one that
    does not apply.

    A decision is built with keywords, `StopDecision(criterion="max_trials_v1",
    history_version=3, stop=False, reason="...")`. It is immutable and compared by value, and
    `model_dump(mode="json")` gives plain JSON-compatible data.

    Attributes:
        criterion: The registered name of the stopping criterion that made the decision.
        history_version: The version of the study's history that the decision was made on: the
            `history_version` of the state the criterion was given. A non-negative integer.
        stop: `True` when the criterion says the study can stop, `False` when it says to
            continue.
        reason: What the answer rests on, a sentence with the numbers in it. Never empty.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    criterion: str = Field(
        strict=True,
        min_length=1,
        description=(
            "The registered name of the stopping criterion that made this decision, for "
            "example 'max_trials_v1'. It is what tells a reader of a stored decision which "
            "criterion it belongs to, when a study evaluates several."
        ),
    )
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
            "True when the criterion says that the study can stop, False when it says to "
            "continue. It is advice: the study never stops the caller's loop by itself."
        ),
    )
    reason: str = Field(
        strict=True,
        description=(
            "What the answer rests on, in a sentence that has the numbers in it (how many "
            "trials, against what limit). It is given for 'continue' as well as for 'stop'. "
            "It is never empty or blank."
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
