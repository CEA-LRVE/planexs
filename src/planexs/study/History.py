"""The history of a study: its trials, the counter of their ids and its version."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any

from pydantic import JsonValue

from planexs.core.ConfigError import ConfigError
from planexs.core.TrialStateError import TrialStateError
from planexs.domain.Observation import Observation
from planexs.domain.Trial import Trial
from planexs.domain.TrialState import TrialState


class History:
    """The trials of one study, in the order they were made (specification 5.2, 5.4;
    ADR-0012).

    The study owns one history and nothing else changes it. It is **append-only**: a trial is
    added and never removed, and the list never reorders. A trial moves through its lifecycle
    (pending to completed, failed or abandoned), and since a `Trial` is an immutable record
    that move replaces the stored record by a new one with the same `id`, in the same
    position. The record that was replaced is unchanged, so a tuple of trials that was handed
    out earlier still shows the state it was taken in, and the history is never silently
    rewritten.

    **Ids come from a counter.** The first trial has the id 0, and each later one the next
    whole number. An id is assigned when the trial is added and is never reused, so it names
    one trial for the whole life of the study. A trial that is refused, because it is not
    valid, does not use up an id.

    **The version** is a counter that grows by one at each change of a trial's state: when a
    trial is added (it appears, in the state it was given) and when one moves to another state.
    Nothing else raises it. Reading the history, asking for a trial, and a move that is refused
    all leave it as it was. Two readings with the same version therefore show the same trials
    in the same states, which is what a policy and the surrogate cache rely on
    (`StudyStateView.history_version`).

    This class does not check a parameterization against a problem or an observation against
    its outcomes, and does not tell a policy of a change: the study does those, because it
    knows the problem and the policy. It is the place where the history's rules are enforced,
    and the one place where they change.

    Attributes:
        version: The version of the history, a non-negative integer that starts at 0.
    """

    def __init__(self) -> None:
        """Creates an empty history at version 0, whose first trial will have the id 0."""
        self._trials: list[Trial] = []
        self._next_id = 0
        self._version = 0

    @classmethod
    def restore(cls, trials: Sequence[Trial], version: int) -> History:
        """Rebuilds a history from the trials and the version that a snapshot stored.

        A snapshot is the one place where a history comes from outside: the trials are
        already in the states they were saved in, so nothing is replayed and no change is
        counted. What cannot be derived from the trials is the version (it grew when a trial
        was added and again when it left the pending state, so a trial that was asked and
        then told counts twice and one that was attached counts once), and it is given. The
        history is then exactly as it was when it was saved, and goes on from there: the next
        trial has the next id and the next change the next version.

        The two things that this class relies on are checked, because a history that broke
        them would mislead everything that reads it: the ids are the numbers 0, 1, 2, ... in
        order (an id is the position of its trial), and the version is one that a history of
        these trials can have: at least the number of trials, and at most that number plus the
        number of trials that are not pending. Whether the trials fit a problem is not this
        class's to say (it knows none).

        Args:
            trials: Every trial, in every state, in order of id.
            version: The version of the history when it was saved.

        Returns:
            The new history, holding its own list of the trials.

        Raises:
            ConfigError: if the ids are not 0, 1, 2, ... in order, or the version is outside
                the range that these trials allow. The message names the field.
        """
        ids = [trial.id for trial in trials]
        for position, trial_id in enumerate(ids):
            if trial_id != position:
                raise ConfigError(
                    f"The trials of a history must have the ids 0, 1, 2, ... in order, "
                    f"because an id is the position of its trial, but the trial at position "
                    f"{position} has the id {trial_id}. The ids are {ids}.",
                    component="history",
                    field_path="trials",
                    suggestion="restore the trials of a snapshot as they were saved, in order",
                )
        settled = sum(1 for trial in trials if trial.state is not TrialState.pending)
        if isinstance(version, bool) or not (
            isinstance(version, Integral) and len(trials) <= version <= len(trials) + settled
        ):
            raise ConfigError(
                f"The version of a history of {len(trials)} trials, {settled} of them not "
                f"pending, is between {len(trials)} and {len(trials) + settled}, but it is "
                f"{version!r}: the version grows by one when a trial is added and by one when "
                "a trial leaves the pending state.",
                component="history",
                field_path="history_version",
                suggestion="restore the version that was saved with the trials",
            )
        history = cls()
        history._trials = list(trials)
        history._next_id = len(trials)
        history._version = int(version)
        return history

    @property
    def version(self) -> int:
        """The version of the history (a stored counter: cheap, snake_case)."""
        return self._version

    def __len__(self) -> int:
        """The number of trials, in every state."""
        return len(self._trials)

    def trials(self) -> tuple[Trial, ...]:
        """Every trial, in every state, in the order they were made.

        It copies the list, so it is a method and not a property (specification 10.2), and the
        copy does not follow the history: a trial added afterwards is not in it.

        Returns:
            A new tuple, empty for a new history.
        """
        return tuple(self._trials)

    def get(self, trial_id: int) -> Trial:
        """The trial with an id, in its current state.

        Args:
            trial_id: The id the history assigned. An integer of another library, such as a
                `numpy.int64` read from an array or a data frame, names the same trial.

        Returns:
            The trial.

        Raises:
            TrialStateError: if no trial has this id (including an id that is not a whole
                number).
        """
        return self._trials[self._position(trial_id)]

    def add(
        self,
        parameters: Mapping[str, Any],
        *,
        state: TrialState = TrialState.pending,
        observation: Observation | None = None,
        metadata: Mapping[str, JsonValue] | None = None,
        reason: str | None = None,
    ) -> Trial:
        """Appends a new trial with the next id and raises the version.

        Creating a trial is not a transition, so it can be created in any state: the study
        creates pending trials, and `attach` creates completed or failed ones (ADR-0012).

        Args:
            parameters: Parameter name to value. It is not checked against a problem here.
            state: The state the trial starts in: pending unless it is given another.
            observation: What the evaluation measured, required for a completed trial and not
                allowed for another.
            metadata: Free-form JSON-compatible data the caller attaches to the trial.
            reason: Why the evaluation failed, required for a failed trial and not allowed for
                another.

        Returns:
            The new trial.

        Raises:
            ValueError: if the trial is not valid (a completed trial with no observation, a
                failed one with a blank reason, a value that is not finite, ...). The history
                is left as it was: the id is not used and the version does not change.
        """
        trial = Trial(
            id=self._next_id,
            parameters=parameters,
            state=state,
            observation=observation,
            metadata={} if metadata is None else metadata,
            reason=reason,
        )
        self._trials.append(trial)
        self._next_id += 1
        self._version += 1
        return trial

    def transition(
        self,
        trial_id: int,
        target: TrialState,
        *,
        observation: Observation | None = None,
        reason: str | None = None,
    ) -> Trial:
        """Moves a trial to another state, if its lifecycle allows it, and raises the version.

        The stored record is replaced by the new one in the same position. Nothing is changed
        if the move is refused.

        Args:
            trial_id: The id of the trial.
            target: The state to move to.
            observation: What the evaluation measured, for a move to completed.
            reason: Why the evaluation failed, for a move to failed.

        Returns:
            The trial in its new state.

        Raises:
            TrialStateError: if no trial has this id, or the move is not one of the three that
                ADR-0012 allows (a trial leaves pending, and nothing else).
            ValueError: if the new trial is not valid (a failed trial with a blank reason, a
                completed one with no observation).
        """
        position = self._position(trial_id)
        moved = self._trials[position].transitionTo(
            target, observation=observation, reason=reason
        )
        self._trials[position] = moved
        self._version += 1
        return moved

    def _position(self, trial_id: int) -> int:
        """Where a trial with this id is stored.

        Ids are the numbers 0, 1, 2, ... in order and are never reused or removed, so an id is
        the position of its trial.

        Args:
            trial_id: The id to look up.

        Returns:
            The position in the list.

        Raises:
            TrialStateError: if no trial has this id.
        """
        # `Integral` holds the integers of numpy, and neither its booleans nor its arrays.
        known = (
            isinstance(trial_id, Integral)
            and not isinstance(trial_id, bool)
            and 0 <= trial_id < len(self._trials)
        )
        if not known:
            held = (
                f"its trials have the ids 0 to {len(self._trials) - 1}"
                if self._trials
                else "it has no trial yet"
            )
            raise TrialStateError(
                f"The study has no trial with the id {trial_id!r}: {held}.",
                component="history",
                field_path="id",
                suggestion="use the id of a trial of this study, as it was returned when the "
                "trial was made",
            )
        return int(trial_id)
