"""Writes what the compatibility check looks at as a readable report."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from planexs.core.KindTable import KindTable
from planexs.core.Participant import Participant


def capabilityReport(
    participants: Iterable[Participant], kinds: KindTable | None = None
) -> dict[str, Any]:
    """Reports the capability tags of the participants of a study: who declares what, and for
    each tag that is needed, who needs it and who supports it (specification 5.12, FR25, FR26).

    It reads what `checkCompatibility` reads, in the same way, and it never judges: where the
    check raises on the first unmet need, the report says which needs are met and by whom, and
    lists the unmet ones in `unmet`, so a reader can see how a study's components fit together
    without breaking it. For a study that was built the list is empty, because building it ran
    the check. The report is plain JSON-compatible data (dictionaries, lists, strings), so it
    can be printed, written with `dumpConfig` or compared in a test.

    The result has three keys:

    - `participants`: one entry for each participant, in the order given, with its `label` and
      the sorted lists of the tags it `needs` and `supports`;
    - `needs`: one entry for each tag that some participant needs, sorted by tag, with the
      `tag`, its vocabulary `description`, `needed_by` (the labels of the participants that
      need it) and `supported_by` (the labels of those that support it, in the order given);
    - `unmet`: the sorted tags of `needs` whose `supported_by` is empty.

    Args:
        participants: The problem, the goal and the components of the policy, each seen through
            `Participant`. Each one's `needs` and `supports` are read once.
        kinds: The kind table whose vocabulary describes the tags. Defaults to the
            process-wide table, `KindTable.default()`.

    Returns:
        The report, a new dictionary.

    Raises:
        RegistryError: if a participant declares a tag that is malformed or not in the
            vocabulary, as `checkCompatibility` does. The first one is reported, taking the
            participants in the order given, `needs` before `supports`, and tags in sorted
            order.
    """
    vocabulary = (kinds if kinds is not None else KindTable.default()).vocabulary

    declared: list[dict[str, Any]] = []
    needed_by: dict[str, list[str]] = {}
    supported_by: dict[str, list[str]] = {}
    for participant in participants:
        label = participant.label
        needs = sorted(set(participant.needs), key=str)
        supports = sorted(set(participant.supports), key=str)
        for field_name, tags in (("needs", needs), ("supports", supports)):
            for tag in tags:
                vocabulary.check(tag, component=label, field_path=field_name)
        declared.append({"label": label, "needs": needs, "supports": supports})
        for tag in needs:
            needed_by.setdefault(tag, []).append(label)
        for tag in supports:
            supported_by.setdefault(tag, []).append(label)

    rows = [
        {
            "tag": tag,
            "description": vocabulary.describe(tag),
            "needed_by": needed_by[tag],
            "supported_by": supported_by.get(tag, []),
        }
        for tag in sorted(needed_by)
    ]
    return {
        "participants": declared,
        "needs": rows,
        "unmet": [row["tag"] for row in rows if not row["supported_by"]],
    }
