"""Checks that every component a snapshot names is registered in this process."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from importlib.metadata import PackageNotFoundError, distribution
from typing import Any

from pydantic import ValidationError

from planexs.core.KindTable import KindTable
from planexs.core.loadPlugins import PLUGIN_ENTRY_POINT_GROUP
from planexs.core.RegistryError import RegistryError
from planexs.persistence.installedVersion import NOT_INSTALLED, installedVersion
from planexs.persistence.ManifestEntry import ManifestEntry
from planexs.persistence.PluginOrigin import PluginOrigin


def checkManifest(document: Mapping[str, Any], *, where: str) -> None:
    """Checks the manifest of a stored document against the registries of this process.

    This is the first thing loading does with a document, before it is validated as a
    `Snapshot` (specification 5.11, ADR-0014 decision 5). Validating it would build the
    problem and the configurations, and a name that no registry holds would fail there with
    the list of the names that are registered: true, and no help to a person who has not
    installed a plugin. The manifest is what remembers which package provided each component,
    so it is read first, as plain data, and every component that is missing is reported
    together, each with the plugin and the version that provided it when they are known.

    A message that says what is missing also says what to do about it, as far as it can be
    told. For a plugin: that it is not installed here, or that it is installed with an entry
    point that has not been loaded (`loadPlugins`), or without one. For a component of planexs:
    that the study was saved with another version of planexs. Nothing is imported or run to
    find that out, and nothing from the document is, either: the manifest is only read
    (specification 8).

    A manifest that is not what the format says (not a list, or an entry that is not an object
    with a kind, a name and a plugin) is not reported here. The schema reports it, with the
    path of the field, when the document is validated next, and says it better.

    Args:
        document: The stored document, as the repository read it: plain data, not validated.
        where: What the document was read from, for the message (`snapshot file 'x.json'`).

    Raises:
        RegistryError: if the manifest names a kind that is not defined or a component that is
            not registered in the process-wide kind table. The message lists all of them. When
            there is exactly one, the error's component and field path name it.
    """
    table = KindTable.default()
    missing = [
        (position, entry)
        for position, entry in _entriesOf(document)
        if entry.kind not in table or entry.name not in table.registry(entry.kind)
    ]
    if not missing:
        return

    saved = _planexsVersionOf(document)
    lines = [
        f"  - {entry.kind} {entry.name!r}"
        + ("" if entry.kind in table else f" (no kind {entry.kind!r} is defined here)")
        + f": {_originText(entry.plugin, saved)}"
        for _, entry in missing
    ]
    count = len(missing)
    subject = "a component that is" if count == 1 else f"{count} components that are"
    advice: list[str] = []
    if any(entry.plugin is not None for _, entry in missing):
        advice.append("install the plugins named above and load them with loadPlugins()")
    if any(entry.plugin is None for _, entry in missing):
        advice.append("use the version of planexs that saved the study, or a newer one")
    raise RegistryError(
        f"Cannot load {where}: the study uses {subject} not registered here.\n"
        + "\n".join(lines),
        component=(f"{missing[0][1].kind} {missing[0][1].name!r}" if count == 1 else None),
        field_path=(f"manifest[{missing[0][0]}]" if count == 1 else "manifest"),
        suggestion="; ".join(advice),
    )


def _entriesOf(document: Mapping[str, Any]) -> Iterator[tuple[int, ManifestEntry]]:
    """The entries of the manifest of a document that are well formed, with their position.

    Args:
        document: The stored document.

    Yields:
        The position in the manifest and the entry, for each entry that is a valid
        `ManifestEntry`. A manifest that is not a list, and an entry that is not valid, are
        skipped: the schema reports them.
    """
    manifest = document.get("manifest")
    if not isinstance(manifest, list):
        return
    for position, item in enumerate(manifest):
        try:
            yield position, ManifestEntry.model_validate(item)
        except ValidationError:
            continue


def _planexsVersionOf(document: Mapping[str, Any]) -> str | None:
    """The version of planexs that the document says it was created with, if it says.

    Args:
        document: The stored document.

    Returns:
        The text of `reproducibility.planexs_version`, or `None` when the document has none.
    """
    record = document.get("reproducibility")
    version = record.get("planexs_version") if isinstance(record, Mapping) else None
    return version if isinstance(version, str) and version else None


def _originText(origin: PluginOrigin | None, savedPlanexs: str | None) -> str:
    """Says where a missing component came from and what to do about it.

    Args:
        origin: The plugin that provided the component, or `None` for a component of planexs.
        savedPlanexs: The version of planexs that created the study, when the document says.

    Returns:
        A phrase for the line of the message.
    """
    if origin is None:
        text = "a component of planexs"
        installed = installedVersion("planexs")
        if savedPlanexs is not None and savedPlanexs != installed:
            text += (
                f"; the study was saved with planexs {savedPlanexs} and this is planexs "
                f"{installed}"
            )
        return text
    if origin.distribution is None:
        return "provided by a plugin that could not be identified when the study was saved"

    named = (
        origin.distribution
        if origin.version is None
        else f"{origin.distribution} {origin.version}"
    )
    provided = f"provided by the plugin {named}"
    installed = installedVersion(origin.distribution)
    if installed == NOT_INSTALLED:
        return f"{provided}, which is not installed here"
    state = f"it is installed ({installed}"
    if origin.version is not None and origin.version != installed:
        state += f", the study used {origin.version}"
    state += ")"
    entryPoints = _pluginEntryPoints(origin.distribution)
    if entryPoints:
        listed = ", ".join(repr(name) for name in entryPoints)
        return (
            f"{provided}; {state} and declares the plugin entry point {listed}: load it with "
            "loadPlugins(), and if the component is still missing, this version does not "
            "provide it"
        )
    return (
        f"{provided}; {state} but declares no plugin entry point: import the module that "
        "registers the component, or pass it to loadPlugins(modules=...)"
    )


def _pluginEntryPoints(name: str) -> list[str]:
    """The names of the plugin entry points that an installed distribution declares.

    Args:
        name: The name of an installed distribution.

    Returns:
        The names of its entry points in the plugin group, sorted. Empty if there are none or
        the distribution cannot be read.
    """
    try:
        found = distribution(name).entry_points
    except (PackageNotFoundError, ValueError):
        return []
    return sorted(point.name for point in found if point.group == PLUGIN_ENTRY_POINT_GROUP)
