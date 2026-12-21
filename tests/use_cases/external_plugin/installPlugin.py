"""Installs the plugin of use case UC-11 into a directory, as a package manager would.

The plugin is `uc11_lab_plugin`, the package next to this file. A real installation copies the
package into a `site-packages` directory and writes a `<name>-<version>.dist-info` directory
beside it that says what the distribution is: its name and version (`METADATA`), the packages
it provides (`top_level.txt`, `RECORD`) and its entry points (`entry_points.txt`). That is all
that `importlib.metadata` and `planexs.core.loadPlugins.loadPlugins` read, so writing the same
files into a temporary directory and putting the directory on `sys.path` is an installation as
far as they can tell, and it leaves nothing behind.
"""

from __future__ import annotations

import shutil
from pathlib import Path

#: The name of the distribution, as a package index would know it.
DISTRIBUTION = "uc11-lab-plugin"

#: The version that is installed.
VERSION = "1.2.0"

#: The importable package of the distribution.
PACKAGE = "uc11_lab_plugin"

#: The name of the entry point in the group `planexs.plugins`. Its value is the package, which
#: registers the components of the plugin when it is imported.
ENTRY_POINT = "lab"

#: Where the package of the plugin is, as a source tree.
SOURCE = Path(__file__).parent / PACKAGE


def installPlugin(site: Path, *, entry_point: bool = True) -> Path:
    """Copies the plugin into `site` and writes its distribution metadata beside it.

    Args:
        site: The directory to install into, which must exist. Put it on `sys.path` to import
            the plugin from it.
        entry_point: Whether the distribution declares its entry point. Without it the
            package is installed and importable, but `loadPlugins` does not find it.

    Returns:
        The `.dist-info` directory that was written.
    """
    files = sorted(
        path.relative_to(SOURCE.parent)
        for path in SOURCE.rglob("*.py")
        if "__pycache__" not in path.parts
    )
    for relative in files:
        target = site / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE.parent / relative, target)

    info = site / f"{PACKAGE}-{VERSION}.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {DISTRIBUTION}\nVersion: {VERSION}\n"
        "Summary: A kernel, an acquisition and an analysis for planexs\n",
        encoding="utf-8",
    )
    (info / "top_level.txt").write_text(f"{PACKAGE}\n", encoding="utf-8")
    (info / "INSTALLER").write_text("pip\n", encoding="utf-8")
    if entry_point:
        (info / "entry_points.txt").write_text(
            f"[planexs.plugins]\n{ENTRY_POINT} = {PACKAGE}\n", encoding="utf-8"
        )
    record = [f"{relative.as_posix()},," for relative in files]
    record += [f"{info.name}/{name},," for name in sorted(p.name for p in info.iterdir())]
    record.append(f"{info.name}/RECORD,,")
    (info / "RECORD").write_text("\n".join(record) + "\n", encoding="utf-8")
    return info
