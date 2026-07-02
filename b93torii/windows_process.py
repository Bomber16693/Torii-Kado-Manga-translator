from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def console_python_executable(executable: str | None = None, *, platform: str | None = None) -> str:
    """Return python.exe for hidden worker processes when the GUI uses pythonw.exe.

    A console-subsystem Python process started with CREATE_NO_WINDOW gives its own
    child tools a hidden console to inherit. Starting those tools directly from
    pythonw.exe can make Windows create a short-lived visible terminal window.
    """

    value = str(executable or sys.executable)
    current_platform = platform or os.name
    if current_platform != "nt":
        return value
    path = Path(value)
    if path.name.casefold() != "pythonw.exe":
        return value
    candidate = path.with_name("python.exe")
    return str(candidate) if candidate.is_file() else value


def hidden_subprocess_kwargs(*, platform: str | None = None) -> dict[str, Any]:
    """Windows subprocess options that suppress console creation and flashing."""

    current_platform = platform or os.name
    if current_platform != "nt":
        return {}

    options: dict[str, Any] = {
        "creationflags": int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)),
    }
    startupinfo_type = getattr(subprocess, "STARTUPINFO", None)
    if startupinfo_type is not None:
        startupinfo = startupinfo_type()
        startupinfo.dwFlags |= int(getattr(subprocess, "STARTF_USESHOWWINDOW", 0x00000001))
        startupinfo.wShowWindow = int(getattr(subprocess, "SW_HIDE", 0))
        options["startupinfo"] = startupinfo
    return options


def prepend_pythonpath(env: dict[str, str], path: str | Path) -> dict[str, str]:
    """Return a copied environment with *path* first on PYTHONPATH."""

    result = dict(env)
    entry = str(Path(path))
    existing = str(result.get("PYTHONPATH", "")).strip()
    result["PYTHONPATH"] = entry if not existing else entry + os.pathsep + existing
    return result
