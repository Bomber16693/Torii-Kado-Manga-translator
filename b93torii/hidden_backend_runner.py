from __future__ import annotations

"""Run a Python module while forcing all Windows descendants to stay hidden.

The manga processing backend can call console-subsystem helper programs while it
loads OCR, CUDA and image-processing components. A GUI parent such as pythonw.exe
may cause those helpers to briefly create a terminal. This runner executes under
python.exe with CREATE_NO_WINDOW and applies the same policy to every subprocess
created by the backend or its dependencies.
"""

import os
import runpy
import subprocess
import sys
from typing import Any


_ORIGINAL_POPEN_INIT = subprocess.Popen.__init__


def _hidden_popen_init(self: subprocess.Popen[Any], *args: Any, **kwargs: Any) -> None:
    if os.name == "nt":
        flags = int(kwargs.get("creationflags", 0))
        # CREATE_NEW_CONSOLE would override the hidden-window policy and is the
        # usual cause of a one-frame terminal flash. Descendant helpers inherit
        # the backend worker's invisible console instead.
        flags &= ~int(getattr(subprocess, "CREATE_NEW_CONSOLE", 0x00000010))
        kwargs["creationflags"] = flags | int(
            getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        )
        startupinfo = kwargs.get("startupinfo")
        startupinfo_type = getattr(subprocess, "STARTUPINFO", None)
        if startupinfo is None and startupinfo_type is not None:
            startupinfo = startupinfo_type()
        if startupinfo is not None:
            startupinfo.dwFlags |= int(getattr(subprocess, "STARTF_USESHOWWINDOW", 0x00000001))
            startupinfo.wShowWindow = int(getattr(subprocess, "SW_HIDE", 0))
            kwargs["startupinfo"] = startupinfo
    _ORIGINAL_POPEN_INIT(self, *args, **kwargs)


def _install_hidden_process_policy() -> None:
    if os.name != "nt":
        return
    subprocess.Popen.__init__ = _hidden_popen_init  # type: ignore[method-assign]

    # Some dependencies still use os.system. Route it through the patched Popen
    # implementation so command-shell helpers are hidden too.
    def hidden_system(command: str) -> int:
        return subprocess.call(command, shell=True)

    os.system = hidden_system  # type: ignore[assignment]


def main() -> int:
    if len(sys.argv) < 2:
        print("Torii Kado hidden backend runner: target module missing", file=sys.stderr)
        return 2
    module_name = sys.argv[1]
    module_args = sys.argv[2:]
    _install_hidden_process_policy()
    sys.argv = [module_name, *module_args]
    runpy.run_module(module_name, run_name="__main__", alter_sys=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
