from __future__ import annotations

import importlib.util
from pathlib import Path

from b93torii.windows_process import console_python_executable, hidden_subprocess_kwargs, prepend_pythonpath


def test_pythonw_workers_use_console_python_without_showing_a_console(tmp_path: Path) -> None:
    pythonw = tmp_path / "pythonw.exe"
    python = tmp_path / "python.exe"
    pythonw.write_bytes(b"")
    python.write_bytes(b"")
    assert console_python_executable(str(pythonw), platform="nt") == str(python)
    assert console_python_executable(str(python), platform="nt") == str(python)


def test_non_windows_keeps_current_interpreter(tmp_path: Path) -> None:
    executable = tmp_path / "pythonw.exe"
    executable.write_bytes(b"")
    assert console_python_executable(str(executable), platform="posix") == str(executable)
    assert hidden_subprocess_kwargs(platform="posix") == {}


def test_pythonpath_is_prepended_without_losing_existing_entries(tmp_path: Path) -> None:
    env = {"PYTHONPATH": "existing-entry", "KEEP": "yes"}
    result = prepend_pythonpath(env, tmp_path)
    assert result["PYTHONPATH"].startswith(str(tmp_path))
    assert result["PYTHONPATH"].endswith("existing-entry")
    assert result["KEEP"] == "yes"
    assert env["PYTHONPATH"] == "existing-entry"


def test_backend_and_selection_workers_use_hidden_process_policy() -> None:
    root = Path(__file__).resolve().parents[1]
    translator = (root / "b93torii" / "translator.py").read_text(encoding="utf-8")
    selection = (root / "b93torii" / "selection_ocr.py").read_text(encoding="utf-8")
    runner = (root / "b93torii" / "hidden_backend_runner.py").read_text(encoding="utf-8")

    assert "console_python_executable()" in translator
    assert '"b93torii.hidden_backend_runner"' in translator
    assert "prepend_pythonpath(env, PACKAGE_ROOT)" in translator
    assert "**hidden_process_options" in translator
    assert "console_python_executable()" in selection
    assert "**hidden_subprocess_kwargs()" in selection
    assert "CREATE_NO_WINDOW" in runner
    assert "CREATE_NEW_CONSOLE" in runner
    assert "subprocess.Popen.__init__ = _hidden_popen_init" in runner
    assert "os.system = hidden_system" in runner


def test_hidden_runner_is_importable_without_executing_target() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "b93torii" / "hidden_backend_runner.py"
    spec = importlib.util.spec_from_file_location("torii_hidden_runner_test", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert callable(module.main)
