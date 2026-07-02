from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "application"


def main() -> None:
    defaults = json.loads((APP / "default_settings.json").read_text(encoding="utf-8"))
    assert defaults["stop_ollama_on_exit"] is True

    launcher = (APP / "launcher" / "main.go").read_text(encoding="utf-8")
    assert 'command.Run()' in launcher
    assert 'taskkill.exe", "/IM", "ollama.exe"' in launcher
    assert 'stop_ollama_on_exit' in launcher
    assert 'INSTALL.bat' not in launcher

    editor = (APP / "b93torii" / "ui" / "editor_panel.py").read_text(encoding="utf-8")
    assert 'Independent columns' in editor
    assert 'workspace_geometry' in editor
    assert 'Qt.DockWidgetArea.RightDockWidgetArea, selection' in editor
    assert 'Create blank text box and type' in editor
    assert 'QTimer.singleShot(0, self._focus_new_text_editor)' in editor
    assert 'ensureWidgetVisible(self.text_edit' in editor
    assert 'manual_overlay' in editor
    assert 'Font for this box' in editor
    assert 'import_font' in editor

    settings_ui = (APP / "b93torii" / "ui" / "main_window.py").read_text(encoding="utf-8")
    assert 'Stop Ollama when Torii Kado closes' in settings_ui
    assert 'self.project_page.editor.shutdown()' in settings_ui
    assert 'exports_are_current' in settings_ui
    assert "The backend's raw rendered page is always used" in settings_ui
    assert '"output_render_mode": "raw"' in settings_ui
    assert '"box_aware_repair": False' in settings_ui
    assert 'Refresh and open' in settings_ui
    assert '_start_export_rebuild(index)' in settings_ui

    project_service = (APP / 'b93torii' / 'project_service.py').read_text(encoding='utf-8')
    assert 'page.edited_file if page.edited' in (APP / 'b93torii' / 'models.py').read_text(encoding='utf-8')
    assert 'exports_signature' in project_service
    assert 'mark_exports_dirty(project)' in project_service
    assert 'os.replace(zip_temp, zip_path)' in project_service

    setup = (ROOT / "setup-source" / "main.go").read_text(encoding="utf-8")
    assert 'Windows\\CurrentVersion\\Uninstall\\ToriiKado' in setup
    assert 'CreateWindowExW' in setup
    assert 'createNoWindow' in setup
    assert 'maxEventsPerTick' in setup
    assert 'runtime.LockOSThread()' in setup
    assert 'Format a whole batch and append it with one EDIT message' in setup
    assert 'Installation details' in setup
    assert 'B93PROGRESS:' in setup
    assert 'pbsMarquee' not in setup

    install_script = (APP / 'scripts' / 'install.ps1').read_text(encoding='utf-8')
    assert "function Write-Stage" in install_script
    assert "Write-Stage 100" in install_script

    uninstaller = (ROOT / "uninstaller-source" / "main.go").read_text(encoding="utf-8")
    assert '--worker' in uninstaller
    assert 'os.RemoveAll(root)' in uninstaller
    assert 'projects and settings' in uninstaller.lower()

    for obsolete in ("INSTALL.bat", "repair.bat", "uninstall.bat"):
        assert not (APP / obsolete).exists(), obsolete

    print("responsive installer/lifecycle, corrected-export freshness and independent-panel layout static checks: PASS")


if __name__ == "__main__":
    main()
