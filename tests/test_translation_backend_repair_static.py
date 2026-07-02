from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "application"

translator = (APP / "b93torii" / "translator.py").read_text(encoding="utf-8")
guard = (APP / "b93torii" / "backend_guard.py").read_text(encoding="utf-8")
install = (APP / "scripts" / "install.ps1").read_text(encoding="utf-8")
setup = (ROOT / "setup-source" / "main.go").read_text(encoding="utf-8")
main = (APP / "main.py").read_text(encoding="utf-8")

assert "ensure_backend_compatibility(backend)" in translator
assert "B93_OPTIONAL_RUST_DETECTOR_STABLE_V2010" in guard
assert "B93_OPTIONAL_DENSECRF_STABLE_V2010" in guard
assert "import manga_translator" in install
assert "get_detector(Detector.default)" in install
assert "backend-v1.0.10.10-stable" in install
assert "previous Torii Kado application will be restored" in install
assert "backupPayloadTargets" in setup and "restorePayloadTargets" in setup
assert "Application updated; dependency maintenance reported a warning" not in setup
assert "app-icon.ico" in main and "SendMessageW" in main
print("translation backend repair, transactional update and native taskbar icon checks: PASS")
