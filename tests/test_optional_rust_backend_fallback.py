from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
patcher = (ROOT / "backend-patch-source" / "patcher" / "patcher.go").read_text(encoding="utf-8")
install = (ROOT / "application" / "scripts" / "install.ps1").read_text(encoding="utf-8")

assert "B93_OPTIONAL_RUST_DETECTOR_V2009" in patcher
assert "except (ImportError, OSError)" in patcher
assert "Use the default detector" in patcher
assert "patchOptionalRustDetector" in patcher
assert "get_detector(Detector.default)" in install
assert "Switching this installation to the compatible default detector" in install
print("optional Rust detector isolation and default-detector preflight: PASS")
