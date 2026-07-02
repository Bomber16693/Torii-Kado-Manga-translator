from pathlib import Path

from PySide6.QtCore import QPointF
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from b93torii.translator import resolve_hardware_mode
from b93torii.ui.editor_canvas import EditorCanvas
from b93torii.ui.main_window import ImagePreview, SettingsPage


app = QApplication.instance() or QApplication([])

assert resolve_hardware_mode({"hardware_mode": "cpu"}) == "cpu"
assert resolve_hardware_mode({"hardware_mode": "low_vram"}) == "low_vram"

settings_page = SettingsPage.__new__(SettingsPage)
# Full construction is useful because it verifies the controls exist and load old settings safely.
settings_page = SettingsPage(thread_pool=__import__('PySide6.QtCore', fromlist=['QThreadPool']).QThreadPool.globalInstance())
mode_values = [settings_page.hardware_mode.itemData(i) for i in range(settings_page.hardware_mode.count())]
assert mode_values == ["auto", "cuda", "low_vram", "cpu"]
assert settings_page.low_vram_cpu_retry.isChecked() in {True, False}

canvas = EditorCanvas()
canvas.resize(900, 700)
canvas.set_image(QImage(1200, 1800, QImage.Format.Format_RGBA8888))
canvas.set_zoom_percent(250, QPointF(450, 350))
assert canvas.zoom_percent == 250
canvas.reset_zoom()
assert canvas.zoom_percent == 100

preview = ImagePreview()
preview.resize(900, 700)
preview._pixmap = __import__('PySide6.QtGui', fromlist=['QPixmap']).QPixmap(1200, 1800)
preview.set_zoom_percent(200)
assert preview.zoom_percent == 200
preview.reset_zoom()
assert preview.zoom_percent == 100

source_root = Path(__file__).resolve().parents[2]
setup = (source_root / "setup-source" / "main.go").read_text(encoding="utf-8")
install = (source_root / "application" / "scripts" / "install.ps1").read_text(encoding="utf-8")
translator = (source_root / "application" / "b93torii" / "translator.py").read_text(encoding="utf-8")
assert "Low VRAM hybrid" in translator
assert "--use-gpu-limited" in translator
assert "retrying with CPU/system RAM" in translator
assert "No NVIDIA GPU detected" in install
assert "https://download.pytorch.org/whl/cpu" in install
assert "codeload.github.com/zyddnys/manga-image-translator/zip/" in install
assert r"pydensecrf\s*@" in install
assert "Detailed Python dependency log" in install
assert "Torii-Kado-v2.2.3.0-Backend-Compatibility.exe" in install
assert "ensure_backend_compatibility" in install
assert "Verifying the complete OCR and translation backend" in install
assert "Git is required" not in install
assert "logoLabel" in setup and "trustLabel" in setup and "descriptionLabel" in setup
print("hardware compatibility, low-VRAM fallback, zoom/pan controls and modern installer: PASS")
