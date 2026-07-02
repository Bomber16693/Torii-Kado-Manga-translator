from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

_root = Path(tempfile.mkdtemp(prefix="toriilocal-overlay-font-test-"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["B93_TORII_DATA_ROOT"] = str(_root / "data")
os.environ["XDG_CONFIG_HOME"] = str(_root / "config")

from PIL import Image
from PySide6.QtCore import QRect
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from b93torii.font_library import import_font
from b93torii.models import PageRecord, ProjectManifest
from b93torii.ui.editor_panel import EditorPanel


def solid_png() -> bytes:
    image = Image.new("RGB", (420, 360), (245, 245, 245))
    output = io.BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


def build_project() -> tuple[ProjectManifest, PageRecord]:
    page = PageRecord(
        index=1,
        source_name="page.png",
        source_relative="page.png",
        prepared_file="prepared/page.png",
        translated_file="translated/page.png",
        status="translated",
    )
    project = ProjectManifest(id="overlay-font", name="Overlay Font", source_folder="", pages=[page])
    for relative in (page.prepared_file, page.translated_file):
        path = project.folder / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(solid_png())
    project.save()
    return project, page


def find_test_font() -> Path:
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError("No test font is installed")


def main() -> None:
    app = QApplication.instance() or QApplication([])
    project, page = build_project()
    panel = EditorPanel(settings_provider=lambda: {"font_path": "", "original_compare_opacity": 100})
    panel.resize(1200, 820)
    panel.show()
    panel.load_page(project, page)
    app.processEvents()

    initial_base = panel.base_bytes
    assert panel.prepare_new_text_box_from_selection(QRect(80, 70, 210, 100), keep_background=True)
    QTest.keyClicks(panel.text_edit, "Live text appears now")
    QTest.qWait(260)
    app.processEvents()
    assert panel.preview_bytes and panel.preview_bytes != panel.base_bytes
    assert "Rendered size:" in panel.rendered_font_label.text() and "start typing" not in panel.rendered_font_label.text()

    QTest.qWait(1100)
    app.processEvents()
    assert len(panel.boxes) == 1
    assert panel.boxes[0].text == "Live text appears now"
    assert panel.boxes[0].box_kind == "manual_overlay"
    assert panel.base_bytes == initial_base, "overlay text must not erase or alter the artwork below it"

    imported = import_font(find_test_font())
    panel.refresh_font_choices(imported.path)
    assert panel.selected_font_path() == imported.path
    panel.text_edit.setPlainText("Custom font text")
    QTest.qWait(1100)
    app.processEvents()
    assert panel.boxes[0].font_path == imported.path
    assert panel.boxes[0].text == "Custom font text"

    panel.close()
    print("live manual overlay creation, autosave and per-box custom font selection: PASS")


if __name__ == "__main__":
    main()
