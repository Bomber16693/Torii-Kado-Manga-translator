from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

_root = Path(tempfile.mkdtemp(prefix="toriilocal-compare-selection-test-"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["B93_TORII_DATA_ROOT"] = str(_root / "data")
os.environ["XDG_CONFIG_HOME"] = str(_root / "config")

from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QRect, Qt, QThreadPool
from PySide6.QtGui import QColor, QImage, QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from b93torii.models import PageRecord, ProjectManifest
from b93torii.ui.editor_canvas import EditorCanvas
from b93torii.ui.editor_panel import EditorPanel
from b93torii.ui.main_window import ProjectPage


def solid_png(colour: tuple[int, int, int], size: tuple[int, int] = (320, 480)) -> bytes:
    image = Image.new("RGB", size, colour)
    output = io.BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


def qimage_from_png(payload: bytes) -> QImage:
    image = QImage()
    assert image.loadFromData(payload)
    return image


def canvas_compare_case(app: QApplication) -> None:
    canvas = EditorCanvas()
    canvas.resize(320, 480)
    canvas.show()
    canvas.set_image(qimage_from_png(solid_png((220, 40, 40))))
    canvas.set_original_image(qimage_from_png(solid_png((30, 70, 220))))
    app.processEvents()

    canvas.set_original_overlay_opacity(1.0)
    canvas.set_original_overlay_visible(True)
    displayed = QImage(canvas.size(), QImage.Format.Format_RGBA8888)
    displayed.fill(QColor("black"))
    canvas.render(displayed)
    original_pixel = displayed.pixelColor(160, 240)
    assert original_pixel.blue() > 180 and original_pixel.red() < 80, original_pixel

    canvas.set_original_overlay_visible(False)
    displayed.fill(QColor("black"))
    canvas.render(displayed)
    edited_pixel = displayed.pixelColor(160, 240)
    assert edited_pixel.red() > 180 and edited_pixel.blue() < 80, edited_pixel

    created: list[QRect] = []
    canvas.selection_created.connect(lambda rectangle, _position: created.append(QRect(rectangle)))
    canvas.set_mode("text")
    QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(35, 60))
    QTest.mouseMove(canvas, QPoint(145, 190), delay=5)
    QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(145, 190))
    app.processEvents()
    assert created and created[-1].width() > 80 and created[-1].height() > 90, created
    canvas.close()


def build_project() -> tuple[ProjectManifest, PageRecord]:
    page = PageRecord(
        index=1,
        source_name="page.png",
        source_relative="page.png",
        prepared_file="prepared/page.png",
        translated_file="translated/page.png",
        status="translated",
    )
    project = ProjectManifest(id="compare-selection", name="Compare Selection", source_folder="", pages=[page])
    original = project.folder / page.prepared_file
    translated = project.folder / page.translated_file
    original.parent.mkdir(parents=True, exist_ok=True)
    translated.parent.mkdir(parents=True, exist_ok=True)
    original.write_bytes(solid_png((30, 70, 220)))
    translated.write_bytes(solid_png((220, 40, 40)))
    project.save()
    return project, page


def panel_selection_case(app: QApplication, project: ProjectManifest, page: PageRecord) -> None:
    settings = {"original_compare_opacity": 100, "font_path": ""}
    panel = EditorPanel(settings_provider=lambda: settings)
    panel.resize(1200, 820)
    panel.show()
    panel.load_page(project, page)
    app.processEvents()

    panel.set_original_overlay_visible(True)
    assert panel.original_overlay_visible
    panel.set_original_overlay_visible(False)
    assert not panel.original_overlay_visible

    selected = QRect(50, 70, 150, 90)
    assert panel.prepare_new_text_box_from_selection(selected)
    app.processEvents()
    QTest.qWait(150)
    app.processEvents()
    assert panel.text_edit.hasFocus(), "manual new-box action should focus the text editor immediately"
    QTest.keyClicks(panel.text_edit, "My manually entered replacement text")
    panel.add_or_update_box()
    assert len(panel.boxes) == 1
    assert panel.boxes[0].text == "My manually entered replacement text"
    assert (panel.boxes[0].x, panel.boxes[0].y, panel.boxes[0].width, panel.boxes[0].height) == (50, 70, 150, 90)

    erase_rect = QRect(220, 260, 55, 65)
    panel.use_selection_as_erase_mask(erase_rect)
    mask = panel.canvas.mask_image()
    assert mask.pixelColor(240, 280).red() > 200
    assert mask.pixelColor(20, 20).red() < 10
    panel.close()


def keyboard_hold_case(app: QApplication, project: ProjectManifest) -> None:
    settings = {"original_compare_shortcut": "Alt+O", "original_compare_opacity": 100}
    project_page = ProjectPage(QThreadPool.globalInstance(), lambda: dict(settings))
    project_page.resize(1400, 900)
    project_page.show()
    project_page.set_project(project)
    project_page.set_view_mode(1)
    app.processEvents()

    press = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_O, Qt.KeyboardModifier.AltModifier)
    assert project_page.eventFilter(project_page, press)
    assert project_page._original_compare_active
    assert project_page.editor.original_overlay_visible

    release = QKeyEvent(QEvent.Type.KeyRelease, Qt.Key.Key_O, Qt.KeyboardModifier.AltModifier)
    assert project_page.eventFilter(project_page, release)
    assert not project_page._original_compare_active
    assert not project_page.editor.original_overlay_visible
    assert "Alt+O" in project_page.original_hold_button.text()
    project_page.close()


def main() -> None:
    app = QApplication.instance() or QApplication([])
    canvas_compare_case(app)
    project, page = build_project()
    panel_selection_case(app, project, page)
    keyboard_hold_case(app, project)
    print("momentary original overlay, configurable hold shortcut, drag-selection actions and manual box creation: PASS")


if __name__ == "__main__":
    main()
