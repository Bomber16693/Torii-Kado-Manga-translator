from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

_root = Path(tempfile.mkdtemp(prefix="toriilocal-autosave-test-"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["B93_TORII_DATA_ROOT"] = str(_root / "data")
os.environ["XDG_CONFIG_HOME"] = str(_root / "config")

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDockWidget, QMessageBox

from b93torii.models import PageRecord, ProjectManifest, TextBox
from b93torii.ui.editor_panel import EditorPanel


def png_bytes() -> bytes:
    image = Image.new("RGB", (640, 900), "white")
    output = io.BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


def main() -> None:
    app = QApplication.instance() or QApplication([])
    page = PageRecord(
        index=1,
        source_name="page.png",
        source_relative="page.png",
        prepared_file="prepared/page.png",
        status="translated",
        text_boxes=[
            TextBox(x=60, y=80, width=220, height=120, text="First saved text", stroke_width=0),
            TextBox(x=320, y=80, width=220, height=120, text="Second saved text", stroke_width=0),
        ],
    )
    project = ProjectManifest(id="autosave-workspace", name="Autosave Workspace", source_folder="", pages=[page])
    prepared = project.folder / page.prepared_file
    prepared.parent.mkdir(parents=True, exist_ok=True)
    prepared.write_bytes(png_bytes())
    project.save()

    panel = EditorPanel()
    panel.resize(1400, 900)
    panel.show()
    panel.load_page(project, page)
    panel.box_list.setCurrentRow(0)
    app.processEvents()

    # Pausing after typing commits the form and writes the corrected page without
    # requiring the Apply changes button.
    panel.text_edit.setPlainText("First text autosaved while typing")
    panel._autosave_timer.stop()
    panel.autosave_pending_changes()
    assert panel.boxes[0].text == "First text autosaved while typing"
    assert page.text_boxes[0].text == "First text autosaved while typing"
    assert page.edited and not page.reviewed
    assert project.path_for(page.edited_file).exists()
    assert "Autosaved" in panel.autosave_status.text()

    # Switching immediately, before the debounce timer fires, asks what to do.
    # Choosing Save must preserve the previous box before the next one loads.
    panel.box_list.setCurrentRow(0)
    panel.text_edit.setPlainText("Saved by switch prompt")
    panel._autosave_timer.stop()
    original_exec = QMessageBox.exec
    QMessageBox.exec = lambda self: QMessageBox.StandardButton.Save  # type: ignore[method-assign]
    try:
        panel.box_list.setCurrentRow(1)
        app.processEvents()
    finally:
        QMessageBox.exec = original_exec  # type: ignore[method-assign]
    assert panel.boxes[0].text == "Saved by switch prompt"
    assert page.text_boxes[0].text == "Saved by switch prompt"
    assert panel.box_list.currentRow() == 1

    # The right editor is an actual dock workspace: every section can move or
    # float, and the main splitter can widen the whole editor area.
    assert len(panel.editor_docks) == 4
    assert panel.workspace_preset.currentData() == "independent"
    assert panel.property_workspace.dockWidgetArea(panel.selection_dock) == Qt.DockWidgetArea.RightDockWidgetArea
    assert panel.property_workspace.dockWidgetArea(panel.box_list_dock) == Qt.DockWidgetArea.LeftDockWidgetArea
    for dock in panel.editor_docks:
        assert dock.features() & QDockWidget.DockWidgetFeature.DockWidgetMovable
        assert dock.features() & QDockWidget.DockWidgetFeature.DockWidgetFloatable
    panel.property_workspace.splitDockWidget(
        panel.selection_dock,
        panel.box_list_dock,
        Qt.Orientation.Horizontal,
    )
    panel.main_splitter.setSizes([780, 620])
    panel.save_workspace_layout()
    saved_split = panel.main_splitter.sizes()
    panel.close()

    restored = EditorPanel()
    restored.resize(1400, 900)
    restored.show()
    app.processEvents()
    assert restored.main_splitter.sizes()[1] >= min(500, saved_split[1])
    assert restored.property_workspace.dockWidgetArea(restored.selection_dock) != Qt.DockWidgetArea.NoDockWidgetArea
    restored.reset_workspace_layout()
    assert all(not dock.isFloating() for dock in restored.editor_docks)
    restored.close()
    print("editor autosave, switch-save prompt, independent column splitters and movable dock workspace: PASS")


if __name__ == "__main__":
    main()
