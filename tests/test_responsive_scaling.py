from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("XDG_CONFIG_HOME", str(Path(os.environ.get("TMPDIR", "/tmp")) / "torii-responsive-tests"))

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from b93torii.models import PROJECTS, PageRecord, ProjectManifest, TextBox
from b93torii.ui.dialogs import LanguageDialog, NewProjectDialog
from b93torii.ui.main_window import MainWindow
from b93torii.ui.theme import DARK_STYLESHEET


def _app() -> QApplication:
    instance = QApplication.instance()
    if instance is None:
        instance = QApplication([])
        instance.setStyleSheet(DARK_STYLESHEET)
    return instance


def _clipped_button_labels(window: MainWindow) -> list[str]:
    clipped: list[str] = []
    for button in window.findChildren(QPushButton):
        if not button.isVisible() or button.window() is not window or not button.text():
            continue
        required = button.sizeHint().width()
        if button.width() + 2 < required:
            clipped.append(button.text())
    return clipped


def test_main_window_accepts_small_logical_desktops() -> None:
    app = _app()
    window = MainWindow()
    window.show()
    for width, height in [(640, 420), (800, 500), (1024, 600), (1280, 720), (1366, 768), (1920, 1080)]:
        window.resize(width, height)
        app.processEvents()
        assert window.width() == width
        assert window.height() == height
    window.deleteLater()
    app.processEvents()


def test_navigation_and_pages_reflow_without_clipped_buttons() -> None:
    app = _app()
    window = MainWindow()
    window.show()

    for width, height in [(800, 500), (1024, 600), (1280, 720), (1366, 768)]:
        window.resize(width, height)
        for page in range(5):
            window.stack.setCurrentIndex(page)
            if page == 1:
                window.project_page.set_view_mode(1)
            app.processEvents()
            app.processEvents()
            assert not _clipped_button_labels(window), (width, height, page, _clipped_button_labels(window))

    window.resize(800, 500)
    app.processEvents()
    assert window.compact_nav.isVisible()
    assert not window.sidebar.isVisible()

    window.resize(1024, 600)
    window.stack.setCurrentIndex(1)
    window.project_page.set_view_mode(1)
    app.processEvents()
    app.processEvents()
    assert window.compact_nav.isVisible()
    assert not window.sidebar.isVisible()
    assert window.project_page.body_splitter.orientation() == Qt.Orientation.Horizontal
    assert window.project_page.editor.main_splitter.orientation() == Qt.Orientation.Horizontal

    window.resize(1280, 720)
    app.processEvents()
    assert window.sidebar.isVisible()

    window.deleteLater()
    app.processEvents()


def test_dialogs_fit_and_scroll_on_small_screens() -> None:
    app = _app()
    language = LanguageDialog("en", True)
    language.resize(420, 340)
    language.show()
    app.processEvents()
    assert language.width() == 420
    assert language.height() == 340

    project = NewProjectDialog({"target_language_code": "ENG", "target_language_name": "English"})
    project.resize(460, 360)
    project.show()
    app.processEvents()
    assert project.width() == 460
    assert project.height() == 360
    assert project.scroll.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff

    language.deleteLater()
    project.deleteLater()
    app.processEvents()


def test_loaded_manga_page_keeps_canvas_and_editor_visible() -> None:
    """Exercise the real project/editor path, not only empty page shells."""

    app = _app()
    project_id = f"responsive-{uuid.uuid4().hex}"
    project = ProjectManifest(
        id=project_id,
        name="Laptop scaling project",
        source_folder=str(Path.cwd()),
        status="complete",
        progress=100,
        message="Translated 1 of 1 included page(s).",
    )
    try:
        prepared = project.folder / "prepared" / "page-00001.png"
        translated = project.folder / "translated" / "page-00001.png"
        thumbnail = project.folder / "thumbnails" / "page-00001.png"
        for path in (prepared, translated, thumbnail):
            path.parent.mkdir(parents=True, exist_ok=True)
        image = QImage(1000, 1500, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.white)
        assert image.save(str(prepared))
        assert image.save(str(translated))
        thumb = image.scaled(200, 300, Qt.AspectRatioMode.KeepAspectRatio)
        assert thumb.save(str(thumbnail))

        project.pages = [
            PageRecord(
                index=1,
                source_name="page-00001.png",
                source_relative="Chapter 1/page-00001.png",
                prepared_file="prepared/page-00001.png",
                translated_file="translated/page-00001.png",
                thumbnail_file="thumbnails/page-00001.png",
                status="translated",
                text_boxes=[
                    TextBox(
                        x=90,
                        y=100,
                        width=360,
                        height=180,
                        source_text="原文",
                        text="This page is loaded while testing scaling.",
                    )
                ],
            )
        ]
        project.save()

        window = MainWindow()
        window.show()
        window.open_project(project_id)
        window.project_page.set_view_mode(1)
        app.processEvents()
        app.processEvents()

        for width, height in [(780, 440), (800, 500), (900, 520), (1024, 600), (1093, 614), (1366, 768)]:
            window.resize(width, height)
            window.project_page.set_view_mode(1)
            app.processEvents()
            app.processEvents()
            editor = window.project_page.editor
            assert window.project_page.current_page() is not None
            assert not editor.canvas.image.isNull()
            assert editor.canvas.isVisible()
            assert editor.canvas.width() >= 120
            assert editor.canvas.height() >= 80
            assert editor.property_workspace.isVisible()
            assert editor.property_workspace.width() >= 180
            assert editor.property_workspace.height() >= 70
            assert window.project_page.body_splitter.orientation() == Qt.Orientation.Horizontal
            assert not _clipped_button_labels(window), (width, height, _clipped_button_labels(window))

        window.deleteLater()
        app.processEvents()
    finally:
        PROJECTS._cache.pop(project_id, None)
        shutil.rmtree(project.folder, ignore_errors=True)


def test_editor_controls_align_with_right_edit_section_and_navigation_flanks_page() -> None:
    app = _app()
    project_id = f"layout-{uuid.uuid4().hex}"
    project = ProjectManifest(
        id=project_id,
        name="Editor alignment project",
        source_folder=str(Path.cwd()),
        status="complete",
        progress=100,
        message="Ready",
    )
    try:
        prepared = project.folder / "prepared" / "page.png"
        translated = project.folder / "translated" / "page.png"
        thumbnail = project.folder / "thumbnails" / "page.png"
        for path in (prepared, translated, thumbnail):
            path.parent.mkdir(parents=True, exist_ok=True)
        image = QImage(1000, 1500, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.white)
        assert image.save(str(prepared))
        assert image.save(str(translated))
        assert image.scaled(200, 300, Qt.AspectRatioMode.KeepAspectRatio).save(str(thumbnail))
        project.pages = [
            PageRecord(
                index=1,
                source_name="page.png",
                source_relative="page.png",
                prepared_file="prepared/page.png",
                translated_file="translated/page.png",
                thumbnail_file="thumbnails/page.png",
                status="translated",
                text_boxes=[TextBox(x=90, y=100, width=360, height=180, source_text="原文", text="English")],
            )
        ]
        project.save()

        window = MainWindow()
        window.resize(1920, 1080)
        window.show()
        window.open_project(project_id)
        window.project_page.set_view_mode(1)
        for _ in range(4):
            app.processEvents()

        editor = window.project_page.editor
        action_top_left = editor.editor_actions_widget.mapTo(
            editor, editor.editor_actions_widget.rect().topLeft()
        )
        toolbar_top_left = editor.toolbar_widget.mapTo(editor, editor.toolbar_widget.rect().topLeft())
        toolbar_right = editor.toolbar_widget.mapTo(
            editor, editor.toolbar_widget.rect().topRight()
        ).x()
        action_right = editor.editor_actions_widget.mapTo(
            editor, editor.editor_actions_widget.rect().topRight()
        ).x()
        assert not editor._toolbar_stacked
        assert abs(action_top_left.y() - toolbar_top_left.y()) <= 2
        assert action_top_left.x() > toolbar_right + 20
        assert action_right >= editor.width() - 6

        previous = editor.previous_page_button.geometry()
        canvas = editor.canvas.geometry()
        page_rect = editor.canvas.display_rect
        next_button = editor.next_page_button.geometry()
        page_left = canvas.left() + int(round(page_rect.left()))
        page_right = canvas.left() + int(round(page_rect.right()))
        assert previous.right() <= page_left
        assert next_button.left() >= page_right

        window.deleteLater()
        app.processEvents()
    finally:
        PROJECTS._cache.pop(project_id, None)
        shutil.rmtree(project.folder, ignore_errors=True)


def test_translation_progress_does_not_resize_or_reset_loaded_page_view() -> None:
    app = _app()
    project_id = f"stable-progress-{uuid.uuid4().hex}"
    project = ProjectManifest(
        id=project_id,
        name="Stable translation workspace",
        source_folder=str(Path.cwd()),
        status="translating",
        progress=10,
        message="Starting",
    )
    try:
        prepared = project.folder / "prepared" / "page.png"
        translated = project.folder / "translated" / "page.png"
        thumbnail = project.folder / "thumbnails" / "page.png"
        for path in (prepared, translated, thumbnail):
            path.parent.mkdir(parents=True, exist_ok=True)
        image = QImage(1000, 1500, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.white)
        assert image.save(str(prepared))
        assert image.save(str(translated))
        assert image.scaled(200, 300, Qt.AspectRatioMode.KeepAspectRatio).save(str(thumbnail))
        project.pages = [
            PageRecord(
                index=1,
                source_name="page.png",
                source_relative="page.png",
                prepared_file="prepared/page.png",
                translated_file="translated/page.png",
                thumbnail_file="thumbnails/page.png",
                status="translating",
                text_boxes=[TextBox(x=90, y=100, width=360, height=180, source_text="原文", text="English")],
            )
        ]
        project.save()

        window = MainWindow()
        window.resize(1024, 600)
        window.show()
        window.open_project(project_id)
        window.project_page.set_view_mode(1)
        for _ in range(4):
            app.processEvents()

        page = window.project_page
        editor = page.editor
        editor.canvas.set_zoom_percent(175)
        app.processEvents()
        editor._refresh_preview()
        app.processEvents()
        assert editor.canvas.zoom_percent == 175

        canvas_size = editor.canvas.size()
        body_sizes = page.body_splitter.sizes()
        editor_sizes = editor.main_splitter.sizes()
        label_height = page.progress_label.height()
        view_state = editor.canvas.view_state()
        current_index = page.current_page().index if page.current_page() else None

        messages = [
            "Translating page 1/10: detecting text regions and running OCR…",
            "Page 1/10: translating with the selected local language model…",
            "Page 1/10: cleaning the original text and fitting translated lettering…",
            "Completed included page 1 of 10 (project page 1).",
            "Page 2 failed; continuing with the remaining included pages.",
        ]
        for position, message in enumerate(messages, start=1):
            page.translation_progress(position * 10, message)
            for _ in range(2):
                app.processEvents()
            assert editor.canvas.size() == canvas_size
            assert page.body_splitter.sizes() == body_sizes
            assert editor.main_splitter.sizes() == editor_sizes
            assert page.progress_label.height() == label_height
            assert editor.canvas.view_state() == view_state
            assert (page.current_page().index if page.current_page() else None) == current_index

        window.deleteLater()
        app.processEvents()
    finally:
        PROJECTS._cache.pop(project_id, None)
        shutil.rmtree(project.folder, ignore_errors=True)


def test_page_navigation_preserves_user_resized_editor_and_dock_geometry() -> None:
    app = _app()
    project_id = f"page-layout-{uuid.uuid4().hex}"
    project = ProjectManifest(
        id=project_id,
        name="Page-switch geometry project",
        source_folder=str(Path.cwd()),
        status="complete",
        progress=100,
        message="Ready",
    )
    try:
        pages: list[PageRecord] = []
        for index in (1, 2):
            prepared = project.folder / "prepared" / f"page-{index}.png"
            translated = project.folder / "translated" / f"page-{index}.png"
            thumbnail = project.folder / "thumbnails" / f"page-{index}.png"
            for path in (prepared, translated, thumbnail):
                path.parent.mkdir(parents=True, exist_ok=True)
            image = QImage(1000, 1500, QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.white)
            assert image.save(str(prepared))
            assert image.save(str(translated))
            assert image.scaled(200, 300, Qt.AspectRatioMode.KeepAspectRatio).save(str(thumbnail))
            box_count = 1 if index == 1 else 12
            pages.append(
                PageRecord(
                    index=index,
                    source_name=f"page-{index}.png",
                    source_relative=f"page-{index}.png",
                    prepared_file=f"prepared/page-{index}.png",
                    translated_file=f"translated/page-{index}.png",
                    thumbnail_file=f"thumbnails/page-{index}.png",
                    status="translated",
                    text_boxes=[
                        TextBox(
                            x=40 + offset * 8,
                            y=60 + offset * 24,
                            width=300,
                            height=120,
                            source_text="原文",
                            text=("A deliberately long translated line for layout testing. " * (index + 1)).strip(),
                        )
                        for offset in range(box_count)
                    ],
                )
            )
        project.pages = pages
        project.save()

        window = MainWindow()
        window.resize(1920, 1080)
        window.show()
        window.open_project(project_id)
        window.project_page.set_view_mode(1)
        QTest.qWait(220)
        app.processEvents()

        editor = window.project_page.editor
        editor.main_splitter.setSizes([930, 560])
        editor.property_workspace.resizeDocks(
            [editor.box_list_dock, editor.selection_dock],
            [390, 650],
            Qt.Orientation.Horizontal,
        )
        editor.property_workspace.resizeDocks(
            [editor.box_list_dock, editor.audit_dock, editor.review_dock],
            [380, 170, 125],
            Qt.Orientation.Vertical,
        )
        QTest.qWait(100)
        app.processEvents()
        saved_splitter = editor.main_splitter.sizes()
        saved_docks = QByteArray(editor.property_workspace.saveState(7))

        editor.next_page_button.click()
        QTest.qWait(240)
        app.processEvents()
        assert window.project_page.current_page().index == 2
        assert editor.main_splitter.sizes() == saved_splitter
        assert editor.property_workspace.saveState(7) == saved_docks

        editor.previous_page_button.click()
        QTest.qWait(240)
        app.processEvents()
        assert window.project_page.current_page().index == 1
        assert editor.main_splitter.sizes() == saved_splitter
        assert editor.property_workspace.saveState(7) == saved_docks

        window.deleteLater()
        app.processEvents()
    finally:
        PROJECTS._cache.pop(project_id, None)
        shutil.rmtree(project.folder, ignore_errors=True)
