from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QPoint, QSize, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QIcon, QKeySequence, QMouseEvent, QPixmap, QShortcut, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QKeySequenceEdit,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QSpinBox,
    QStackedWidget,
    QStatusBar,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..models import PROJECTS, PageRecord, ProjectManifest
from ..model_benchmark import run_model_benchmark, save_benchmark_report
from ..i18n import (
    LANGUAGES,
    current_language,
    language_prompt,
    manager as i18n_manager,
    profile as language_profile,
    set_language as set_ui_language,
)
from ..project_service import exports_are_current, remove_pages, set_pages_skipped
from ..archive import available_archive_extractors
from ..paths import DATA_ROOT, LOGS_ROOT, PROJECTS_ROOT
from ..settings import find_backend, load_settings, save_settings
from ..translator import translation_preflight
from ..windows_process import hidden_subprocess_kwargs
from ..workers import (
    FunctionWorker,
    ProjectTranslationWorker,
    make_export_worker,
    make_models_worker,
    make_project_worker,
    make_text_translation_worker,
)
from .dialogs import LanguageDialog, NewProjectDialog, ProjectTranslationGuideDialog
from .editor_panel import EditorPanel
from .responsive import FlowWidget, bounded_window_size, refresh_flow_widgets


class LibraryPage(QWidget):
    open_project = Signal(str)
    create_project = Signal()
    delete_project = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        title = QLabel("Manga library")
        title.setObjectName("SectionTitle")
        root.addWidget(title)
        subtitle = QLabel("Translate complete folders, resume projects, and review only the pages that need corrections.")
        subtitle.setProperty("muted", True)
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        title_actions_widget = FlowWidget(horizontal_spacing=7, vertical_spacing=6)
        title_actions = title_actions_widget
        self.new_button = QPushButton("New manga project")
        self.new_button.setProperty("primary", True)
        self.new_button.clicked.connect(self.create_project)
        title_actions.addWidget(self.new_button)
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(self.refresh)
        title_actions.addWidget(self.refresh_button)
        root.addWidget(title_actions_widget)

        self.list = QListWidget()
        self.list.setSpacing(7)
        self.list.itemDoubleClicked.connect(lambda item: self.open_project.emit(str(item.data(Qt.ItemDataRole.UserRole))))
        root.addWidget(self.list, 1)

        self.summary = QLabel()
        self.summary.setProperty("muted", True)
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        bottom_widget = FlowWidget(horizontal_spacing=7, vertical_spacing=6)
        bottom = bottom_widget
        self.delete_button = QPushButton("Delete selected")
        self.delete_button.setProperty("danger", True)
        self.delete_button.clicked.connect(self._delete_selected)
        bottom.addWidget(self.delete_button)
        self.open_button = QPushButton("Open selected project")
        self.open_button.setProperty("primary", True)
        self.open_button.clicked.connect(self._open_selected)
        bottom.addWidget(self.open_button)
        root.addWidget(bottom_widget)
        self.refresh()

    def refresh(self) -> None:
        selected_id = None
        current = self.list.currentItem()
        if current:
            selected_id = current.data(Qt.ItemDataRole.UserRole)
        self.list.clear()
        projects = PROJECTS.list()
        for project in projects:
            approved = sum(1 for page in project.pages if page.reviewed)
            edited = sum(1 for page in project.pages if page.edited)
            failures = sum(1 for page in project.pages if page.status == "failed")
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, project.id)
            status = project.status.replace("_", " ").title()
            item.setText(
                f"{project.name}\n"
                f"{len(project.pages)} pages  •  {approved} approved  •  {edited} edited"
                + (f"  •  {failures} failed" if failures else "")
                + f"\n{status} — {project.message}"
            )
            item.setSizeHint(QSize(0, 82))
            self.list.addItem(item)
            if selected_id == project.id:
                self.list.setCurrentItem(item)
        self.summary.setText(f"{len(projects)} project{'s' if len(projects) != 1 else ''} stored locally")
        self.open_button.setEnabled(bool(projects))
        self.delete_button.setEnabled(bool(projects))

    def _selected_id(self) -> str:
        item = self.list.currentItem()
        return str(item.data(Qt.ItemDataRole.UserRole)) if item else ""

    def _open_selected(self) -> None:
        project_id = self._selected_id()
        if project_id:
            self.open_project.emit(project_id)

    def _delete_selected(self) -> None:
        project_id = self._selected_id()
        if project_id:
            self.delete_project.emit(project_id)


class ImagePreview(QWidget):
    zoom_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel("Select a page")
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Keep the preview usable without forcing the entire top-level window
        # beyond the logical desktop size at 125–175% Windows scaling.
        self.label.setMinimumSize(180, 220)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scroll.setWidget(self.label)
        self.scroll.viewport().installEventFilter(self)
        layout.addWidget(self.scroll)
        self._pixmap = QPixmap()
        self._zoom_factor = 1.0
        self._panning = False
        self._pan_start = QPoint()
        self._scroll_start = QPoint()

    @property
    def zoom_percent(self) -> int:
        return int(round(self._zoom_factor * 100))

    def set_image(self, path: Path | None, *, preserve_view: bool = False) -> None:
        previous_zoom = self._zoom_factor
        previous_scroll = (
            self.scroll.horizontalScrollBar().value(),
            self.scroll.verticalScrollBar().value(),
        )
        if not path or not path.exists():
            self._pixmap = QPixmap()
            self.label.setPixmap(QPixmap())
            self.label.setText("No translated page is available")
            return
        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            self.label.setText("The page image could not be opened")
            return
        self._pixmap = pixmap
        self._zoom_factor = previous_zoom if preserve_view else 1.0
        self.label.setText("")
        self._update_pixmap()
        if preserve_view:
            QTimer.singleShot(
                0,
                lambda values=previous_scroll: (
                    self.scroll.horizontalScrollBar().setValue(values[0]),
                    self.scroll.verticalScrollBar().setValue(values[1]),
                ),
            )
        self.zoom_changed.emit(self.zoom_percent)

    def view_state(self) -> tuple[int, int, int]:
        return (
            self.zoom_percent,
            self.scroll.horizontalScrollBar().value(),
            self.scroll.verticalScrollBar().value(),
        )

    def restore_view_state(self, state: tuple[int, int, int] | None) -> None:
        if not state or self._pixmap.isNull():
            return
        percent, horizontal, vertical = state
        self._zoom_factor = max(0.25, min(8.0, float(percent) / 100.0))
        self._update_pixmap()
        QTimer.singleShot(
            0,
            lambda: (
                self.scroll.horizontalScrollBar().setValue(horizontal),
                self.scroll.verticalScrollBar().setValue(vertical),
            ),
        )
        self.zoom_changed.emit(self.zoom_percent)

    def _fit_scale(self) -> float:
        if self._pixmap.isNull():
            return 1.0
        viewport = self.scroll.viewport().size() - QSize(20, 20)
        return min(
            max(1, viewport.width()) / max(1, self._pixmap.width()),
            max(1, viewport.height()) / max(1, self._pixmap.height()),
        )

    def set_zoom_percent(self, percent: int) -> None:
        if self._pixmap.isNull():
            return
        self._zoom_factor = max(0.25, min(8.0, float(percent) / 100.0))
        self._update_pixmap()
        self.zoom_changed.emit(self.zoom_percent)

    def zoom_in(self) -> None:
        self.set_zoom_percent(int(round(self.zoom_percent * 1.25)))

    def zoom_out(self) -> None:
        self.set_zoom_percent(int(round(self.zoom_percent / 1.25)))

    def reset_zoom(self) -> None:
        self.set_zoom_percent(100)
        self.scroll.horizontalScrollBar().setValue(0)
        self.scroll.verticalScrollBar().setValue(0)

    def _apply_responsive_layout(self) -> None:
        self._update_pixmap()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        self._apply_responsive_layout()
        super().resizeEvent(event)

    def _update_pixmap(self) -> None:
        if self._pixmap.isNull():
            return
        scale = self._fit_scale() * self._zoom_factor
        target = QSize(
            max(1, int(round(self._pixmap.width() * scale))),
            max(1, int(round(self._pixmap.height() * scale))),
        )
        rendered = self._pixmap.scaled(target, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.label.setFixedSize(rendered.size())
        self.label.setPixmap(rendered)

    def eventFilter(self, watched: object, event: object) -> bool:  # type: ignore[override]
        if watched is self.scroll.viewport():
            event_type = getattr(event, "type")()
            if event_type == QEvent.Type.Wheel and isinstance(event, QWheelEvent):
                delta = event.angleDelta().y()
                if delta:
                    self.set_zoom_percent(int(round(self.zoom_percent * (1.18 if delta > 0 else 1 / 1.18))))
                    event.accept()
                    return True
            if event_type == QEvent.Type.MouseButtonPress and isinstance(event, QMouseEvent):
                if event.button() == Qt.MouseButton.MiddleButton:
                    self._panning = True
                    self._pan_start = event.position().toPoint()
                    self._scroll_start = QPoint(
                        self.scroll.horizontalScrollBar().value(),
                        self.scroll.verticalScrollBar().value(),
                    )
                    self.scroll.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
                    return True
            if event_type == QEvent.Type.MouseMove and self._panning and isinstance(event, QMouseEvent):
                delta = event.position().toPoint() - self._pan_start
                self.scroll.horizontalScrollBar().setValue(self._scroll_start.x() - delta.x())
                self.scroll.verticalScrollBar().setValue(self._scroll_start.y() - delta.y())
                return True
            if event_type == QEvent.Type.MouseButtonRelease and self._panning and isinstance(event, QMouseEvent):
                if event.button() == Qt.MouseButton.MiddleButton:
                    self._panning = False
                    self.scroll.viewport().unsetCursor()
                    return True
        return super().eventFilter(watched, event)


class ProjectPage(QWidget):
    back_requested = Signal()
    project_deleted = Signal()
    status_message = Signal(str)

    def __init__(self, thread_pool: QThreadPool, settings_provider, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.thread_pool = thread_pool
        self.settings_provider = settings_provider
        self.project: ProjectManifest | None = None
        self.translation_worker: ProjectTranslationWorker | None = None
        self.export_worker: FunctionWorker | None = None
        self._pending_export_index: int | None = None
        self._translation_scope_label = "included"
        self.page_filter = "all"
        self._original_compare_active = False
        self._compare_key = Qt.Key.Key_O
        self._compare_modifiers = Qt.KeyboardModifier.AltModifier
        self._compare_shortcut_text = "Alt+O"

        root = QVBoxLayout(self)
        header = QHBoxLayout()
        self.back_button = QPushButton("← Library")
        self.back_button.clicked.connect(self.back_requested)
        header.addWidget(self.back_button)
        heading = QVBoxLayout()
        self.title = QLabel("Project")
        self.title.setObjectName("SectionTitle")
        heading.addWidget(self.title)
        self.meta = QLabel()
        self.meta.setProperty("muted", True)
        self.meta.setWordWrap(True)
        heading.addWidget(self.meta)
        header.addLayout(heading, 1)
        root.addLayout(header)

        self.header_actions_widget = FlowWidget(horizontal_spacing=7, vertical_spacing=6)
        header_actions_widget = self.header_actions_widget
        header_actions = header_actions_widget
        self.open_folder_button = QPushButton("Open project folder")
        self.open_folder_button.clicked.connect(self.open_folder)
        header_actions.addWidget(self.open_folder_button)
        self.export_button = QPushButton("Rebuild ZIP and PDF")
        self.export_button.clicked.connect(self.export_project)
        header_actions.addWidget(self.export_button)
        self.translation_guide_button = QPushButton("Translation guide")
        self.translation_guide_button.setToolTip("Edit story context, fixed names, recurring terms and dialogue style for this project")
        self.translation_guide_button.clicked.connect(self.edit_translation_guide)
        header_actions.addWidget(self.translation_guide_button)
        self.translate_button = QPushButton("Translate remaining")
        self.translate_button.setProperty("primary", True)
        self.translate_button.clicked.connect(self.start_translation)
        header_actions.addWidget(self.translate_button)
        self.retranslate_all_button = QPushButton("Retranslate all")
        self.retranslate_all_button.setToolTip("Retranslate every included page and archive previous automatic/corrected versions")
        self.retranslate_all_button.clicked.connect(self.retranslate_all_pages)
        header_actions.addWidget(self.retranslate_all_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setProperty("danger", True)
        self.cancel_button.clicked.connect(self.cancel_translation)
        self.cancel_button.hide()
        header_actions.addWidget(self.cancel_button)
        root.addWidget(header_actions_widget)

        self.progress_widget = QWidget()
        progress_row = QHBoxLayout(self.progress_widget)
        progress_row.setContentsMargins(0, 0, 0, 0)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        progress_row.addWidget(self.progress, 1)
        self._progress_full_message = "Ready"
        self.progress_label = QLabel("Ready")
        self.progress_label.setMinimumWidth(160)
        self.progress_label.setWordWrap(False)
        self.progress_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        progress_row.addWidget(self.progress_label)
        root.addWidget(self.progress_widget)

        self.body_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.body_splitter.setChildrenCollapsible(False)
        left_frame = QFrame()
        self.left_frame = left_frame
        left_frame.setMinimumWidth(205)
        left_frame.setMaximumWidth(360)
        left = QVBoxLayout(left_frame)
        left.setContentsMargins(0, 0, 0, 0)
        self.filter_widget = QWidget()
        filter_row = QHBoxLayout(self.filter_widget)
        filter_row.setContentsMargins(0, 0, 0, 0)
        self.filter_label = QLabel("Show")
        filter_row.addWidget(self.filter_label)
        self.filter_combo = QComboBox()
        self.filter_combo.addItem("All pages", "all")
        self.filter_combo.addItem("Unreviewed", "unreviewed")
        self.filter_combo.addItem("Edited", "edited")
        self.filter_combo.addItem("Approved", "approved")
        self.filter_combo.addItem("Needs FIX", "needs_fix")
        self.filter_combo.addItem("Failed", "failed")
        self.filter_combo.addItem("Skipped", "skipped")
        self.filter_combo.currentIndexChanged.connect(self.change_filter)
        filter_row.addWidget(self.filter_combo, 1)
        left.addWidget(self.filter_widget)

        self.page_list = QListWidget()
        self.page_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.page_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.page_list.setMovement(QListWidget.Movement.Static)
        self.page_list.setWrapping(True)
        self.page_list.setWordWrap(False)
        self.page_list.setUniformItemSizes(True)
        self.page_list.setSpacing(4)
        self.page_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.page_list.setIconSize(QSize(84, 122))
        self.page_list.setGridSize(QSize(108, 160))
        self.page_list.setMinimumWidth(180)
        self.page_list.currentItemChanged.connect(self.page_selected)
        self.page_list.itemSelectionChanged.connect(self.update_page_action_buttons)
        left.addWidget(self.page_list, 1)

        self.selection_actions_widget = FlowWidget(horizontal_spacing=6, vertical_spacing=5)
        selection_actions = self.selection_actions_widget
        self.select_all_button = QPushButton("Select visible")
        self.select_all_button.clicked.connect(self.select_all_visible)
        selection_actions.addWidget(self.select_all_button)
        self.skip_pages_button = QPushButton("Skip")
        self.skip_pages_button.setToolTip("Skip selected pages")
        self.skip_pages_button.clicked.connect(self.skip_selected_pages)
        selection_actions.addWidget(self.skip_pages_button)
        self.include_pages_button = QPushButton("Include")
        self.include_pages_button.setToolTip("Include selected pages")
        self.include_pages_button.clicked.connect(self.include_selected_pages)
        selection_actions.addWidget(self.include_pages_button)
        self.retranslate_selected_button = QPushButton("Retranslate selected")
        self.retranslate_selected_button.setToolTip("Retranslate the selected included pages (Ctrl+R)")
        self.retranslate_selected_button.clicked.connect(self.retranslate_selected_pages)
        selection_actions.addWidget(self.retranslate_selected_button)
        self.remove_pages_button = QPushButton("Remove")
        self.remove_pages_button.setToolTip("Remove selected pages from this project")
        self.remove_pages_button.setProperty("danger", True)
        self.remove_pages_button.clicked.connect(self.remove_selected_pages)
        selection_actions.addWidget(self.remove_pages_button)
        for button in (self.select_all_button, self.skip_pages_button, self.include_pages_button, self.retranslate_selected_button, self.remove_pages_button):
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        left.addWidget(self.selection_actions_widget)

        self.selection_help = QLabel("Ctrl-click or Shift-click to select multiple pages. Use Retranslate selected for only those pages. Skipped pages stay in the project but are excluded from translation and exports.")
        self.selection_help.setWordWrap(True)
        self.selection_help.setProperty("muted", True)
        left.addWidget(self.selection_help)
        self.review_summary = QLabel()
        self.review_summary.setProperty("muted", True)
        self.review_summary.setWordWrap(True)
        left.addWidget(self.review_summary)
        self.retranslate_selected_shortcut = QShortcut(QKeySequence("Ctrl+R"), self)
        self.retranslate_selected_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.retranslate_selected_shortcut.activated.connect(self.retranslate_selected_pages)
        self.retranslate_all_shortcut = QShortcut(QKeySequence("Ctrl+Shift+R"), self)
        self.retranslate_all_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.retranslate_all_shortcut.activated.connect(self.retranslate_all_pages)
        self.body_splitter.addWidget(left_frame)

        right_frame = QFrame()
        self.right_frame = right_frame
        right_layout = QVBoxLayout(right_frame)
        self.view_modes_widget = FlowWidget(horizontal_spacing=6, vertical_spacing=5)
        view_modes_widget = self.view_modes_widget
        view_modes = view_modes_widget
        self.preview_mode = QPushButton("Page preview")
        self.preview_mode.setCheckable(True)
        self.preview_mode.setChecked(True)
        self.editor_mode = QPushButton("Correction editor")
        self.editor_mode.setCheckable(True)
        self.preview_mode.clicked.connect(lambda: self.set_view_mode(0))
        self.editor_mode.clicked.connect(lambda: self.set_view_mode(1))
        view_modes.addWidget(self.preview_mode)
        view_modes.addWidget(self.editor_mode)
        self.original_hold_button = QPushButton("Hold original")
        self.original_hold_button.setEnabled(False)
        self.original_hold_button.setToolTip(
            "Press and hold to temporarily show the untranslated page. The keyboard binding can be changed in Settings."
        )
        self.original_hold_button.pressed.connect(lambda: self.show_original_comparison(True))
        self.original_hold_button.released.connect(lambda: self.show_original_comparison(False))
        view_modes.addWidget(self.original_hold_button)
        self.zoom_out_button = QPushButton("−")
        self.zoom_out_button.setToolTip("Zoom out")
        self.zoom_out_button.clicked.connect(self.zoom_out_current_view)
        view_modes.addWidget(self.zoom_out_button)
        self.zoom_label = QLabel("100%")
        self.zoom_label.setMinimumWidth(48)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        view_modes.addWidget(self.zoom_label)
        self.zoom_in_button = QPushButton("+")
        self.zoom_in_button.setToolTip("Zoom in")
        self.zoom_in_button.clicked.connect(self.zoom_in_current_view)
        view_modes.addWidget(self.zoom_in_button)
        self.zoom_fit_button = QPushButton("Fit")
        self.zoom_fit_button.setToolTip("Fit the whole page in the window")
        self.zoom_fit_button.clicked.connect(self.zoom_fit_current_view)
        view_modes.addWidget(self.zoom_fit_button)
        self.pan_help = QLabel("Wheel: zoom  •  Middle-drag: move")
        self.pan_help.setProperty("muted", True)
        view_modes.addWidget(self.pan_help)
        right_layout.addWidget(view_modes_widget)

        self.viewer_stack = QStackedWidget()

        # Page navigation belongs beside the page rather than in the global
        # view toolbar. Preview mode has its own flanking buttons, while the
        # correction editor provides matching buttons around its canvas so the
        # Next control sits before the right-side edit section.
        self.preview_container = QWidget()
        preview_layout = QVBoxLayout(self.preview_container)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.setSpacing(0)
        self.preview = ImagePreview()
        preview_layout.addWidget(self.preview, 1)
        self.previous_button = QPushButton("← Previous", self.preview_container)
        self.previous_button.setToolTip("Previous page")
        self.previous_button.setAccessibleName("Previous page")
        self.previous_button.clicked.connect(lambda: self.move_selection(-1))
        self.previous_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.next_button = QPushButton("Next →", self.preview_container)
        self.next_button.setToolTip("Next page")
        self.next_button.setAccessibleName("Next page")
        self.next_button.clicked.connect(lambda: self.move_selection(1))
        self.next_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.preview.zoom_changed.connect(lambda *_args: QTimer.singleShot(0, self._position_preview_navigation))

        self.editor = EditorPanel(self.thread_pool, self.settings_provider)
        self.editor.previous_requested.connect(lambda: self.move_selection(-1))
        self.editor.next_requested.connect(lambda: self.move_selection(1))
        self.editor.page_changed.connect(self.page_updated)
        self.editor.status_message.connect(self.status_message)
        self.viewer_stack.addWidget(self.preview_container)
        self.viewer_stack.addWidget(self.editor)
        self.preview.zoom_changed.connect(lambda value: self.update_zoom_label(value) if self.viewer_stack.currentIndex() == 0 else None)
        self.editor.canvas.zoom_changed.connect(lambda value: self.update_zoom_label(value) if self.viewer_stack.currentIndex() == 1 else None)
        right_layout.addWidget(self.viewer_stack, 1)
        self.body_splitter.addWidget(right_frame)
        self.body_splitter.setStretchFactor(0, 0)
        self.body_splitter.setStretchFactor(1, 1)
        self.body_splitter.setSizes([250, 850])
        root.addWidget(self.body_splitter, 1)

        self.output_links = QLabel()
        self.output_links.setTextFormat(Qt.TextFormat.RichText)
        self.output_links.setOpenExternalLinks(False)
        self.output_links.setWordWrap(True)
        self.output_links.linkActivated.connect(self.open_export)
        root.addWidget(self.output_links)
        self.footer_widget = FlowWidget(horizontal_spacing=7, vertical_spacing=5)
        footer = self.footer_widget
        self.delete_button = QPushButton("Delete project")
        self.delete_button.setProperty("danger", True)
        self.delete_button.clicked.connect(self.delete_current_project)
        footer.addWidget(self.delete_button)
        root.addWidget(self.footer_widget)
        self.update_compare_shortcut()
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self.update_page_action_buttons()
        self._compact_body = False
        self._short_layout = False

    @staticmethod
    def _enum_value(value: object) -> int:
        raw = getattr(value, "value", value)
        try:
            return int(raw)
        except (TypeError, ValueError):
            return 0

    def _position_preview_navigation(self) -> None:
        if not hasattr(self, "preview") or not hasattr(self, "previous_button"):
            return
        label = self.preview.label
        top_left = label.mapTo(self.preview_container, QPoint(0, 0))
        label_width = max(1, label.width())
        label_height = max(1, label.height())
        centre_y = top_left.y() + label_height // 2
        gap = 8
        left_x = max(4, top_left.x() - self.previous_button.width() - gap)
        right_x = min(
            self.preview_container.width() - self.next_button.width() - 4,
            top_left.x() + label_width + gap,
        )
        previous_y = max(4, min(self.preview_container.height() - self.previous_button.height() - 4, centre_y - self.previous_button.height() // 2))
        next_y = max(4, min(self.preview_container.height() - self.next_button.height() - 4, centre_y - self.next_button.height() // 2))
        self.previous_button.move(left_x, previous_y)
        self.next_button.move(right_x, next_y)
        self.previous_button.raise_()
        self.next_button.raise_()

    def _apply_responsive_layout(self) -> None:
        """Keep the page strip, canvas and controls stable at fractional DPI."""

        width = max(1, self.width())
        height = max(1, self.height())
        compact = width < 1080 or height < 690
        short = height < 620
        very_short = height < 525
        previous_compact = getattr(self, "_compact_body", None)
        mode_changed = previous_compact is None or previous_compact != compact
        self._compact_body = compact
        self._short_layout = short

        # The status text has a fixed geometry and is elided rather than
        # wrapped. Different OCR stage messages therefore cannot change the
        # canvas height while a manga is translating.
        progress_text_width = 180 if width < 900 else 240 if width < 1300 else 340
        self.progress_label.setFixedWidth(progress_text_width)
        self.progress_label.setFixedHeight(max(24, self.progress_label.fontMetrics().height() + 8))
        self._render_progress_message()

        if self.body_splitter.orientation() != Qt.Orientation.Horizontal:
            self.body_splitter.setOrientation(Qt.Orientation.Horizontal)

        if compact:
            strip_width = 116 if width < 900 or very_short else 138
            self.left_frame.setMinimumWidth(strip_width)
            self.left_frame.setMaximumWidth(strip_width)
            self.left_frame.setMinimumHeight(0)
            self.left_frame.setMaximumHeight(16777215)
            self.page_list.setMinimumWidth(0)
            self.page_list.setIconSize(QSize(72, 104))
            self.page_list.setGridSize(QSize(96, 142))
            current = self.body_splitter.sizes()
            if mode_changed or not current or current[0] < strip_width - 4 or current[0] > strip_width + 4:
                self.body_splitter.setSizes([strip_width, max(360, width - strip_width)])
        else:
            self.left_frame.setMinimumWidth(205)
            self.left_frame.setMaximumWidth(330)
            self.left_frame.setMinimumHeight(0)
            self.left_frame.setMaximumHeight(16777215)
            self.page_list.setMinimumWidth(180)
            self.page_list.setIconSize(QSize(84, 122))
            self.page_list.setGridSize(QSize(108, 160))
            current = self.body_splitter.sizes()
            if mode_changed or not current or current[0] < 205 or current[0] > 330:
                self.body_splitter.setSizes([250, max(480, width - 250)])

        self.meta.setVisible(not very_short)
        idle_complete = bool(
            self.project
            and self.translation_worker is None
            and self.export_worker is None
            and self.project.progress >= 100
            and not self.project.error
        )
        self.progress_widget.setVisible(not (short and idle_complete))
        self.filter_widget.setVisible(not very_short)
        # Page include/skip/remove actions are essential and must remain reachable even on 800x500 or high-DPI laptop layouts.
        self.selection_actions_widget.setVisible(True)
        self.selection_help.setVisible(not compact and height >= 720)
        self.review_summary.setVisible(not very_short and (not compact or height >= 650))
        self.output_links.setVisible(not short and bool(self.output_links.text().strip()))
        self.footer_widget.setVisible(not short)

        self.pan_help.setVisible(not compact and height >= 700)
        self.preview_mode.setText("Preview" if compact else "Page preview")
        self.editor_mode.setText("Editor" if compact else "Correction editor")
        self.retranslate_selected_button.setText("Redo" if compact else "Retranslate selected")
        self.original_hold_button.setText(
            f"Original ({self._compare_shortcut_text})"
            if compact
            else f"Hold original ({self._compare_shortcut_text})"
        )
        nav_compact = width < 1220 or height < 650
        self.previous_button.setText("←" if nav_compact else "← Previous")
        self.next_button.setText("→" if nav_compact else "Next →")
        self.previous_button.setFixedWidth(max(44 if nav_compact else 96, self.previous_button.sizeHint().width() + 4))
        self.next_button.setFixedWidth(max(44 if nav_compact else 96, self.next_button.sizeHint().width() + 4))
        self.open_folder_button.setText("Folder" if very_short else "Open project folder")
        self.export_button.setText("Exports" if very_short else "Rebuild ZIP and PDF")
        self.translation_guide_button.setText("Guide" if very_short else "Translation guide")
        self.retranslate_all_button.setText("All" if very_short else "Retranslate all")
        if self.project:
            remaining = sum(
                1 for page in self.project.pages
                if not page.skipped and (page.status == "failed" or not page.translated_file)
            )
            if remaining:
                label = f"Remaining ({remaining})" if very_short else f"Translate remaining ({remaining})"
            else:
                label = "Done" if very_short else "All included pages translated"
            self.translate_button.setText(label)

        for flow in (
            self.header_actions_widget,
            self.selection_actions_widget,
            self.view_modes_widget,
            self.footer_widget,
        ):
            flow.queue_reflow()
        QTimer.singleShot(0, self._position_preview_navigation)

    def _render_progress_message(self) -> None:
        text = str(getattr(self, "_progress_full_message", "") or "")
        width = max(30, self.progress_label.width() - 6)
        self.progress_label.setText(self.progress_label.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, width))
        self.progress_label.setToolTip(text)

    def _stabilize_visible_layout(self) -> None:
        if not self.isVisible():
            return
        self._apply_responsive_layout()
        refresh_flow_widgets(self)
        self.body_splitter.updateGeometry()
        self.viewer_stack.updateGeometry()
        if self.viewer_stack.currentIndex() == 1:
            self.editor.stabilize_layout()
        QTimer.singleShot(0, self._position_preview_navigation)

    def _schedule_layout_stabilization(self) -> None:
        for delay in (0, 40, 140):
            QTimer.singleShot(delay, self._stabilize_visible_layout)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        self._apply_responsive_layout()
        super().resizeEvent(event)

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._schedule_layout_stabilization()

    def _set_progress_message(self, message: str) -> None:
        self._progress_full_message = str(message or "")
        self._render_progress_message()

    def update_zoom_label(self, percent: int) -> None:
        if hasattr(self, "zoom_label"):
            self.zoom_label.setText(f"{int(percent)}%")

    def zoom_in_current_view(self) -> None:
        if self.viewer_stack.currentIndex() == 0:
            self.preview.zoom_in()
        else:
            self.editor.canvas.zoom_in()

    def zoom_out_current_view(self) -> None:
        if self.viewer_stack.currentIndex() == 0:
            self.preview.zoom_out()
        else:
            self.editor.canvas.zoom_out()

    def zoom_fit_current_view(self) -> None:
        if self.viewer_stack.currentIndex() == 0:
            self.preview.reset_zoom()
        else:
            self.editor.canvas.reset_zoom()

    def update_compare_shortcut(self) -> None:
        settings = self.settings_provider()
        text = str(settings.get("original_compare_shortcut", "Alt+O") or "Alt+O").strip()
        sequence = QKeySequence.fromString(text, QKeySequence.SequenceFormat.PortableText)
        if sequence.isEmpty():
            sequence = QKeySequence("Alt+O")
        combination = sequence[0]
        self._compare_key = combination.key()
        self._compare_modifiers = combination.keyboardModifiers()
        self._compare_shortcut_text = sequence.toString(QKeySequence.SequenceFormat.NativeText) or "Alt+O"
        if hasattr(self, "original_hold_button"):
            self.original_hold_button.setText(f"Hold original ({self._compare_shortcut_text})")
            self.original_hold_button.setToolTip(
                f"Press and hold, or hold {self._compare_shortcut_text}, to show the untranslated page. "
                "Release it to return to the edited page."
            )
        if hasattr(self, "editor"):
            self.editor.refresh_compare_settings()

    def _compare_shortcut_matches(self, event: object) -> bool:
        key = self._enum_value(getattr(event, "key")())
        expected_key = self._enum_value(self._compare_key)
        modifiers = getattr(event, "modifiers")()
        relevant = (
            Qt.KeyboardModifier.ShiftModifier
            | Qt.KeyboardModifier.ControlModifier
            | Qt.KeyboardModifier.AltModifier
            | Qt.KeyboardModifier.MetaModifier
            | Qt.KeyboardModifier.KeypadModifier
        )
        return key == expected_key and (modifiers & relevant) == (self._compare_modifiers & relevant)

    def eventFilter(self, watched: object, event: object) -> bool:  # type: ignore[override]
        event_type = getattr(event, "type")()
        if event_type in {QEvent.Type.ApplicationDeactivate, QEvent.Type.WindowDeactivate, QEvent.Type.FocusOut}:
            if self._original_compare_active:
                self.show_original_comparison(False)
            return super().eventFilter(watched, event)
        if not self.isVisible() or not self.project:
            return super().eventFilter(watched, event)
        if event_type == QEvent.Type.KeyPress and self._compare_shortcut_matches(event):
            if not getattr(event, "isAutoRepeat")():
                self.show_original_comparison(True)
            return True
        if event_type == QEvent.Type.KeyRelease and self._original_compare_active:
            released_key = self._enum_value(getattr(event, "key")())
            modifier_keys = {
                self._enum_value(Qt.Key.Key_Alt),
                self._enum_value(Qt.Key.Key_Control),
                self._enum_value(Qt.Key.Key_Shift),
                self._enum_value(Qt.Key.Key_Meta),
            }
            if released_key == self._enum_value(self._compare_key) or released_key in modifier_keys:
                if not getattr(event, "isAutoRepeat")():
                    self.show_original_comparison(False)
                return True
        return super().eventFilter(watched, event)

    def set_project(self, project: ProjectManifest) -> None:
        self.show_original_comparison(False)
        self.project = project
        self.update_compare_shortcut()
        self.title.setText(project.name)
        self.progress.setValue(project.progress)
        self._set_progress_message(project.message)
        self.refresh()
        self._schedule_layout_stabilization()

    def refresh(self, keep_page_index: int | None = None, *, preserve_view: bool = False) -> None:
        if not self.project:
            return
        refreshed = PROJECTS.get(self.project.id, refresh=True)
        if refreshed:
            self.project = refreshed
        project = self.project
        approved = sum(1 for page in project.pages if page.reviewed and not page.skipped)
        edited = sum(1 for page in project.pages if page.edited and not page.skipped)
        skipped = sum(1 for page in project.pages if page.skipped)
        included = len(project.pages) - skipped
        self.meta.setText(
            f"{len(project.pages)} pages • {included} included • {skipped} skipped • "
            f"{project.target_language_name} ({project.target_language_code}) • {approved} approved • {edited} edited"
        )
        self.progress.setValue(project.progress)
        self._set_progress_message(project.error or project.message)
        self._render_exports()
        self.refresh_page_list(keep_page_index, preserve_view=preserve_view)
        has_included_pages = any(not page.skipped for page in project.pages)
        remaining = [
            page for page in project.pages
            if not page.skipped and (page.status == "failed" or not page.translated_file)
        ]
        self.translate_button.setText(
            f"Translate remaining ({len(remaining)})" if remaining else "All included pages translated"
        )
        idle = self.translation_worker is None and self.export_worker is None
        self.translate_button.setEnabled(bool(remaining) and idle)
        self.retranslate_all_button.setEnabled(has_included_pages and idle)
        self.translation_guide_button.setEnabled(idle)
        self.export_button.setEnabled(has_included_pages and idle)
        self.update_page_action_buttons()
        self._apply_responsive_layout()
        self._schedule_layout_stabilization()

    def _matches_filter(self, page: PageRecord) -> bool:
        if self.page_filter == "unreviewed":
            return not page.reviewed and not page.skipped
        if self.page_filter == "edited":
            return page.edited and not page.skipped
        if self.page_filter == "approved":
            return page.reviewed and not page.skipped
        if self.page_filter == "needs_fix":
            return page.audit_status in {"needs_fix", "warning"} and not page.skipped
        if self.page_filter == "failed":
            return page.status == "failed" and not page.skipped
        if self.page_filter == "skipped":
            return page.skipped
        return True

    def _page_state_text(self, page: PageRecord) -> str:
        return (
            "Skipped" if page.skipped else
            "Failed" if page.status == "failed" else
            "Translating" if page.status == "translating" else
            "Needs FIX" if page.audit_status == "needs_fix" else
            "Check" if page.audit_status == "warning" else
            "Edited" if page.edited else
            "Approved" if page.reviewed else
            "Unreviewed"
        )

    def _update_page_item_text(self, item: QListWidgetItem, page: PageRecord) -> None:
        item.setText(f"Page {page.index}\n{self._page_state_text(page)}")
        audit_tip = ""
        if page.audit_issues:
            audit_tip = "\n\nSelf-check:\n" + "\n".join(page.audit_issues[:8])
        item.setToolTip(page.source_relative + (f"\n{page.error}" if page.error else "") + audit_tip)

    def refresh_page_list(
        self,
        keep_page_index: int | None = None,
        *,
        preserve_view: bool = False,
    ) -> None:
        if not self.project:
            return
        if keep_page_index is None:
            current = self.page_list.currentItem()
            keep_page_index = int(current.data(Qt.ItemDataRole.UserRole)) if current else None
        scroll_value = self.page_list.verticalScrollBar().value()
        self.page_list.blockSignals(True)
        self.page_list.clear()
        visible = 0
        selected_item = None
        for page in self.project.pages:
            if not self._matches_filter(page):
                continue
            visible += 1
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, page.index)
            self._update_page_item_text(item, page)
            thumb = self.project.path_for(page.thumbnail_file)
            if thumb and thumb.exists():
                item.setIcon(QIcon(str(thumb)))
            else:
                fallback = self.project.final_path(page)
                if fallback and fallback.exists():
                    item.setIcon(QIcon(str(fallback)))
            self.page_list.addItem(item)
            if keep_page_index == page.index:
                selected_item = item
        if selected_item:
            self.page_list.setCurrentItem(selected_item)
        elif self.page_list.count():
            self.page_list.setCurrentRow(0)
        self.page_list.blockSignals(False)
        QTimer.singleShot(0, lambda value=scroll_value: self.page_list.verticalScrollBar().setValue(value))
        included = sum(1 for page in self.project.pages if not page.skipped)
        skipped = len(self.project.pages) - included
        self.review_summary.setText(f"Showing {visible} of {len(self.project.pages)} pages • {included} included • {skipped} skipped")
        if self.page_list.currentItem():
            self._load_current_page(preserve_view=preserve_view)
        else:
            self.preview.set_image(None)
        self.update_page_action_buttons()

    def _refresh_translation_snapshot(self) -> None:
        """Update page statuses without rebuilding or resizing the workspace."""

        if not self.project:
            return
        refreshed = PROJECTS.get(self.project.id, refresh=True)
        if refreshed:
            self.project = refreshed
        project = self.project
        approved = sum(1 for page in project.pages if page.reviewed and not page.skipped)
        edited = sum(1 for page in project.pages if page.edited and not page.skipped)
        skipped = sum(1 for page in project.pages if page.skipped)
        included = len(project.pages) - skipped
        self.meta.setText(
            f"{len(project.pages)} pages • {included} included • {skipped} skipped • "
            f"{project.target_language_name} ({project.target_language_code}) • {approved} approved • {edited} edited"
        )
        page_by_index = {page.index: page for page in project.pages}
        for row in range(self.page_list.count()):
            item = self.page_list.item(row)
            index = int(item.data(Qt.ItemDataRole.UserRole))
            page = page_by_index.get(index)
            if page is not None:
                self._update_page_item_text(item, page)
        self.review_summary.setText(
            f"Showing {self.page_list.count()} of {len(project.pages)} pages • {included} included • {skipped} skipped"
        )
        self.update_page_action_buttons()

    def current_page(self) -> PageRecord | None:
        if not self.project:
            return None
        item = self.page_list.currentItem()
        if not item:
            return None
        index = int(item.data(Qt.ItemDataRole.UserRole))
        return next((page for page in self.project.pages if page.index == index), None)

    def selected_page_indexes(self) -> list[int]:
        indexes = {
            int(item.data(Qt.ItemDataRole.UserRole))
            for item in self.page_list.selectedItems()
            if item.data(Qt.ItemDataRole.UserRole) is not None
        }
        if not indexes and self.page_list.currentItem():
            indexes.add(int(self.page_list.currentItem().data(Qt.ItemDataRole.UserRole)))
        return sorted(indexes)

    def selected_pages(self) -> list[PageRecord]:
        if not self.project:
            return []
        indexes = set(self.selected_page_indexes())
        return [page for page in self.project.pages if page.index in indexes]

    def update_page_action_buttons(self) -> None:
        pages = self.selected_pages()
        idle = self.translation_worker is None and self.export_worker is None
        included_selected = [page for page in pages if not page.skipped]
        self.select_all_button.setEnabled(idle and self.page_list.count() > 0)
        self.skip_pages_button.setEnabled(idle and bool(included_selected))
        self.include_pages_button.setEnabled(idle and any(page.skipped for page in pages))
        self.retranslate_selected_button.setEnabled(idle and bool(included_selected))
        self.remove_pages_button.setEnabled(idle and bool(pages))

    def select_all_visible(self) -> None:
        self.page_list.selectAll()
        self.update_page_action_buttons()

    def skip_selected_pages(self) -> None:
        if not self.project or self.translation_worker:
            return
        indexes = self.selected_page_indexes()
        if not indexes:
            return
        changed = set_pages_skipped(self.project, indexes, True)
        if changed:
            keep = indexes[0]
            self.refresh(keep_page_index=keep)
            self.status_message.emit(f"Skipped {changed} page(s). They will not be translated or exported.")

    def include_selected_pages(self) -> None:
        if not self.project or self.translation_worker:
            return
        indexes = self.selected_page_indexes()
        if not indexes:
            return
        changed = set_pages_skipped(self.project, indexes, False)
        if changed:
            keep = indexes[0]
            self.refresh(keep_page_index=keep)
            self.status_message.emit(f"Included {changed} page(s) again.")

    def remove_selected_pages(self) -> None:
        if not self.project or self.translation_worker:
            return
        indexes = self.selected_page_indexes()
        if not indexes:
            return
        label = ", ".join(str(index) for index in indexes[:12])
        if len(indexes) > 12:
            label += f" and {len(indexes) - 12} more"
        answer = QMessageBox.question(
            self,
            "Remove pages from project",
            f"Remove {len(indexes)} selected page(s) from this project?\n\nPages: {label}\n\n"
            "This deletes only Torii Kado's copied/prepared, translated and edited versions. The original manga folder is not changed.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        removed = remove_pages(self.project, indexes)
        if removed:
            self.refresh()
            self.status_message.emit(f"Removed {removed} page(s) from the project library. The original files were not changed.")

    def _load_current_page(self, *, preserve_view: bool = False) -> None:
        if not self.project:
            return
        page = self.current_page()
        if not page:
            return
        self.preview.set_image(self.project.final_path(page), preserve_view=preserve_view)
        self.editor.load_page(self.project, page, preserve_view=preserve_view)
        original = self.project.path_for(page.prepared_file)
        self.original_hold_button.setEnabled(bool(original and original.exists()))
        previous_enabled = self.page_list.currentRow() > 0
        next_enabled = self.page_list.currentRow() < self.page_list.count() - 1
        self.previous_button.setEnabled(previous_enabled)
        self.next_button.setEnabled(next_enabled)
        self.editor.set_page_navigation_enabled(previous_enabled, next_enabled)
        self.update_page_action_buttons()
        QTimer.singleShot(0, self._position_preview_navigation)

    def page_selected(self, current: QListWidgetItem | None, previous: QListWidgetItem | None) -> None:
        self.show_original_comparison(False)
        if not current or not self.project:
            return
        self._load_current_page(preserve_view=False)

    def move_selection(self, offset: int) -> None:
        row = self.page_list.currentRow()
        target = max(0, min(self.page_list.count() - 1, row + offset))
        if target != row:
            self.page_list.setCurrentRow(target)

    def show_original_comparison(self, visible: bool) -> None:
        page = self.current_page()
        if not page or not self.project:
            visible = False
        original = self.project.path_for(page.prepared_file) if page and self.project else None
        if visible and (not original or not original.exists()):
            visible = False
        self._original_compare_active = bool(visible)
        self.editor.set_original_overlay_visible(self._original_compare_active)
        if self.viewer_stack.currentIndex() == 0 and page and self.project:
            self.preview.set_image(original if self._original_compare_active else self.project.final_path(page))

    def set_view_mode(self, index: int) -> None:
        was_comparing = self._original_compare_active
        self.viewer_stack.setCurrentIndex(index)
        self.preview_mode.setChecked(index == 0)
        self.editor_mode.setChecked(index == 1)
        self.update_zoom_label(self.preview.zoom_percent if index == 0 else self.editor.canvas.zoom_percent)
        if was_comparing:
            self.show_original_comparison(True)
        self._schedule_layout_stabilization()

    def change_filter(self) -> None:
        self.page_filter = str(self.filter_combo.currentData())
        self.refresh_page_list()

    def _confirm_retranslation(self, pages: list[PageRecord], label: str) -> bool:
        if not pages:
            return False
        edited = sum(1 for page in pages if page.edited or page.edited_file or page.text_boxes)
        reviewed = sum(1 for page in pages if page.reviewed)
        details = [
            f"Retranslate {len(pages)} {label} page(s)?",
            "",
            "The new raw automatic translation will replace the active translated/corrected version for those pages.",
            "Previous automatic renders, manual corrections and editable box data are archived in the project's retranslation-history folder first.",
        ]
        if edited or reviewed:
            details.extend(["", f"This scope contains {edited} edited page(s) and {reviewed} approved page(s)."]) 
        answer = QMessageBox.question(self, "Confirm retranslation", "\n".join(details))
        return answer == QMessageBox.StandardButton.Yes

    def retranslate_selected_pages(self) -> None:
        if not self.project or self.translation_worker or self.export_worker:
            return
        pages = [page for page in self.selected_pages() if not page.skipped]
        if not pages:
            QMessageBox.information(self, "No included selection", "Select at least one included page. Skipped pages must be included before they can be translated.")
            return
        if not self._confirm_retranslation(pages, "selected"):
            return
        self.start_translation(
            page_indexes=[page.index for page in pages],
            force_retranslate=True,
            scope_name="selected",
            rebuild_after=False,
        )

    def retranslate_all_pages(self) -> None:
        if not self.project or self.translation_worker or self.export_worker:
            return
        pages = [page for page in self.project.pages if not page.skipped]
        if not pages:
            QMessageBox.information(self, "No included pages", "Every page is skipped. Include at least one page before translating.")
            return
        if not self._confirm_retranslation(pages, "included"):
            return
        self.start_translation(force_retranslate=True, scope_name="included", rebuild_after=True)

    def start_translation(
        self,
        *,
        page_indexes: list[int] | None = None,
        force_retranslate: bool = False,
        scope_name: str = "included",
        rebuild_after: bool = True,
    ) -> None:
        if not self.project or self.translation_worker or self.export_worker:
            return
        if not any(not page.skipped for page in self.project.pages):
            QMessageBox.information(self, "No included pages", "Every page is skipped. Include at least one page before translating.")
            return
        if not force_retranslate:
            remaining = [
                page for page in self.project.pages
                if not page.skipped and (page.status == "failed" or not page.translated_file)
            ]
            if not remaining:
                return
        settings = self.settings_provider()
        worker = ProjectTranslationWorker(
            self.project,
            settings,
            page_indexes=page_indexes,
            force_retranslate=force_retranslate,
            scope_name=scope_name,
            rebuild_after=rebuild_after,
        )
        self._translation_scope_label = scope_name
        self.translation_worker = worker
        worker.signals.progress.connect(self.translation_progress)
        worker.signals.result.connect(self.translation_complete)
        worker.signals.error.connect(self.translation_failed)
        worker.signals.finished.connect(self.translation_finished)
        self.translate_button.setEnabled(False)
        self.retranslate_all_button.setEnabled(False)
        self.translation_guide_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.cancel_button.show()
        self.header_actions_widget.queue_reflow()
        self.back_button.setEnabled(False)
        self.update_page_action_buttons()
        self.status_message.emit(f"Local manga translation started for {scope_name} pages.")
        self.thread_pool.start(worker)

    def cancel_translation(self) -> None:
        if self.translation_worker:
            self.translation_worker.cancel()
            self.cancel_button.setEnabled(False)
            self._set_progress_message("Cancelling translation…")

    def translation_progress(self, value: int, message: str) -> None:
        self.progress.setValue(value)
        self._set_progress_message(message)
        if self.project:
            self.project.progress = value
            self.project.message = message
        if message.startswith("Completed ") or ("failed; continuing" in message):
            self._refresh_translation_snapshot()
            match = re.search(r"project page (\d+)", message)
            completed_index = int(match.group(1)) if match else None
            current = self.current_page()
            if completed_index is not None and current and current.index == completed_index:
                self._load_current_page(preserve_view=True)
                item = self.page_list.currentItem()
                final_path = self.project.final_path(current) if self.project else None
                if item is not None and final_path and final_path.exists():
                    item.setIcon(QIcon(str(final_path)))

    def translation_complete(self, result: object) -> None:
        current = self.current_page()
        keep_index = current.index if current else None
        if isinstance(result, ProjectManifest):
            self.project = result
        self.refresh(keep_page_index=keep_index, preserve_view=True)
        if self._translation_scope_label == "selected":
            self.status_message.emit("The selected pages finished retranslating. Rebuild ZIP/PDF when you are ready to export them.")
        else:
            self.status_message.emit("The included manga pages finished translating.")

    def translation_failed(self, message: str, traceback_text: str) -> None:
        self._set_progress_message(message)
        QMessageBox.critical(self, "Translation failed", message + "\n\nThe complete traceback is available in Diagnostics.")
        log = LOGS_ROOT / "last-error.log"
        log.write_text(traceback_text, encoding="utf-8")
        current = self.current_page()
        self.refresh(keep_page_index=current.index if current else None, preserve_view=True)

    def translation_finished(self) -> None:
        self.translation_worker = None
        self.cancel_button.hide()
        self.header_actions_widget.queue_reflow()
        self.cancel_button.setEnabled(True)
        self.back_button.setEnabled(True)
        self.refresh(keep_page_index=self.current_page().index if self.current_page() else None, preserve_view=True)
        self.update_page_action_buttons()

    def page_updated(self) -> None:
        page = self.current_page()
        index = page.index if page else None
        self.refresh(keep_page_index=index, preserve_view=True)

    def export_project(self) -> None:
        self._start_export_rebuild(None)

    def _start_export_rebuild(self, open_index: int | None) -> None:
        if not self.project or self.export_worker is not None:
            return
        if not any(not page.skipped for page in self.project.pages):
            QMessageBox.information(self, "No included pages", "Every page is skipped, so there is nothing to export.")
            return
        self._pending_export_index = open_index
        self.export_button.setEnabled(False)
        self.translate_button.setEnabled(False)
        self.retranslate_all_button.setEnabled(False)
        self.translation_guide_button.setEnabled(False)
        self.output_links.setText("Rebuilding ZIP and PDF from the latest corrected pages…")
        self._set_progress_message("Rebuilding corrected ZIP and PDF from included pages…")
        worker = make_export_worker(self.project)
        self.export_worker = worker
        worker.signals.result.connect(lambda _: self._export_complete())
        worker.signals.error.connect(lambda message, trace: self._worker_error("Export failed", message, trace))
        worker.signals.finished.connect(self._export_finished)
        self.thread_pool.start(worker)

    def _export_complete(self) -> None:
        pending = self._pending_export_index
        self.refresh()
        self.status_message.emit("ZIP and PDF exports were rebuilt using included pages and the latest saved corrections.")
        if pending is not None and self.project and exports_are_current(self.project):
            self._open_export_path(pending)

    def _export_finished(self) -> None:
        self.export_worker = None
        self._pending_export_index = None
        if self.project:
            current = self.current_page()
            self.refresh(keep_page_index=current.index if current else None, preserve_view=True)

    def _worker_error(self, title: str, message: str, trace: str) -> None:
        (LOGS_ROOT / "last-error.log").write_text(trace, encoding="utf-8")
        QMessageBox.critical(self, title, message)

    def _render_exports(self) -> None:
        if not self.project or not self.project.exports:
            self.output_links.setText("No exports built yet.")
            return
        current = exports_are_current(self.project)
        links = []
        for index, relative in enumerate(self.project.exports):
            path = self.project.path_for(relative)
            if path and path.exists():
                action = "Open" if current else "Refresh and open"
                links.append(f'<a href="{index}">{action} {path.suffix.upper().lstrip(".")} export</a>')
        suffix = "" if current else " &nbsp; — &nbsp; saved corrections have not yet been written into the archives"
        self.output_links.setText((" &nbsp; • &nbsp; ".join(links) + suffix) if links else "Exports are unavailable.")

    def _open_export_path(self, index: int) -> None:
        if not self.project:
            return
        try:
            relative = self.project.exports[index]
        except IndexError:
            return
        path = self.project.path_for(relative)
        if path and path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def open_export(self, link: str) -> None:
        if not self.project:
            return
        try:
            index = int(link)
            self.project.exports[index]
        except (ValueError, IndexError):
            return
        if exports_are_current(self.project):
            self._open_export_path(index)
            return
        self.status_message.emit("Refreshing ZIP and PDF so they include the latest saved corrections…")
        self._start_export_rebuild(index)

    def edit_translation_guide(self) -> None:
        if not self.project or self.translation_worker or self.export_worker:
            return
        dialog = ProjectTranslationGuideDialog(
            self.project.context,
            self.project.glossary,
            self.project.prompt,
            self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        self.project.context = values["context"]
        self.project.glossary = values["glossary"]
        self.project.prompt = values["prompt"]
        self.project.save()
        self.status_message.emit(
            "Project translation guide saved. Retranslate selected pages to apply it only where needed."
        )

    def open_folder(self) -> None:
        if self.project:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.project.folder)))

    def delete_current_project(self) -> None:
        if not self.project or self.translation_worker or self.export_worker:
            return
        answer = QMessageBox.question(
            self,
            "Delete manga project",
            f"Delete '{self.project.name}' and all local translated/edited copies? The original source folder is not changed.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            PROJECTS.delete(self.project.id)
            self.project = None
            self.project_deleted.emit()

class TextTranslationPage(QWidget):
    status_message = Signal(str)

    def __init__(self, thread_pool: QThreadPool, settings_provider, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.thread_pool = thread_pool
        self.settings_provider = settings_provider
        root = QVBoxLayout(self)
        title = QLabel("Local text translator")
        title.setObjectName("SectionTitle")
        root.addWidget(title)
        subtitle = QLabel("Translate copied dialogue or notes with the same private Ollama model used for manga pages.")
        subtitle.setProperty("muted", True)
        root.addWidget(subtitle)
        form = QFormLayout()
        initial_settings = self.settings_provider()
        self.target = QLineEdit(str(initial_settings.get("target_language_name", "English")))
        form.addRow("Target language", self.target)
        self.context = QTextEdit()
        self.context.setMaximumHeight(82)
        self.context.setMinimumHeight(54)
        self.context.setPlaceholderText("Optional names, story context or terminology…")
        form.addRow("Context", self.context)
        self.source = QTextEdit()
        self.source.setMinimumHeight(105)
        self.source.setPlaceholderText("Paste source dialogue here…")
        form.addRow("Source text", self.source)
        self.translate_button = QPushButton("Translate locally")
        self.translate_button.setProperty("primary", True)
        self.translate_button.clicked.connect(self.translate)
        form.addRow(self.translate_button)
        self.output = QTextEdit()
        self.output.setMinimumHeight(105)
        form.addRow("Translation", self.output)
        root.addLayout(form)
        root.addStretch(1)

    def set_target_language(self, language_name: str) -> None:
        self.target.setText(language_name or "English")

    def translate(self) -> None:
        source = self.source.toPlainText().strip()
        if not source:
            return
        settings = self.settings_provider()
        self.translate_button.setEnabled(False)
        worker = make_text_translation_worker(
            str(settings.get("ollama_url")),
            str(settings.get("ollama_model")),
            source,
            self.target.text().strip() or "English",
            self.context.toPlainText(),
            str(settings.get("custom_prompt", "")),
            str(settings.get("hardware_mode", "auto")),
        )
        worker.signals.result.connect(lambda result: self.output.setPlainText(str(result)))
        worker.signals.error.connect(lambda message, trace: QMessageBox.critical(self, "Translation failed", message))
        worker.signals.finished.connect(lambda: self.translate_button.setEnabled(True))
        self.thread_pool.start(worker)


class SettingsPage(QWidget):
    settings_saved = Signal(dict)
    status_message = Signal(str)

    def __init__(self, thread_pool: QThreadPool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.thread_pool = thread_pool
        root = QVBoxLayout(self)
        title = QLabel("Local AI settings")
        title.setObjectName("SectionTitle")
        root.addWidget(title)
        subtitle = QLabel("All processing remains on this computer. The app does not add moderation or content filtering.")
        subtitle.setProperty("muted", True)
        root.addWidget(subtitle)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        scroll = self.scroll
        form_widget = QWidget()
        content = QVBoxLayout(form_widget)

        self.language_group = QGroupBox("Interface and translation language")
        language_group = self.language_group
        language_form = QFormLayout(language_group)
        language_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        language_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._loading_language_controls = False
        self._selected_profile_code = "en"
        self._language_attention_remaining = 0
        self.interface_language = QComboBox()
        self.interface_language.setProperty("i18n_skip", True)
        for code, item in LANGUAGES.items():
            self.interface_language.addItem(item.display_name, code)
        language_form.addRow("Language", self.interface_language)
        self.language_profile_label = QLabel()
        self.language_profile_label.setWordWrap(True)
        self.language_profile_label.setProperty("muted", True)
        recommendation_row = QHBoxLayout()
        recommendation_row.addWidget(self.language_profile_label, 1)
        self.use_recommended_model_button = QPushButton("Use recommended model")
        self.use_recommended_model_button.clicked.connect(self._use_recommended_model)
        recommendation_row.addWidget(self.use_recommended_model_button)
        recommendation_widget = QWidget()
        recommendation_widget.setLayout(recommendation_row)
        language_form.addRow("Recommended local model", recommendation_widget)
        content.addWidget(language_group)

        quality_group = QGroupBox("Translation quality")
        quality_form = QFormLayout(quality_group)
        quality_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        quality_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.translation_quality = QComboBox()
        self.translation_quality.addItem("Automatic — choose the best local profile for this computer", "automatic")
        self.translation_quality.addItem("Torii Advanced — highest OCR and localisation quality", "advanced")
        self.translation_quality.addItem("Torii Balanced — high quality with lower memory use", "balanced")
        self.translation_quality.addItem("Torii Stable — original proven translation path", "stable")
        self.translation_quality.currentIndexChanged.connect(self._translation_quality_changed)
        quality_form.addRow("Local pipeline", self.translation_quality)
        self.translation_quality_help = QLabel()
        self.translation_quality_help.setWordWrap(True)
        self.translation_quality_help.setProperty("muted", True)
        quality_form.addRow("", self.translation_quality_help)
        content.addWidget(quality_group)

        llm_group = QGroupBox("Ollama translation model")
        llm_form = QFormLayout(llm_group)
        llm_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        llm_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.ollama_url = QLineEdit()
        llm_form.addRow("Ollama URL", self.ollama_url)
        model_row = QHBoxLayout()
        self.model = QComboBox()
        self.model.setEditable(True)
        model_row.addWidget(self.model, 1)
        self.refresh_models = QPushButton("Refresh models")
        self.refresh_models.clicked.connect(self.load_models)
        model_row.addWidget(self.refresh_models)
        model_widget = QWidget()
        model_widget.setLayout(model_row)
        llm_form.addRow("Model", model_widget)

        self._pull_worker: FunctionWorker | None = None
        pull_row = QHBoxLayout()
        self.pull_command = QLineEdit()
        self.pull_command.setPlaceholderText("ollama pull huihui_ai/qwen3-abliterated:8b-v2-q4_K_M")
        self.pull_command.returnPressed.connect(self.pull_model)
        pull_row.addWidget(self.pull_command, 1)
        self.pull_button = QPushButton("Pull / install model")
        self.pull_button.clicked.connect(self.pull_model)
        pull_row.addWidget(self.pull_button)
        pull_widget = QWidget()
        pull_widget.setLayout(pull_row)
        llm_form.addRow("Add model", pull_widget)
        self.pull_status = QLabel("Paste a model name or a complete 'ollama pull …' command. The model is installed locally and selected automatically.")
        self.pull_status.setWordWrap(True)
        self.pull_status.setProperty("muted", True)
        llm_form.addRow("", self.pull_status)

        self.candidate_models = QLineEdit()
        self.candidate_models.setPlaceholderText("Optional fallbacks, separated by commas")
        self.candidate_models.setToolTip(
            "Torii tries these local models when the main model fails validation. In consensus mode it compares all listed models."
        )
        llm_form.addRow("Fallback / comparison models", self.candidate_models)
        self.reviewer_model = QLineEdit()
        self.reviewer_model.setPlaceholderText("Optional; blank uses the main model")
        self.reviewer_model.setToolTip("A final local reviewer can select or minimally correct the safest candidate without seeing the page prompt controls.")
        llm_form.addRow("Final reviewer model", self.reviewer_model)
        self.translation_consensus = QCheckBox("Compare all configured models on each repaired text box")
        self.translation_consensus.setToolTip("Best quality but slower. Torii validates each candidate, then asks the reviewer to select the most natural faithful wording.")
        llm_form.addRow("Multi-model consensus", self.translation_consensus)
        self.localisation_attempts = QSpinBox()
        self.localisation_attempts.setRange(1, 5)
        self.localisation_attempts.setToolTip("Retries only when an output fails prompt-leak, language, repetition or fit checks.")
        llm_form.addRow("Validation attempts per model", self.localisation_attempts)

        self._benchmark_worker: FunctionWorker | None = None
        benchmark_row = QHBoxLayout()
        self.benchmark_button = QPushButton("Benchmark installed models")
        self.benchmark_button.clicked.connect(self.benchmark_models)
        benchmark_row.addWidget(self.benchmark_button)
        self.benchmark_status = QLabel("Tests short manga dialogue and selects the strongest installed local model.")
        self.benchmark_status.setWordWrap(True)
        self.benchmark_status.setProperty("muted", True)
        benchmark_row.addWidget(self.benchmark_status, 1)
        benchmark_widget = QWidget()
        benchmark_widget.setLayout(benchmark_row)
        llm_form.addRow("Model quality test", benchmark_widget)

        self.custom_prompt = QTextEdit()
        self.custom_prompt.setMinimumHeight(110)
        llm_form.addRow("Default translation guidance", self.custom_prompt)
        content.addWidget(llm_group)

        backend_group = QGroupBox("Manga OCR and image processing")
        backend_form = QFormLayout(backend_group)
        backend_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        backend_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        backend_row = QHBoxLayout()
        self.backend_path = QLineEdit()
        backend_row.addWidget(self.backend_path, 1)
        backend_browse = QPushButton("Browse…")
        backend_browse.clicked.connect(self.browse_backend)
        backend_row.addWidget(backend_browse)
        backend_widget = QWidget()
        backend_widget.setLayout(backend_row)
        backend_form.addRow("Backend folder", backend_widget)
        self.hardware_mode = QComboBox()
        self.hardware_mode.addItem("Automatic — NVIDIA when available, otherwise CPU", "auto")
        self.hardware_mode.addItem("NVIDIA CUDA — maximum GPU performance", "cuda")
        self.hardware_mode.addItem("Low VRAM hybrid — limited GPU with system RAM fallback", "low_vram")
        self.hardware_mode.addItem("CPU only — maximum compatibility", "cpu")
        self.hardware_mode.setToolTip(
            "Automatic is recommended. Low VRAM uses the backend's limited-GPU mode, reduces peak image memory, "
            "and can retry on CPU if CUDA runs out of memory. CPU only works without NVIDIA or a dedicated GPU."
        )
        self.hardware_mode.currentIndexChanged.connect(self._hardware_mode_changed)
        backend_form.addRow("Processing hardware", self.hardware_mode)
        self.hardware_help = QLabel()
        self.hardware_help.setWordWrap(True)
        self.hardware_help.setProperty("muted", True)
        backend_form.addRow("", self.hardware_help)
        self.low_vram_cpu_retry = QCheckBox("Retry on CPU if GPU memory is exhausted")
        backend_form.addRow("Low VRAM fallback", self.low_vram_cpu_retry)
        self.low_vram_max_resolution = QSpinBox()
        self.low_vram_max_resolution.setRange(768, 2048)
        self.low_vram_max_resolution.setSingleStep(128)
        self.low_vram_max_resolution.setSuffix(" px")
        self.low_vram_max_resolution.setToolTip(
            "Caps detection and inpainting working resolution only in Low VRAM mode. Lower values use less VRAM and system RAM."
        )
        backend_form.addRow("Low VRAM resolution cap", self.low_vram_max_resolution)
        self._loading_processing_controls = False
        preset_row = QHBoxLayout()
        self.processing_preset = QComboBox()
        self.processing_preset.addItem("Balanced — recommended for most manga", "balanced")
        self.processing_preset.addItem("Japanese manga accuracy — slower, strongest OCR", "manga_accuracy")
        self.processing_preset.addItem("Difficult scan — upscale and stronger detection", "difficult_scan")
        self.processing_preset.addItem("Fast / low memory", "fast")
        self.processing_preset.addItem("Custom", "custom")
        preset_row.addWidget(self.processing_preset, 1)
        self.apply_processing_preset_button = QPushButton("Apply preset")
        self.apply_processing_preset_button.clicked.connect(self._apply_processing_preset)
        self.processing_preset.currentIndexChanged.connect(lambda _index: self._processing_controls_changed())
        preset_row.addWidget(self.apply_processing_preset_button)
        preset_widget = QWidget()
        preset_widget.setLayout(preset_row)
        backend_form.addRow("OCR / image preset", preset_widget)
        self.processing_help = QLabel()
        self.processing_help.setWordWrap(True)
        self.processing_help.setProperty("muted", True)
        backend_form.addRow("", self.processing_help)

        self.renderer = QComboBox()
        self.renderer.addItem("Manga English lettering", "manga2eng")
        self.renderer.addItem("Pillow manga lettering — broad font compatibility", "manga2eng_pillow")
        self.renderer.addItem("Standard renderer", "default")
        backend_form.addRow("Renderer", self.renderer)

        self.detector = QComboBox()
        self.detector.addItem("Default neural detector — recommended", "default")
        self.detector.addItem("DB ConvNeXt detector", "dbconvnext")
        self.detector.addItem("Comic text detector — manga/comic regions", "ctd")
        self.detector.addItem("CRAFT detector — scene text only, not recommended for manga", "craft")
        self.detector.addItem("Paddle detector — multilingual/general scans", "paddle")
        self.detector.addItem("No automatic detector", "none")
        backend_form.addRow("Text detector", self.detector)

        self.ocr = QComboBox()
        self.ocr.addItem("48 px neural OCR — balanced", "48px")
        self.ocr.addItem("Manga OCR — Japanese, furigana and stylised text", "mocr")
        self.ocr.addItem("48 px CTC OCR — fast alternative", "48px_ctc")
        self.ocr.addItem("32 px OCR — lowest memory", "32px")
        backend_form.addRow("OCR model", self.ocr)
        self.use_mocr_merge = QCheckBox("Merge neighbouring detector boxes before Manga OCR")
        self.use_mocr_merge.setToolTip(
            "Useful when one speech bubble is split into several detected lines. It only applies to the Manga OCR engine."
        )
        backend_form.addRow("Manga OCR region merge", self.use_mocr_merge)
        self.ocr_min_text_length = QSpinBox()
        self.ocr_min_text_length.setRange(0, 100)
        self.ocr_min_text_length.setToolTip("Ignore OCR results shorter than this many characters. Zero keeps every detected result.")
        backend_form.addRow("Minimum OCR text length", self.ocr_min_text_length)
        self.ocr_ignore_bubble = QSpinBox()
        self.ocr_ignore_bubble.setRange(0, 50)
        self.ocr_ignore_bubble.setToolTip(
            "Zero keeps text inside and outside bubbles. Values around 5–10 increasingly favour speech bubbles and captions."
        )
        backend_form.addRow("Non-bubble text filtering", self.ocr_ignore_bubble)
        self.ocr_probability_threshold = QDoubleSpinBox()
        self.ocr_probability_threshold.setRange(0.0, 1.0)
        self.ocr_probability_threshold.setSingleStep(0.05)
        self.ocr_probability_threshold.setDecimals(2)
        self.ocr_probability_threshold.setSpecialValueText("Model default")
        self.ocr_probability_threshold.setToolTip("Reject OCR regions below this confidence. Zero uses the OCR model default.")
        backend_form.addRow("Minimum OCR confidence", self.ocr_probability_threshold)

        self.det_auto_rotate = QCheckBox("Automatically correct page/text orientation")
        backend_form.addRow("Automatic rotation", self.det_auto_rotate)
        self.det_rotate = QCheckBox("Also try a rotated detection pass")
        backend_form.addRow("Rotated detection pass", self.det_rotate)
        self.det_gamma_correct = QCheckBox("Apply gamma correction to the detector working image")
        backend_form.addRow("Gamma correction", self.det_gamma_correct)
        self.det_invert = QCheckBox("Invert the detector working image for light text on dark areas")
        backend_form.addRow("Inverted detection", self.det_invert)
        self.force_simple_sort = QCheckBox("Use simple page reading order instead of panel detection")
        self.force_simple_sort.setToolTip("Useful when unusual panel layouts cause text regions to be translated in the wrong sequence.")
        backend_form.addRow("Reading order fallback", self.force_simple_sort)

        self.detection_size = QSpinBox()
        self.detection_size.setRange(512, 4096)
        self.detection_size.setSingleStep(128)
        self.detection_size.setSuffix(" px")
        backend_form.addRow("Detection resolution", self.detection_size)
        self.text_threshold = QDoubleSpinBox()
        self.text_threshold.setRange(0.05, 0.95)
        self.text_threshold.setSingleStep(0.05)
        self.text_threshold.setDecimals(2)
        self.text_threshold.setToolTip("Lower values find faint text but can add false detections.")
        backend_form.addRow("Text confidence threshold", self.text_threshold)
        self.box_threshold = QDoubleSpinBox()
        self.box_threshold.setRange(0.05, 0.95)
        self.box_threshold.setSingleStep(0.05)
        self.box_threshold.setDecimals(2)
        self.box_threshold.setToolTip("Lower values keep more candidate text boxes; higher values are stricter.")
        backend_form.addRow("Box confidence threshold", self.box_threshold)
        self.unclip_ratio = QDoubleSpinBox()
        self.unclip_ratio.setRange(1.0, 4.0)
        self.unclip_ratio.setSingleStep(0.1)
        self.unclip_ratio.setDecimals(1)
        self.unclip_ratio.setToolTip("Expands detected text shapes into complete line or bubble regions.")
        backend_form.addRow("Detected-region expansion", self.unclip_ratio)

        self.upscale_ratio = QComboBox()
        self.upscale_ratio.addItem("Off — use the original resolution", 1)
        self.upscale_ratio.addItem("2× before detection/OCR", 2)
        self.upscale_ratio.addItem("4× before detection/OCR", 4)
        backend_form.addRow("Pre-OCR upscaling", self.upscale_ratio)
        self.upscaler = QComboBox()
        self.upscaler.addItem("Real-ESRGAN", "esrgan")
        self.upscaler.addItem("Waifu2x", "waifu2x")
        self.upscaler.addItem("4× UltraSharp", "4xultrasharp")
        backend_form.addRow("Upscaler", self.upscaler)
        self.revert_upscaling = QCheckBox("Return the translated page to its original dimensions")
        backend_form.addRow("Final dimensions", self.revert_upscaling)

        self.colorizer = QComboBox()
        self.colorizer.addItem("Off — preserve the source colours", "none")
        self.colorizer.addItem("MC2 manga colourisation — optional and slow", "mc2")
        backend_form.addRow("Optional manga colourisation", self.colorizer)
        self.colorization_size = QSpinBox()
        self.colorization_size.setRange(256, 2048)
        self.colorization_size.setSingleStep(64)
        self.colorization_size.setSuffix(" px")
        backend_form.addRow("Colourisation resolution", self.colorization_size)
        self.colorization_denoise_sigma = QSpinBox()
        self.colorization_denoise_sigma.setRange(-1, 255)
        self.colorization_denoise_sigma.setSpecialValueText("Off")
        self.colorization_denoise_sigma.setToolTip("Controls colour strength/noise cleanup for MC2. -1 disables denoising.")
        backend_form.addRow("Colourisation denoise strength", self.colorization_denoise_sigma)

        self.inpainter = QComboBox()
        self.inpainter.addItem("LaMa Large — recommended", "lama_large")
        self.inpainter.addItem("LaMa MPE — alternative mask handling", "lama_mpe")
        self.inpainter.addItem("Default backend choice", "default")
        self.inpainter.addItem("Stable Diffusion inpainting — very slow/heavy", "sd")
        self.inpainter.addItem("Keep original pixels", "original")
        self.inpainter.addItem("No inpainting", "none")
        backend_form.addRow("Text removal / inpainter", self.inpainter)
        self.inpainting_size = QSpinBox()
        self.inpainting_size.setRange(512, 4096)
        self.inpainting_size.setSingleStep(128)
        self.inpainting_size.setSuffix(" px")
        backend_form.addRow("Inpainting resolution", self.inpainting_size)
        self.inpainting_precision = QComboBox()
        self.inpainting_precision.addItem("Automatic — fp16 GPU / fp32 CPU", "auto")
        self.inpainting_precision.addItem("FP32 — most compatible", "fp32")
        self.inpainting_precision.addItem("FP16 — lower NVIDIA VRAM", "fp16")
        self.inpainting_precision.addItem("BF16 — supported newer hardware", "bf16")
        backend_form.addRow("Inpainting precision", self.inpainting_precision)
        self.kernel_size = QSpinBox()
        self.kernel_size.setRange(1, 31)
        self.kernel_size.setSingleStep(2)
        self.kernel_size.setToolTip("Larger odd values remove more source-text remnants but can affect nearby line art.")
        backend_form.addRow("Text-mask cleanup kernel", self.kernel_size)
        self.mask_dilation_offset = QSpinBox()
        self.mask_dilation_offset.setRange(0, 128)
        self.mask_dilation_offset.setToolTip("Expands the removal mask around detected text. Increase only when original lettering remains visible.")
        backend_form.addRow("Text-mask expansion", self.mask_dilation_offset)

        for control in (
            self.detector, self.ocr, self.inpainter, self.inpainting_precision,
            self.upscale_ratio, self.upscaler, self.colorizer,
        ):
            control.currentIndexChanged.connect(self._processing_value_changed)
        for control in (
            self.use_mocr_merge, self.det_auto_rotate, self.det_rotate,
            self.det_gamma_correct, self.det_invert, self.force_simple_sort, self.revert_upscaling,
        ):
            control.toggled.connect(self._processing_value_changed)
        for control in (
            self.ocr_min_text_length, self.ocr_ignore_bubble, self.detection_size,
            self.inpainting_size, self.kernel_size, self.mask_dilation_offset,
            self.colorization_size, self.colorization_denoise_sigma,
        ):
            control.valueChanged.connect(self._processing_value_changed)
        for control in (self.text_threshold, self.box_threshold, self.unclip_ratio, self.ocr_probability_threshold):
            control.valueChanged.connect(self._processing_value_changed)
        self.raw_output_notice = QLabel(
            "The backend's raw rendered page is always used as the final automatic result. "
            "Torii Kado does not run a normalisation, box rewrite, re-lettering or automatic FIX pass after translation."
        )
        self.raw_output_notice.setWordWrap(True)
        self.raw_output_notice.setProperty("muted", True)
        backend_form.addRow("Final output", self.raw_output_notice)
        font_row = QHBoxLayout()
        self.font_path = QLineEdit()
        font_row.addWidget(self.font_path, 1)
        font_browse = QPushButton("Browse…")
        font_browse.clicked.connect(self.browse_font)
        font_row.addWidget(font_browse)
        font_widget = QWidget()
        font_widget.setLayout(font_row)
        backend_form.addRow("Optional font file", font_widget)
        content.addWidget(backend_group)

        defaults_group = QGroupBox("Project defaults")
        defaults_form = QFormLayout(defaults_group)
        defaults_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        defaults_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.language_code = QLineEdit()
        self.language_name = QLineEdit()
        defaults_form.addRow("Language code", self.language_code)
        defaults_form.addRow("Language name", self.language_name)
        self.pdf_dpi = QSpinBox()
        self.pdf_dpi.setRange(96, 400)
        defaults_form.addRow("PDF import DPI", self.pdf_dpi)
        content.addWidget(defaults_group)

        editor_group = QGroupBox("Correction editor controls")
        editor_form = QFormLayout(editor_group)
        editor_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        editor_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.original_compare_shortcut = QKeySequenceEdit()
        if hasattr(self.original_compare_shortcut, "setMaximumSequenceLength"):
            self.original_compare_shortcut.setMaximumSequenceLength(1)
        self.original_compare_shortcut.setToolTip(
            "Hold this key combination to temporarily show the original untranslated page. Release it to return to the edit."
        )
        editor_form.addRow("Hold-original shortcut", self.original_compare_shortcut)
        self.original_compare_opacity = QSpinBox()
        self.original_compare_opacity.setRange(5, 100)
        self.original_compare_opacity.setSuffix(" %")
        self.original_compare_opacity.setToolTip(
            "100% switches fully to the original page. Lower values blend the original over the edited page."
        )
        editor_form.addRow("Original overlay opacity", self.original_compare_opacity)
        self.stop_ollama_on_exit = QCheckBox("Stop Ollama when Torii Kado closes")
        self.stop_ollama_on_exit.setToolTip(
            "Closes Ollama and its model runner after Torii Kado exits, including an Ollama instance that was already running. "
            "Turn this off if another local application needs Ollama to remain active."
        )
        editor_form.addRow("Background processes", self.stop_ollama_on_exit)
        content.addWidget(editor_group)
        content.addStretch(1)
        scroll.setWidget(form_widget)
        root.addWidget(scroll, 1)

        save_row = QHBoxLayout()
        save_row.addStretch(1)
        self.save_button = QPushButton("Save settings")
        self.save_button.setProperty("primary", True)
        self.save_button.clicked.connect(self.save)
        save_row.addWidget(self.save_button)
        root.addLayout(save_row)
        self.interface_language.currentIndexChanged.connect(self._language_selection_changed)
        self.load()

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: Any, fallback_index: int = 0) -> None:
        index = combo.findData(value)
        combo.setCurrentIndex(index if index >= 0 else fallback_index)

    def load(self) -> None:
        settings = load_settings()
        self._loading_language_controls = True
        self._loading_processing_controls = True
        language_code = str(settings.get("ui_language", "en"))
        language_index = self.interface_language.findData(language_code)
        self.interface_language.setCurrentIndex(language_index if language_index >= 0 else 0)
        self._update_language_profile_label()
        quality_value = str(settings.get("translation_quality", "automatic") or "automatic").casefold()
        quality_index = self.translation_quality.findData(quality_value)
        self.translation_quality.setCurrentIndex(quality_index if quality_index >= 0 else 0)
        self._translation_quality_changed()
        self.ollama_url.setText(str(settings.get("ollama_url", "")))
        self.model.clear()
        self.model.addItem(str(settings.get("ollama_model", "")))
        self.candidate_models.setText(str(settings.get("translation_candidate_models", "")))
        self.reviewer_model.setText(str(settings.get("localisation_reviewer_model", "")))
        self.translation_consensus.setChecked(bool(settings.get("translation_consensus", False)))
        self.localisation_attempts.setValue(int(settings.get("localisation_attempts", 1)))
        self.custom_prompt.setPlainText(str(settings.get("custom_prompt", "")))
        backend = str(settings.get("backend_path", ""))
        if not backend:
            found = find_backend(settings)
            backend = str(found) if found else ""
        self.backend_path.setText(backend)
        saved_mode = str(settings.get("hardware_mode", "") or "").casefold()
        if saved_mode not in {"auto", "cuda", "low_vram", "cpu"}:
            saved_mode = "auto" if bool(settings.get("gpu", True)) else "cpu"
        self._set_combo_data(self.hardware_mode, saved_mode)
        self.low_vram_cpu_retry.setChecked(bool(settings.get("low_vram_cpu_retry", True)))
        self.low_vram_max_resolution.setValue(int(settings.get("low_vram_max_resolution", 1280)))
        self._hardware_mode_changed()

        self._set_combo_data(self.processing_preset, str(settings.get("ocr_processing_preset", "balanced")))
        self._set_combo_data(self.renderer, str(settings.get("renderer", "manga2eng")))
        self._set_combo_data(self.detector, str(settings.get("detector", "default")))
        self._set_combo_data(self.ocr, str(settings.get("ocr", "48px")))
        self.use_mocr_merge.setChecked(bool(settings.get("use_mocr_merge", False)))
        self.ocr_min_text_length.setValue(int(settings.get("ocr_min_text_length", 0)))
        self.ocr_ignore_bubble.setValue(int(settings.get("ocr_ignore_bubble", 0)))
        self.ocr_probability_threshold.setValue(float(settings.get("ocr_probability_threshold", 0.0)))
        self.det_auto_rotate.setChecked(bool(settings.get("det_auto_rotate", True)))
        self.det_rotate.setChecked(bool(settings.get("det_rotate", False)))
        self.det_gamma_correct.setChecked(bool(settings.get("det_gamma_correct", True)))
        self.det_invert.setChecked(bool(settings.get("det_invert", False)))
        self.force_simple_sort.setChecked(bool(settings.get("force_simple_sort", False)))
        self.detection_size.setValue(int(settings.get("detection_size", 2048)))
        self.text_threshold.setValue(float(settings.get("text_threshold", 0.45)))
        self.box_threshold.setValue(float(settings.get("box_threshold", 0.60)))
        self.unclip_ratio.setValue(float(settings.get("unclip_ratio", 1.8)))
        self._set_combo_data(self.upscale_ratio, int(settings.get("upscale_ratio", 1)))
        self._set_combo_data(self.upscaler, str(settings.get("upscaler", "esrgan")))
        self.revert_upscaling.setChecked(bool(settings.get("revert_upscaling", True)))
        self._set_combo_data(self.colorizer, str(settings.get("colorizer", "none")))
        self.colorization_size.setValue(int(settings.get("colorization_size", 576)))
        self.colorization_denoise_sigma.setValue(int(settings.get("colorization_denoise_sigma", 30)))
        self._set_combo_data(self.inpainter, str(settings.get("inpainter", "lama_large")))
        self.inpainting_size.setValue(int(settings.get("inpainting_size", 2048)))
        self._set_combo_data(self.inpainting_precision, str(settings.get("inpainting_precision", "auto")))
        self.kernel_size.setValue(int(settings.get("kernel_size", 5)))
        self.mask_dilation_offset.setValue(int(settings.get("mask_dilation_offset", 40)))

        self.font_path.setText(str(settings.get("font_path", "")))
        self.language_code.setText(str(settings.get("target_language_code", "ENG")))
        self.language_name.setText(str(settings.get("target_language_name", "English")))
        self.pdf_dpi.setValue(int(settings.get("pdf_dpi", 180)))
        shortcut = str(settings.get("original_compare_shortcut", "Alt+O") or "Alt+O")
        self.original_compare_shortcut.setKeySequence(QKeySequence(shortcut))
        self.original_compare_opacity.setValue(int(settings.get("original_compare_opacity", 100)))
        self.stop_ollama_on_exit.setChecked(bool(settings.get("stop_ollama_on_exit", True)))
        self._selected_profile_code = language_code if language_code in LANGUAGES else "en"
        self._loading_processing_controls = False
        self._processing_controls_changed()
        self._loading_language_controls = False
        self._update_language_profile_label()

    def values(self) -> dict[str, Any]:
        selected_ui_language = str(self.interface_language.currentData() or "en")
        return {
            "ui_language": selected_ui_language,
            "language_profile": selected_ui_language,
            "translation_quality": str(self.translation_quality.currentData() or "automatic"),
            "ollama_url": self.ollama_url.text().strip(),
            "ollama_model": self.model.currentText().strip(),
            "localisation_model": self.model.currentText().strip(),
            "translation_candidate_models": self.candidate_models.text().strip(),
            "localisation_reviewer_model": self.reviewer_model.text().strip(),
            "translation_consensus": self.translation_consensus.isChecked(),
            "localisation_attempts": self.localisation_attempts.value(),
            "custom_prompt": self.custom_prompt.toPlainText().strip(),
            "backend_path": self.backend_path.text().strip(),
            "hardware_mode": str(self.hardware_mode.currentData() or "auto"),
            "gpu": str(self.hardware_mode.currentData() or "auto") != "cpu",
            "low_vram_cpu_retry": self.low_vram_cpu_retry.isChecked(),
            "low_vram_max_resolution": self.low_vram_max_resolution.value(),
            "ocr_processing_preset": str(self.processing_preset.currentData() or "custom"),
            "renderer": str(self.renderer.currentData() or "manga2eng"),
            "detector": str(self.detector.currentData() or "default"),
            "ocr": str(self.ocr.currentData() or "48px"),
            "use_mocr_merge": self.use_mocr_merge.isChecked(),
            "ocr_min_text_length": self.ocr_min_text_length.value(),
            "ocr_ignore_bubble": self.ocr_ignore_bubble.value(),
            "ocr_probability_threshold": self.ocr_probability_threshold.value(),
            "det_auto_rotate": self.det_auto_rotate.isChecked(),
            "det_rotate": self.det_rotate.isChecked(),
            "det_gamma_correct": self.det_gamma_correct.isChecked(),
            "det_invert": self.det_invert.isChecked(),
            "force_simple_sort": self.force_simple_sort.isChecked(),
            "detection_size": self.detection_size.value(),
            "text_threshold": self.text_threshold.value(),
            "box_threshold": self.box_threshold.value(),
            "unclip_ratio": self.unclip_ratio.value(),
            "upscale_ratio": int(self.upscale_ratio.currentData() or 1),
            "upscaler": str(self.upscaler.currentData() or "esrgan"),
            "revert_upscaling": self.revert_upscaling.isChecked(),
            "colorizer": str(self.colorizer.currentData() or "none"),
            "colorization_size": self.colorization_size.value(),
            "colorization_denoise_sigma": self.colorization_denoise_sigma.value(),
            "inpainter": str(self.inpainter.currentData() or "lama_large"),
            "inpainting_size": self.inpainting_size.value(),
            "inpainting_precision": str(self.inpainting_precision.currentData() or "auto"),
            "kernel_size": self.kernel_size.value(),
            "mask_dilation_offset": self.mask_dilation_offset.value(),
            "output_render_mode": "raw",
            "font_path": self.font_path.text().strip(),
            "box_aware_repair": False,
            "box_repair_retranslate": False,
            "quality_force_box_rewrite": False,
            "quality_auto_fix_attempts": 0,
            "target_language_code": self.language_code.text().strip().upper() or "ENG",
            "target_language_name": self.language_name.text().strip() or "English",
            "pdf_dpi": self.pdf_dpi.value(),
            "original_compare_shortcut": self.original_compare_shortcut.keySequence().toString(
                QKeySequence.SequenceFormat.PortableText
            ) or "Alt+O",
            "original_compare_opacity": self.original_compare_opacity.value(),
            "stop_ollama_on_exit": self.stop_ollama_on_exit.isChecked(),
        }

    def _processing_value_changed(self, *_args: Any) -> None:
        if not self._loading_processing_controls:
            self._loading_processing_controls = True
            self._set_combo_data(self.processing_preset, "custom")
            self._loading_processing_controls = False
        self._processing_controls_changed()

    def _processing_controls_changed(self) -> None:
        ocr = str(self.ocr.currentData() or "48px")
        upscale_enabled = int(self.upscale_ratio.currentData() or 1) > 1
        inpainter = str(self.inpainter.currentData() or "lama_large")
        colour_enabled = str(self.colorizer.currentData() or "none") == "mc2"
        self.use_mocr_merge.setEnabled(ocr == "mocr")
        self.upscaler.setEnabled(upscale_enabled)
        self.revert_upscaling.setEnabled(upscale_enabled)
        inpaint_enabled = inpainter not in {"none", "original"}
        self.inpainting_size.setEnabled(inpaint_enabled)
        self.inpainting_precision.setEnabled(inpaint_enabled)
        self.kernel_size.setEnabled(inpainter != "original")
        self.mask_dilation_offset.setEnabled(inpainter != "original")
        self.colorization_size.setEnabled(colour_enabled)
        self.colorization_denoise_sigma.setEnabled(colour_enabled)
        descriptions = {
            "balanced": "Recommended default: neural manga detection, 48 px OCR, automatic orientation and LaMa cleanup without altering the final page size.",
            "manga_accuracy": "Prioritises Japanese manga OCR, furigana and split-bubble recognition. It uses more memory and is slower.",
            "difficult_scan": "For faint, small or compressed pages: 2× pre-OCR restoration, lower detection thresholds and larger working images.",
            "fast": "Reduces OCR and inpainting resolution for low-memory systems and faster batch work.",
            "custom": "Custom settings are active. Use the preset selector and Apply preset to restore a tested profile.",
        }
        preset = str(self.processing_preset.currentData() or "custom")
        message = descriptions.get(preset, descriptions["custom"])
        detector = str(self.detector.currentData() or "default")
        if detector == "craft":
            message += " CRAFT is intended for general scene text and is not recommended for ordinary manga pages."
        elif detector == "none":
            message += " Automatic text detection is disabled; use this only for a deliberately detector-free workflow."
        if int(self.upscale_ratio.currentData() or 1) > 1:
            message += " Upscaling increases memory use and first-use model downloads."
        if str(self.colorizer.currentData() or "none") == "mc2":
            message += " Colourisation changes the artwork and is separate from translation quality."
        self.processing_help.setText(message)

    def _apply_processing_preset(self, *_args: Any) -> None:
        preset = str(self.processing_preset.currentData() or "balanced")
        if preset == "custom":
            self._processing_controls_changed()
            return
        profiles: dict[str, dict[str, Any]] = {
            "balanced": {
                "detector": "default", "ocr": "48px", "use_mocr_merge": False,
                "ocr_min_text_length": 0, "ocr_ignore_bubble": 0, "ocr_probability_threshold": 0.0,
                "det_auto_rotate": True, "det_rotate": False, "det_gamma_correct": True, "det_invert": False,
                "force_simple_sort": False, "detection_size": 2048, "text_threshold": 0.45,
                "box_threshold": 0.60, "unclip_ratio": 1.8, "upscale_ratio": 1,
                "upscaler": "esrgan", "revert_upscaling": True, "colorizer": "none",
                "inpainter": "lama_large", "inpainting_size": 2048, "inpainting_precision": "auto",
                "kernel_size": 5, "mask_dilation_offset": 40,
            },
            "manga_accuracy": {
                "detector": "ctd", "ocr": "mocr", "use_mocr_merge": True,
                "ocr_min_text_length": 0, "ocr_ignore_bubble": 0, "ocr_probability_threshold": 0.0,
                "det_auto_rotate": True, "det_rotate": True, "det_gamma_correct": True, "det_invert": False,
                "force_simple_sort": False, "detection_size": 2560, "text_threshold": 0.35,
                "box_threshold": 0.50, "unclip_ratio": 2.1, "upscale_ratio": 1,
                "upscaler": "esrgan", "revert_upscaling": True, "colorizer": "none",
                "inpainter": "lama_large", "inpainting_size": 2560, "inpainting_precision": "auto",
                "kernel_size": 5, "mask_dilation_offset": 42,
            },
            "difficult_scan": {
                "detector": "ctd", "ocr": "mocr", "use_mocr_merge": True,
                "ocr_min_text_length": 0, "ocr_ignore_bubble": 0, "ocr_probability_threshold": 0.0,
                "det_auto_rotate": True, "det_rotate": True, "det_gamma_correct": True, "det_invert": False,
                "force_simple_sort": False, "detection_size": 2560, "text_threshold": 0.30,
                "box_threshold": 0.45, "unclip_ratio": 2.2, "upscale_ratio": 2,
                "upscaler": "esrgan", "revert_upscaling": True, "colorizer": "none",
                "inpainter": "lama_large", "inpainting_size": 2560, "inpainting_precision": "auto",
                "kernel_size": 7, "mask_dilation_offset": 46,
            },
            "fast": {
                "detector": "default", "ocr": "32px", "use_mocr_merge": False,
                "ocr_min_text_length": 0, "ocr_ignore_bubble": 0, "ocr_probability_threshold": 0.0,
                "det_auto_rotate": False, "det_rotate": False, "det_gamma_correct": False, "det_invert": False,
                "force_simple_sort": False, "detection_size": 1536, "text_threshold": 0.50,
                "box_threshold": 0.65, "unclip_ratio": 1.6, "upscale_ratio": 1,
                "upscaler": "esrgan", "revert_upscaling": True, "colorizer": "none",
                "inpainter": "lama_mpe", "inpainting_size": 1536, "inpainting_precision": "auto",
                "kernel_size": 3, "mask_dilation_offset": 34,
            },
        }
        profile = profiles[preset]
        self._loading_processing_controls = True
        try:
            for name in ("detector", "ocr", "upscaler", "colorizer", "inpainter", "inpainting_precision"):
                self._set_combo_data(getattr(self, name), profile[name])
            self._set_combo_data(self.upscale_ratio, profile["upscale_ratio"])
            for name in (
                "use_mocr_merge", "det_auto_rotate", "det_rotate", "det_gamma_correct",
                "det_invert", "force_simple_sort", "revert_upscaling",
            ):
                getattr(self, name).setChecked(bool(profile[name]))
            for name in (
                "ocr_min_text_length", "ocr_ignore_bubble", "detection_size", "inpainting_size",
                "kernel_size", "mask_dilation_offset",
            ):
                getattr(self, name).setValue(int(profile[name]))
            for name in ("ocr_probability_threshold", "text_threshold", "box_threshold", "unclip_ratio"):
                getattr(self, name).setValue(float(profile[name]))
        finally:
            self._loading_processing_controls = False
        self._set_combo_data(self.processing_preset, preset)
        self._processing_controls_changed()
        self.status_message.emit(f"Applied the {self.processing_preset.currentText()} OCR and image-processing preset.")


    def _translation_quality_changed(self) -> None:
        mode = str(self.translation_quality.currentData() or "automatic")
        descriptions = {
            "automatic": (
                "Recommended. Uses balanced OCR and inpainting settings, one contextual translation path and the backend's untouched raw render."
            ),
            "advanced": (
                "Uses larger text-detection and inpainting working sizes for difficult pages. The final page is still the untouched raw backend render, with no second box rewrite."
            ),
            "balanced": (
                "Uses contextual translation at practical working sizes and saves the backend render directly. Recommended for most systems."
            ),
            "stable": (
                "Uses the simplest proven translation prompt and preserves the backend render directly. Useful for troubleshooting or model comparisons."
            ),
        }
        self.translation_quality_help.setText(descriptions.get(mode, descriptions["automatic"]))

    def _hardware_mode_changed(self) -> None:
        mode = str(self.hardware_mode.currentData() or "auto")
        descriptions = {
            "auto": "Recommended: Torii Kado uses NVIDIA CUDA when it is actually available, otherwise it runs fully on the CPU.",
            "cuda": "For NVIDIA GPUs with a compatible CUDA PyTorch build. Fastest, but uses the most VRAM.",
            "low_vram": "Uses limited GPU acceleration, lower working resolution and system-RAM/CPU fallback. Best for 4–8 GB VRAM systems.",
            "cpu": "Disables CUDA and runs OCR, inpainting and rendering on the CPU. Works with AMD, Intel integrated graphics and computers without a dedicated GPU.",
        }
        self.hardware_help.setText(descriptions.get(mode, descriptions["auto"]))
        low = mode == "low_vram"
        self.low_vram_cpu_retry.setEnabled(low or mode == "auto")
        self.low_vram_max_resolution.setEnabled(low)

    def _update_language_profile_label(self) -> None:
        item = language_profile(str(self.interface_language.currentData() or "en"))
        self.language_profile_label.setText(
            f"{item.target_name} ({item.target_code})  •  {item.recommended_model}"
        )
        if hasattr(self, "pull_command"):
            self.pull_command.setPlaceholderText(f"ollama pull {item.recommended_model}")

    def _language_selection_changed(self) -> None:
        code = str(self.interface_language.currentData() or "en")
        item = language_profile(code)
        previous_item = language_profile(self._selected_profile_code)
        self._update_language_profile_label()
        if self._loading_language_controls:
            self._selected_profile_code = code
            return
        current_model = self.model.currentText().strip() if hasattr(self, "model") else ""
        self.language_code.setText(item.target_code)
        self.language_name.setText(item.target_name)
        self.custom_prompt.setPlainText(language_prompt(code))
        # Follow the recommendation automatically only when the model field was
        # empty or was still using the previous language's recommendation.
        if not current_model or current_model == previous_item.recommended_model:
            self.model.setEditText(item.recommended_model)
        self._selected_profile_code = code

    def _use_recommended_model(self) -> None:
        item = language_profile(str(self.interface_language.currentData() or "en"))
        self.model.setEditText(item.recommended_model)
        self.pull_command.setText(item.recommended_model)
        self.status_message.emit(f"Recommended model selected: {item.recommended_model}")

    def focus_language_control(self) -> None:
        self.scroll.ensureWidgetVisible(self.language_group, 24, 24)
        self.interface_language.setFocus(Qt.FocusReason.OtherFocusReason)
        self._language_attention_remaining = 9
        self._pulse_language_attention()
        QTimer.singleShot(80, lambda: self.scroll.ensureWidgetVisible(self.language_group, 24, 24))

    def _pulse_language_attention(self) -> None:
        active = self._language_attention_remaining > 0 and self._language_attention_remaining % 2 == 1
        for widget in (self.language_group, self.interface_language):
            widget.setProperty("languageAttention", active)
            widget.style().unpolish(widget)
            widget.style().polish(widget)
            widget.update()
        self._language_attention_remaining -= 1
        if self._language_attention_remaining >= 0:
            QTimer.singleShot(260, self._pulse_language_attention)

    def save(self) -> None:
        previous = load_settings()
        values = self.values()
        selected_code = str(values.get("ui_language", "en"))
        item = language_profile(selected_code)
        values.update({
            "target_language_code": item.target_code,
            "target_language_name": item.target_name,
            "translation_model_config": item.model_config,
        })
        if not str(values.get("custom_prompt", "")).strip():
            values["custom_prompt"] = language_prompt(selected_code)
        if not str(values.get("ollama_model", "")).strip():
            values["ollama_model"] = item.recommended_model
        saved = save_settings(previous | values)
        self.settings_saved.emit(saved)
        self.status_message.emit("Local AI settings saved.")

    def browse_backend(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose manga-image-translator folder", self.backend_path.text())
        if folder:
            self.backend_path.setText(folder)

    def browse_font(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose font", self.font_path.text(), "Font files (*.ttf *.otf)")
        if path:
            self.font_path.setText(path)

    @staticmethod
    def _model_from_pull_command(raw: str) -> str:
        value = raw.strip()
        match = re.match(r'^(?:["\']?ollama(?:\.exe)?["\']?\s+)?pull\s+(.+?)\s*$', value, re.IGNORECASE)
        if match:
            value = match.group(1).strip()
        value = value.strip().strip('"').strip("'")
        if not value:
            raise ValueError("Enter an Ollama model name or an 'ollama pull MODEL' command.")
        if any(character.isspace() for character in value):
            raise ValueError("The model name must be a single Ollama model identifier without spaces.")
        if any(character in value for character in ";&|<>"):
            raise ValueError("The model name contains unsupported command characters.")
        return value

    @staticmethod
    def _find_ollama_executable() -> str:
        candidates = [shutil.which("ollama"), shutil.which("ollama.exe")]
        local = os.environ.get("LOCALAPPDATA", "")
        program_files = os.environ.get("ProgramFiles", "")
        user_profile = os.environ.get("USERPROFILE", "")
        if local:
            candidates.extend([
                str(Path(local) / "Programs" / "Ollama" / "ollama.exe"),
                str(Path(local) / "Ollama" / "ollama.exe"),
            ])
        if program_files:
            candidates.append(str(Path(program_files) / "Ollama" / "ollama.exe"))
        if user_profile:
            candidates.append(str(Path(user_profile) / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"))
        for candidate in candidates:
            if candidate and Path(candidate).is_file():
                return str(Path(candidate))
        raise RuntimeError("Ollama was not found. Install Ollama first, or restart Windows after installing it so ollama.exe is available.")

    def pull_model(self) -> None:
        if self._pull_worker is not None:
            return
        try:
            model_name = self._model_from_pull_command(self.pull_command.text())
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Ollama command", str(exc))
            return

        self.pull_button.setEnabled(False)
        self.refresh_models.setEnabled(False)
        self.pull_status.setText(f"Downloading {model_name}… Large models can take several minutes.")

        def operation() -> dict[str, str]:
            executable = self._find_ollama_executable()
            try:
                completed = subprocess.run(
                    [executable, "pull", model_name],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=7200,
                    **hidden_subprocess_kwargs(),
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"Downloading {model_name} timed out after two hours.") from exc
            output = "\n".join(part.strip() for part in [completed.stdout, completed.stderr] if part and part.strip())
            LOGS_ROOT.mkdir(parents=True, exist_ok=True)
            (LOGS_ROOT / "ollama-pull.log").write_text(
                f"Command: {executable} pull {model_name}\nExit code: {completed.returncode}\n\n{output}\n",
                encoding="utf-8",
                errors="replace",
            )
            if completed.returncode != 0:
                tail = output[-3500:] if output else "Ollama returned no error details."
                raise RuntimeError(f"Ollama could not install {model_name}.\n\n{tail}")
            return {"model": model_name, "output": output}

        worker = FunctionWorker(operation)
        self._pull_worker = worker

        def installed(result: object) -> None:
            payload = result if isinstance(result, dict) else {}
            installed_model = str(payload.get("model", model_name))
            if self.model.findText(installed_model) < 0:
                self.model.addItem(installed_model)
            self.model.setCurrentText(installed_model)
            self.pull_command.clear()
            saved = save_settings(load_settings() | self.values())
            self.settings_saved.emit(saved)
            self.pull_status.setText(f"Installed and selected: {installed_model}")
            self.status_message.emit(f"Ollama model installed and selected: {installed_model}")

        def failed(message: str, trace: str) -> None:
            LOGS_ROOT.mkdir(parents=True, exist_ok=True)
            (LOGS_ROOT / "ollama-pull-error.log").write_text(trace, encoding="utf-8", errors="replace")
            self.pull_status.setText("Model installation failed. See the error message or Diagnostics logs.")
            QMessageBox.critical(self, "Ollama model installation failed", message)

        def finished() -> None:
            self._pull_worker = None
            self.pull_button.setEnabled(True)
            self.refresh_models.setEnabled(True)

        worker.signals.result.connect(installed)
        worker.signals.error.connect(failed)
        worker.signals.finished.connect(finished)
        self.thread_pool.start(worker)

    def benchmark_models(self) -> None:
        if self._benchmark_worker is not None:
            return
        current = self.model.currentText().strip()
        configured = [current]
        configured.extend(
            value.strip() for value in re.split(r"[,;\n]+", self.candidate_models.text()) if value.strip()
        )
        # Use every model currently visible after Refresh, while limiting the
        # test to four so a benchmark cannot accidentally run all night.
        configured.extend(self.model.itemText(index).strip() for index in range(self.model.count()))
        configured = list(dict.fromkeys(value for value in configured if value))[:4]
        self.benchmark_button.setEnabled(False)
        self.refresh_models.setEnabled(False)
        self.benchmark_status.setText("Running translation and safety checks… This may take several minutes.")

        def operation() -> dict[str, Any]:
            report = run_model_benchmark(
                base_url=self.ollama_url.text().strip(),
                models=configured or None,
                target_language=self.language_name.text().strip() or "English",
                target_code=self.language_code.text().strip().upper() or "ENG",
                hardware_mode=str(self.hardware_mode.currentData() or "auto"),
                timeout=180.0,
                maximum_models=4,
            )
            LOGS_ROOT.mkdir(parents=True, exist_ok=True)
            save_benchmark_report(
                report,
                LOGS_ROOT / "model-benchmark.json",
                LOGS_ROOT / "model-benchmark.txt",
            )
            return report

        worker = FunctionWorker(operation)
        self._benchmark_worker = worker

        def applied(result: object) -> None:
            report = result if isinstance(result, dict) else {}
            best = str(report.get("best_model", "") or "")
            rows = report.get("results", []) if isinstance(report.get("results", []), list) else []
            top = rows[0] if rows and isinstance(rows[0], dict) else {}
            if best:
                if self.model.findText(best) < 0:
                    self.model.addItem(best)
                self.model.setCurrentText(best)
                alternatives = [str(row.get("model", "")) for row in rows[1:] if isinstance(row, dict) and row.get("model")]
                self.candidate_models.setText(", ".join(alternatives))
                self.reviewer_model.setText(best)
                saved = save_settings(load_settings() | self.values())
                self.settings_saved.emit(saved)
            self.benchmark_status.setText(
                f"Best: {best or 'none'} — {top.get('score', 0)}/100, "
                f"{top.get('passed', 0)}/{top.get('total', 0)} cases passed. Full report saved in Diagnostics logs."
            )
            self.status_message.emit(f"Model benchmark complete. Selected {best}." if best else "Model benchmark completed without a valid winner.")

        def failed(message: str, trace: str) -> None:
            LOGS_ROOT.mkdir(parents=True, exist_ok=True)
            (LOGS_ROOT / "model-benchmark-error.log").write_text(trace, encoding="utf-8", errors="replace")
            self.benchmark_status.setText("Benchmark failed. Refresh models and confirm Ollama is running.")
            QMessageBox.warning(self, "Model benchmark failed", message)

        def finished() -> None:
            self._benchmark_worker = None
            self.benchmark_button.setEnabled(True)
            self.refresh_models.setEnabled(True)

        worker.signals.result.connect(applied)
        worker.signals.error.connect(failed)
        worker.signals.finished.connect(finished)
        self.thread_pool.start(worker)

    def load_models(self) -> None:
        self.refresh_models.setEnabled(False)
        current = self.model.currentText()
        worker = make_models_worker(self.ollama_url.text().strip())

        def apply(models: object) -> None:
            self.model.clear()
            for model in models if isinstance(models, list) else []:
                self.model.addItem(str(model))
            if self.model.findText(current) < 0 and current:
                self.model.insertItem(0, current)
            self.model.setCurrentText(current)
            self.status_message.emit(f"Found {self.model.count()} local Ollama model(s).")

        worker.signals.result.connect(apply)
        worker.signals.error.connect(lambda message, trace: QMessageBox.warning(self, "Ollama unavailable", message))
        worker.signals.finished.connect(lambda: self.refresh_models.setEnabled(True))
        self.thread_pool.start(worker)


class DiagnosticsPage(QWidget):
    status_message = Signal(str)

    def __init__(self, thread_pool: QThreadPool, settings_provider, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.thread_pool = thread_pool
        self.settings_provider = settings_provider
        root = QVBoxLayout(self)
        title = QLabel("Diagnostics")
        title.setObjectName("SectionTitle")
        root.addWidget(title)
        subtitle = QLabel("Check the local backend, Ollama, GPU and storage paths without sending information online.")
        subtitle.setProperty("muted", True)
        root.addWidget(subtitle)
        buttons = QHBoxLayout()
        self.run_button = QPushButton("Run diagnostics")
        self.run_button.setProperty("primary", True)
        self.run_button.clicked.connect(self.run)
        buttons.addWidget(self.run_button)
        open_data = QPushButton("Open application data")
        open_data.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(DATA_ROOT))))
        buttons.addWidget(open_data)
        open_logs = QPushButton("Open logs")
        open_logs.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(LOGS_ROOT))))
        buttons.addWidget(open_logs)
        buttons.addStretch(1)
        root.addLayout(buttons)
        self.output = QTextEdit()
        self.output.setReadOnly(True)
        self.output.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        root.addWidget(self.output, 1)
        self.output.setPlainText("Press Run diagnostics to check the local installation.")

    def run(self) -> None:
        self.run_button.setEnabled(False)
        settings = self.settings_provider()

        def operation() -> str:
            lines = [
                f"Torii Kado Stable: {__version__}",
                f"Python: {sys.version.split()[0]} ({sys.executable})",
                f"Operating system: {platform.platform()}",
                f"Application data: {DATA_ROOT}",
                f"Projects: {PROJECTS_ROOT}",
            ]
            backend = find_backend(settings)
            lines.append(f"Manga backend: {backend or 'NOT FOUND'}")
            extractors = available_archive_extractors()
            lines.append("RAR/CBR support: " + (", ".join(extractors) if extractors else "NO EXTRACTOR FOUND"))
            try:
                DATA_ROOT.mkdir(parents=True, exist_ok=True)
                probe = DATA_ROOT / ".torii-write-test"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink(missing_ok=True)
                lines.append("Application data: writable")
            except Exception as exc:
                lines.append(f"Application data write test failed: {exc}")
            try:
                import torch

                lines.append(f"PyTorch: {torch.__version__}")
                lines.append(f"CUDA available: {torch.cuda.is_available()}")
                if torch.cuda.is_available():
                    lines.append(f"GPU: {torch.cuda.get_device_name(0)}")
            except Exception as exc:
                lines.append(f"PyTorch check failed: {exc}")
            try:
                checks = translation_preflight(settings, clean_only=False)
                lines.append("Translation preflight: PASS")
                lines.extend(f"  - {item}" for item in checks)
            except Exception as exc:
                lines.append("Translation preflight: FAIL")
                lines.append(f"  {exc}")
            projects = PROJECTS.list()
            failed_pages = sum(1 for project in projects for page in project.pages if page.status == "failed")
            lines.append(f"Local projects: {len(projects)} ({failed_pages} failed page(s) awaiting retry)")
            return "\n".join(lines)

        worker = FunctionWorker(operation)
        worker.signals.result.connect(lambda result: self.output.setPlainText(str(result)))
        worker.signals.error.connect(lambda message, trace: self.output.setPlainText(message + "\n\n" + trace))
        worker.signals.finished.connect(lambda: self.run_button.setEnabled(True))
        self.thread_pool.start(worker)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"Torii Kado Stable {__version__}")
        self.setMinimumSize(640, 420)
        self.resize(bounded_window_size(QSize(1600, 980), QSize(640, 420)))
        icon = Path(__file__).resolve().parents[2] / "assets" / "app-icon.ico"
        if icon.exists():
            self.setWindowIcon(QIcon(str(icon)))
        self.thread_pool = QThreadPool.globalInstance()
        self._settings = load_settings()
        self._project_worker: FunctionWorker | None = None

        central = QWidget()
        self.central_content = central
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        sidebar = QFrame()
        self.sidebar = sidebar
        sidebar.setObjectName("Sidebar")
        sidebar.setMinimumWidth(150)
        sidebar.setMaximumWidth(235)
        side = QVBoxLayout(sidebar)
        self.sidebar_layout = side
        side.setContentsMargins(18, 22, 18, 18)
        logo = QLabel()
        self.logo_label = logo
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo_path = Path(__file__).resolve().parents[2] / "assets" / "app-icon.png"
        if logo_path.exists():
            logo_pixmap = QPixmap(str(logo_path))
            if not logo_pixmap.isNull():
                logo.setPixmap(
                    logo_pixmap.scaled(112, 112, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                )
                side.addWidget(logo)
        app_title = QLabel("Torii Kado")
        self.app_title_label = app_title
        app_title.setObjectName("AppTitle")
        side.addWidget(app_title)
        version = QLabel(f"Regression-tested • v{__version__}")
        self.version_label = version
        version.setProperty("muted", True)
        side.addWidget(version)
        side.addSpacing(14)
        self.quick_new_button = QPushButton("＋ New manga project")
        self.quick_new_button.setProperty("primary", True)
        self.quick_new_button.setToolTip("Create another manga project. Finish or cancel a running translation first.")
        self.quick_new_button.clicked.connect(self.create_project)
        side.addWidget(self.quick_new_button)
        side.addSpacing(14)

        self.nav_buttons: list[QPushButton] = []
        for label, index in [
            ("Manga Library", 0),
            ("Current Project", 1),
            ("Text Translator", 2),
            ("Settings", 3),
            ("Diagnostics", 4),
        ]:
            button = QPushButton(label)
            button.setProperty("nav", True)
            button.clicked.connect(lambda checked=False, i=index: self.navigate(i))
            side.addWidget(button)
            self.nav_buttons.append(button)
        self.nav_buttons[1].setEnabled(False)
        side.addStretch(1)
        self.language_button = QPushButton()
        self.language_button.setProperty("primary", True)
        self.language_button.setProperty("i18n_skip", True)
        self.language_button.setMinimumHeight(42)
        self.language_button.clicked.connect(self.open_language_settings)
        side.addWidget(self.language_button)
        side.addSpacing(8)
        self._language_cycle_words = [item.rotating_word for item in LANGUAGES.values()]
        self._language_cycle_index = -1
        self._language_cycle_timer = QTimer(self)
        self._language_cycle_timer.setInterval(2100)
        self._language_cycle_timer.timeout.connect(self._rotate_language_button)
        self._language_cycle_timer.start()
        self._rotate_language_button()
        privacy = QLabel("LOCAL ONLY\nNo cloud account required")
        self.privacy_label = privacy
        privacy.setAlignment(Qt.AlignmentFlag.AlignCenter)
        privacy.setProperty("muted", True)
        side.addWidget(privacy)
        layout.addWidget(sidebar)

        self.stack = QStackedWidget()
        self.library = LibraryPage()
        self.project_page = ProjectPage(self.thread_pool, self.settings)
        self.text_page = TextTranslationPage(self.thread_pool, self.settings)
        self.settings_page = SettingsPage(self.thread_pool)
        self.diagnostics = DiagnosticsPage(self.thread_pool, self.settings)
        self.page_wrappers: list[QWidget] = []
        for page in (self.library, self.project_page, self.text_page, self.settings_page, self.diagnostics):
            wrapper = QWidget()
            wrapper_layout = QVBoxLayout(wrapper)
            wrapper_layout.setContentsMargins(24, 20, 24, 18)
            wrapper_layout.addWidget(page)
            self.stack.addWidget(wrapper)
            self.page_wrappers.append(wrapper)

        self.content_container = QWidget()
        content_layout = QVBoxLayout(self.content_container)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)

        self.compact_nav = QFrame()
        self.compact_nav.setObjectName("CompactNav")
        compact_row = QHBoxLayout(self.compact_nav)
        compact_row.setContentsMargins(8, 6, 8, 6)
        self.compact_page_selector = QComboBox()
        self.compact_page_selector.addItems([
            "Manga Library",
            "Current Project",
            "Text Translator",
            "Settings",
            "Diagnostics",
        ])
        self.compact_page_selector.currentIndexChanged.connect(self.navigate)
        compact_row.addWidget(self.compact_page_selector, 1)
        self.compact_new_button = QPushButton("＋ New")
        self.compact_new_button.setProperty("primary", True)
        self.compact_new_button.clicked.connect(self.create_project)
        compact_row.addWidget(self.compact_new_button)
        self.compact_language_button = QPushButton("🌐 Language")
        self.compact_language_button.clicked.connect(self.open_language_settings)
        compact_row.addWidget(self.compact_language_button)
        self.compact_nav.hide()
        content_layout.addWidget(self.compact_nav)
        content_layout.addWidget(self.stack, 1)
        layout.addWidget(self.content_container, 1)
        self.setCentralWidget(central)

        self.library.create_project.connect(self.create_project)
        self.library.open_project.connect(self.open_project)
        self.library.delete_project.connect(self.delete_project)
        self.project_page.back_requested.connect(lambda: self.navigate(0))
        self.project_page.project_deleted.connect(self.project_deleted)
        self.project_page.status_message.connect(self.show_status)
        self.text_page.status_message.connect(self.show_status)
        self.settings_page.status_message.connect(self.show_status)
        self.settings_page.settings_saved.connect(self.settings_updated)
        self.diagnostics.status_message.connect(self.show_status)

        status = QStatusBar()
        self.setStatusBar(status)
        self.show_status("Ready — all manga data stays on this computer.")
        self._update_language_button_tooltip()
        self.navigate(0)
        manager = i18n_manager()
        if manager is not None:
            QTimer.singleShot(0, lambda: manager.refresh_all(force=True))
        QTimer.singleShot(0, self._apply_responsive_layout)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        self._apply_responsive_layout()
        super().resizeEvent(event)

    def _apply_responsive_layout(self) -> None:
        """Adapt navigation, margins and decorative elements to logical size."""

        width = max(1, self.width())
        height = max(1, self.height())
        # Use the top navigation on logical laptop widths. A 1366px panel at
        # 125–150% Windows scaling often exposes only 910–1090 logical pixels;
        # a fixed sidebar would take too much of the manga editor at that size.
        ultra_compact = width < 1100
        compact = width < 1360

        if self.central_content.property("compactUi") != compact:
            self.central_content.setProperty("compactUi", compact)
            self.central_content.style().unpolish(self.central_content)
            self.central_content.style().polish(self.central_content)
            self.central_content.update()

        self.sidebar.setVisible(not ultra_compact)
        self.compact_nav.setVisible(ultra_compact)

        if not ultra_compact:
            sidebar_width = 174 if compact else 235
            self.sidebar.setMinimumWidth(sidebar_width)
            self.sidebar.setMaximumWidth(sidebar_width)
            margin = 12 if compact else 18
            top_margin = 12 if compact else 22
            self.sidebar_layout.setContentsMargins(margin, top_margin, margin, margin)

        show_brand_art = not compact and height >= 700
        self.logo_label.setVisible(show_brand_art and self.logo_label.pixmap() is not None)
        self.version_label.setVisible(not compact and height >= 590)
        self.privacy_label.setVisible(not compact and height >= 650)
        self.app_title_label.setVisible(not ultra_compact)
        self.quick_new_button.setText("＋ New project" if compact else "＋ New manga project")

        page_margin_x = 8 if ultra_compact else (14 if compact else 24)
        page_margin_y = 8 if height < 650 else (12 if compact else 20)
        for wrapper in self.page_wrappers:
            wrapper.layout().setContentsMargins(page_margin_x, page_margin_y, page_margin_x, max(8, page_margin_y - 2))

    def _rotate_language_button(self) -> None:
        if not self._language_cycle_words:
            return
        self._language_cycle_index = (self._language_cycle_index + 1) % len(self._language_cycle_words)
        self.language_button.setText(f"🌐  {self._language_cycle_words[self._language_cycle_index]}")
        self._update_language_button_tooltip()

    def _update_language_button_tooltip(self) -> None:
        item = language_profile(str(self._settings.get("ui_language", current_language())))
        tooltip = (
            f"Current: {item.native_name} — {item.english_name}\n"
            f"Translation target: {item.target_name} ({item.target_code})"
        )
        self.language_button.setToolTip(tooltip)
        if hasattr(self, "compact_language_button"):
            self.compact_language_button.setToolTip(tooltip)

    def open_language_settings(self) -> None:
        self.navigate(3)
        self.settings_page.load()
        QTimer.singleShot(0, self.settings_page.focus_language_control)
        self.show_status("Language settings opened — choose a language, then save the settings.")

    def settings(self) -> dict[str, Any]:
        return dict(self._settings)

    def settings_updated(self, settings: dict) -> None:
        old_language = str(self._settings.get("ui_language", "en"))
        new_language = str(settings.get("ui_language", old_language))
        if new_language not in LANGUAGES:
            new_language = "en"
        item = language_profile(new_language)
        settings = dict(settings)
        settings.update({
            "ui_language": new_language,
            "language_profile": new_language,
            "target_language_code": item.target_code,
            "target_language_name": item.target_name,
            "translation_model_config": item.model_config,
        })
        if not str(settings.get("custom_prompt", "")).strip():
            settings["custom_prompt"] = language_prompt(new_language)
        if not str(settings.get("ollama_model", "")).strip():
            settings["ollama_model"] = item.recommended_model
        settings = save_settings(settings)
        self._settings = settings
        # Always reapply the language, including English. The i18n manager now
        # restores source strings first, so returning to English cannot leave
        # labels from the previous language behind.
        set_ui_language(new_language)
        self.text_page.set_target_language(item.target_name)
        self.settings_page.load()
        # Loading settings can repopulate dynamic controls after the first
        # language pass. Reapply immediately and once after Qt processes the
        # load events so every visible label changes on the same Save click.
        manager = i18n_manager()
        if manager is not None:
            manager.refresh_all(force=True)
            QTimer.singleShot(0, lambda: manager.refresh_all(force=True))
        self._update_language_button_tooltip()
        self.project_page.update_compare_shortcut()

    def show_status(self, message: str) -> None:
        self.statusBar().showMessage(message, 8000)

    def navigate(self, index: int) -> None:
        if index == 1 and not self.project_page.project:
            index = 0
        self.stack.setCurrentIndex(index)
        self.compact_page_selector.blockSignals(True)
        self.compact_page_selector.setCurrentIndex(index)
        self.compact_page_selector.blockSignals(False)
        for button_index, button in enumerate(self.nav_buttons):
            button.setProperty("active", button_index == index)
            button.style().unpolish(button)
            button.style().polish(button)
        if index == 0:
            self.library.refresh()
            self.library.new_button.setEnabled(self._project_worker is None)
            self.quick_new_button.setEnabled(self._project_worker is None)
            self.compact_new_button.setEnabled(self._project_worker is None)
        elif index == 4:
            self.diagnostics.run()

    def create_project(self) -> None:
        if self._project_worker is not None:
            QMessageBox.information(self, "Manga import in progress", "The previous manga is still being imported. Please wait for that import to finish.")
            return
        if self.project_page.translation_worker is not None:
            QMessageBox.information(
                self,
                "Translation still running",
                "Finish or cancel the current manga translation before creating another project. This prevents two large AI jobs from competing for GPU memory.",
            )
            return
        dialog = NewProjectDialog(self._settings, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        values = dialog.values()
        source = Path(values.pop("folder"))
        self.library.new_button.setEnabled(False)
        self.quick_new_button.setEnabled(False)
        self.compact_new_button.setEnabled(False)
        self.show_status("Importing manga pages into a new local project…")
        worker = make_project_worker(source, values, self._settings)
        self._project_worker = worker

        def created(result: object) -> None:
            if not isinstance(result, ProjectManifest):
                return
            self.library.refresh()
            self.open_project(result.id)
            QTimer.singleShot(250, self.project_page.start_translation)

        def failed(message: str, traceback_text: str) -> None:
            self.worker_error(message, traceback_text)

        def finished() -> None:
            self._project_worker = None
            self.library.new_button.setEnabled(True)
            self.quick_new_button.setEnabled(True)
            self.compact_new_button.setEnabled(True)

        worker.signals.progress.connect(lambda _value, message: self.show_status(message))
        worker.signals.result.connect(created)
        worker.signals.error.connect(failed)
        worker.signals.finished.connect(finished)
        self.thread_pool.start(worker)

    def open_project(self, project_id: str) -> None:
        project = PROJECTS.get(project_id, refresh=True)
        if not project:
            QMessageBox.warning(self, "Project unavailable", "The selected local project could not be opened.")
            self.library.refresh()
            return
        self.project_page.set_project(project)
        self.nav_buttons[1].setEnabled(True)
        self.navigate(1)

    def delete_project(self, project_id: str) -> None:
        project = PROJECTS.get(project_id)
        if not project:
            return
        answer = QMessageBox.question(
            self,
            "Delete manga project",
            f"Delete '{project.name}' and all translated/edited copies? The original manga folder is not changed.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            PROJECTS.delete(project_id)
            if self.project_page.project and self.project_page.project.id == project_id:
                self.project_page.project = None
                self.nav_buttons[1].setEnabled(False)
            self.library.refresh()
            self.show_status("Local manga project deleted.")

    def project_deleted(self) -> None:
        self.nav_buttons[1].setEnabled(False)
        self.library.refresh()
        self.navigate(0)
        self.show_status("Local manga project deleted.")

    def worker_error(self, message: str, traceback_text: str) -> None:
        LOGS_ROOT.mkdir(parents=True, exist_ok=True)
        (LOGS_ROOT / "last-error.log").write_text(traceback_text, encoding="utf-8")
        QMessageBox.critical(self, "Operation failed", message)
        self.show_status(message)

    def closeEvent(self, event: object) -> None:  # type: ignore[override]
        active_translation = self.project_page.translation_worker is not None
        if active_translation:
            answer = QMessageBox.question(
                self,
                "Stop translation and quit?",
                "A manga translation is still running. Quitting will stop the translation backend, save current editor changes, and close Torii Kado.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()  # type: ignore[attr-defined]
                return
            self.project_page.cancel_translation()

        try:
            self.project_page.editor.shutdown()
        except Exception:
            pass
        try:
            self.thread_pool.clear()
            self.thread_pool.waitForDone(4500)
        except Exception:
            pass
        event.accept()  # type: ignore[attr-defined]
        super().closeEvent(event)  # type: ignore[arg-type]
