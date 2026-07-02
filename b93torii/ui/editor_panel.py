from __future__ import annotations

import copy
from datetime import datetime
from typing import Any, Callable

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRect, QSettings, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QTreeWidget,
    QTreeWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..boundary_detection import detect_boundary
from ..box_geometry import (
    box_shape,
    normalise_automatic_ownership,
    overlap_ratio_smaller,
    overlapping_box_ids,
    subtract_neighbour_shapes,
)
from ..font_library import available_fonts, import_font
from ..layout_repair import discover_comic_font
from ..imaging import inpaint_bytes, render_text_boxes, render_text_boxes_with_metrics
from ..models import PROJECTS, PageRecord, ProjectManifest, TextBox
from ..page_review import (
    AuditIssueDetail,
    PageAudit,
    PageFixResult,
    audit_page,
    describe_audit_issue,
    clean_editor_box,
    fix_page,
    source_text_for_rectangle,
)
from ..project_service import autosave_page_edit, mark_reviewed, restore_automatic_page, save_page_edit
from ..selection_ocr import SelectionRecognition, recognise_selection
from ..workers import FunctionWorker, make_text_translation_worker
from .editor_canvas import EditorCanvas
from .responsive import FlowWidget, refresh_flow_widgets


def qimage_to_png(image: QImage) -> bytes:
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    buffer.close()
    return bytes(data)


def image_from_bytes(data: bytes) -> QImage:
    image = QImage()
    image.loadFromData(data)
    return image


class EditorPanel(QWidget):
    page_changed = Signal()
    status_message = Signal(str)
    previous_requested = Signal()
    next_requested = Signal()

    def __init__(
        self,
        thread_pool: QThreadPool | None = None,
        settings_provider: Callable[[], dict[str, Any]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.thread_pool = thread_pool or QThreadPool.globalInstance()
        self.settings_provider = settings_provider or (lambda: {})
        self.project: ProjectManifest | None = None
        self.page: PageRecord | None = None
        self.base_bytes = b""
        self.original_bytes = b""
        self.preview_bytes = b""
        self.boxes: list[TextBox] = []
        self.undo_stack: list[tuple[bytes, list[TextBox]]] = []
        self._loading_box = False
        self._active_worker: FunctionWorker | None = None
        self._translation_worker: FunctionWorker | None = None
        self._selection_ocr_worker: FunctionWorker | None = None
        self._create_box_after_translation = False
        self._pending_new_clean_base_bytes = b""
        self._active_form_box_id = ""
        self._form_dirty = False
        self._page_dirty = False
        self._form_original_box: TextBox | None = None
        self._switch_in_progress = False
        self._pending_new_box_rect: QRect | None = None
        self._pending_new_keep_background = True
        self._settings = QSettings("B93", "ToriiLocal")
        self._form_preview_timer = QTimer(self)
        self._form_preview_timer.setSingleShot(True)
        self._form_preview_timer.setInterval(180)
        self._form_preview_timer.timeout.connect(self.preview_form_changes)
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(900)
        self._autosave_timer.timeout.connect(self.autosave_pending_changes)
        self._layout_save_timer = QTimer(self)
        self._layout_save_timer.setSingleShot(True)
        self._layout_save_timer.setInterval(350)
        self._layout_save_timer.timeout.connect(self.save_workspace_layout)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self.header = QLabel("Select a page to edit")
        self.header.setObjectName("SectionTitle")
        root.addWidget(self.header)

        # Keep one editor toolbar above the page. The paint/selection tools stay
        # on the left, while CHECK/FIX and panel-layout controls sit at the far
        # right. A stretch column preserves a clear centre area, matching the
        # older ToriiLocal editor without tying these controls to the dock width.
        self.toolbar_widget = QWidget()
        toolbar = QHBoxLayout(self.toolbar_widget)
        toolbar.setContentsMargins(0, 0, 0, 0)
        toolbar.setSpacing(6)
        self.erase_mode = QPushButton("Erase brush")
        self.erase_mode.setCheckable(True)
        self.erase_mode.setChecked(True)
        self.text_mode = QPushButton("Select / resize boxes")
        self.text_mode.setCheckable(True)
        mode_group = QButtonGroup(self)
        mode_group.setExclusive(True)
        mode_group.addButton(self.erase_mode)
        mode_group.addButton(self.text_mode)
        self.erase_mode.clicked.connect(lambda: self.canvas.set_mode("erase"))
        self.text_mode.clicked.connect(lambda: self.canvas.set_mode("text"))
        toolbar.addWidget(self.erase_mode)
        toolbar.addWidget(self.text_mode)
        self.brush_label = QLabel("Brush")
        toolbar.addWidget(self.brush_label)
        self.brush_slider = QSlider(Qt.Orientation.Horizontal)
        self.brush_slider.setRange(4, 140)
        self.brush_slider.setValue(32)
        self.brush_slider.setMaximumWidth(150)
        self.brush_slider.valueChanged.connect(self.canvas_brush_changed)
        toolbar.addWidget(self.brush_slider)
        self.erase_button = QPushButton("Apply erase")
        self.erase_button.clicked.connect(self.apply_erase)
        toolbar.addWidget(self.erase_button)
        self.undo_button = QPushButton("Undo")
        self.undo_button.clicked.connect(self.undo)
        toolbar.addWidget(self.undo_button)

        self.editor_actions_widget = QWidget()
        editor_actions = QHBoxLayout(self.editor_actions_widget)
        editor_actions.setContentsMargins(0, 0, 0, 0)
        editor_actions.setSpacing(6)
        self.check_button = QPushButton("CHECK PAGE")
        self.check_button.setToolTip("Check untranslated text, grammar/style warnings, boundaries, overlaps and fitted font size.")
        self.check_button.clicked.connect(self.check_page)
        editor_actions.addWidget(self.check_button)
        self.fix_button = QPushButton("FIX PAGE")
        self.fix_button.setProperty("primary", True)
        self.fix_button.setToolTip("Re-read the original OCR and preceding story context, re-localise the page, preserve the raw translation's font, colours and symbols, then rebuild clean editable boxes.")
        self.fix_button.clicked.connect(self.fix_current_page)
        editor_actions.addWidget(self.fix_button)
        self.panel_layout_label = QLabel("Panel layout")
        editor_actions.addWidget(self.panel_layout_label)
        self.workspace_preset = QComboBox()
        self.workspace_preset.addItem("Independent columns", "independent")
        self.workspace_preset.addItem("Single vertical stack", "stacked")
        self.workspace_preset.addItem("Settings left / review right", "settings_left")
        self.workspace_preset.setToolTip(
            "Independent columns gives each side its own vertical dividers, so one panel can grow without changing the height of panels in the other column."
        )
        self.workspace_preset.currentIndexChanged.connect(self.workspace_preset_changed)
        editor_actions.addWidget(self.workspace_preset)
        self.reset_layout_button = QPushButton("Reset panels")
        self.reset_layout_button.setToolTip(
            "Restore the selected right-side editor layout. Drag panel title bars to rearrange them, or drag any dock divider to resize that panel independently."
        )
        self.reset_layout_button.clicked.connect(self.reset_workspace_layout)
        editor_actions.addWidget(self.reset_layout_button)

        self.toolbar_widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.editor_actions_widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.toolbar_row_widget = QWidget()
        self.toolbar_row_layout = QGridLayout(self.toolbar_row_widget)
        self.toolbar_row_layout.setContentsMargins(0, 0, 0, 0)
        self.toolbar_row_layout.setHorizontalSpacing(8)
        self.toolbar_row_layout.setVerticalSpacing(5)
        self.toolbar_row_layout.addWidget(self.toolbar_widget, 0, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.toolbar_row_layout.setColumnStretch(1, 1)
        self.toolbar_row_layout.addWidget(self.editor_actions_widget, 0, 2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        root.addWidget(self.toolbar_row_widget)
        self._toolbar_stacked = False

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter = splitter
        splitter.splitterMoved.connect(self._editor_splitter_moved)
        self.canvas = EditorCanvas()
        self.canvas.selection_changed.connect(self.selection_changed)
        self.canvas.selection_created.connect(self.selection_action_menu)
        self.canvas.box_clicked.connect(self.canvas_box_clicked)
        self.canvas.box_geometry_committed.connect(self.box_geometry_committed)
        self.canvas.box_polygon_committed.connect(self.box_polygon_committed)
        self.canvas.box_rotation_committed.connect(self.box_rotation_committed)
        self.canvas.anchor_selection_changed.connect(self.anchor_selection_changed)
        self.canvas.anchor_add_mode_finished.connect(self.anchor_add_mode_finished)
        self.canvas.overlap_state_changed.connect(self.canvas_overlap_state_changed)
        self.canvas.overlap_guard_message.connect(self.status_message.emit)

        self.canvas_frame = QWidget()
        canvas_layout = QVBoxLayout(self.canvas_frame)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(0)
        canvas_layout.addWidget(self.canvas, 1)
        self.previous_page_button = QPushButton("← Previous", self.canvas_frame)
        self.previous_page_button.setToolTip("Previous page")
        self.previous_page_button.setAccessibleName("Previous page")
        self.previous_page_button.clicked.connect(self.previous_requested.emit)
        self.previous_page_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.next_page_button = QPushButton("Next →", self.canvas_frame)
        self.next_page_button.setToolTip("Next page")
        self.next_page_button.setAccessibleName("Next page")
        self.next_page_button.clicked.connect(self.next_requested.emit)
        self.next_page_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.canvas.zoom_changed.connect(lambda *_args: QTimer.singleShot(0, self._position_page_navigation))
        splitter.addWidget(self.canvas_frame)

        self.property_workspace = QMainWindow()
        self.property_workspace.setObjectName("CorrectionEditorWorkspace")
        self.property_workspace.setMinimumWidth(190)
        self.property_workspace.setDockNestingEnabled(True)
        self.property_workspace.setDockOptions(
            QMainWindow.DockOption.AllowNestedDocks
            | QMainWindow.DockOption.AllowTabbedDocks
            | QMainWindow.DockOption.AnimatedDocks
            | QMainWindow.DockOption.GroupedDragging
        )
        empty_centre = QWidget()
        empty_centre.setMaximumSize(0, 0)
        empty_centre.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.property_workspace.setCentralWidget(empty_centre)

        selection_group = QWidget()
        selection_form = QFormLayout(selection_group)
        selection_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        selection_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.selection_label = QLabel("Draw a rectangle around a bubble or click an existing boundary")
        self.selection_label.setWordWrap(True)
        self.selection_label.setProperty("muted", True)
        selection_form.addRow(self.selection_label)
        self.source_preview = QTextEdit()
        self.source_preview.setReadOnly(True)
        self.source_preview.setMaximumHeight(72)
        self.source_preview.setPlaceholderText("Original OCR from the selected bubble will appear here")
        selection_form.addRow("Original text", self.source_preview)
        self.text_edit = QTextEdit()
        self.text_edit.setMinimumHeight(96)
        self.text_edit.setPlaceholderText("Type your own final English wording here, or use the AI button below.")
        selection_form.addRow("English text (fully editable)", self.text_edit)
        self.ai_translate_button = QPushButton("Translate / rewrite selected box with AI")
        self.ai_translate_button.clicked.connect(self.translate_selected_box)
        selection_form.addRow(self.ai_translate_button)
        self.font_size = QSpinBox()
        self.font_size.setRange(8, 240)
        self.font_size.setValue(32)
        self.font_size.setSingleStep(1)
        self.font_size.setToolTip(
            "With Auto-fit enabled this is the preferred maximum. Turn Auto-fit off to force this exact size."
        )
        self.font_smaller_button = QPushButton("A−")
        self.font_smaller_button.setToolTip("Reduce the selected text by 1 px")
        self.font_smaller_button.clicked.connect(self.font_size.stepDown)
        self.font_larger_button = QPushButton("A+")
        self.font_larger_button.setToolTip("Increase the selected text by 1 px")
        self.font_larger_button.clicked.connect(self.font_size.stepUp)
        font_row = QHBoxLayout()
        font_row.addWidget(self.font_size, 1)
        font_row.addWidget(self.font_smaller_button)
        font_row.addWidget(self.font_larger_button)
        font_widget = QWidget()
        font_widget.setLayout(font_row)
        selection_form.addRow("Preferred / exact font size", font_widget)
        self.font_choice = QComboBox()
        self.font_choice.setToolTip(
            "Choose the default manga font or a custom font for only this text box. "
            "Added fonts are copied into Torii Kado's private font library."
        )
        self.add_font_button = QPushButton("Add font…")
        self.add_font_button.setToolTip("Import a .ttf, .otf or .ttc font into Torii Kado and use it for this box.")
        self.add_font_button.clicked.connect(self.add_custom_font)
        font_choice_row = QHBoxLayout()
        font_choice_row.addWidget(self.font_choice, 1)
        font_choice_row.addWidget(self.add_font_button)
        font_choice_widget = QWidget()
        font_choice_widget.setLayout(font_choice_row)
        selection_form.addRow("Font for this box", font_choice_widget)
        self.refresh_font_choices()
        self.auto_fit = QCheckBox("Auto-fit: shrink only when required")
        self.auto_fit.setChecked(True)
        self.auto_fit.setToolTip(
            "Enabled: use the largest size up to the selected value that safely fits. "
            "Disabled: always render at the exact selected size, even if the checker reports overflow."
        )
        selection_form.addRow("Text fitting", self.auto_fit)
        self.rendered_font_label = QLabel("Rendered size: —")
        self.rendered_font_label.setWordWrap(True)
        self.rendered_font_label.setProperty("muted", True)
        selection_form.addRow("Current preview", self.rendered_font_label)
        self.alignment = QComboBox()
        self.alignment.addItems(["center", "left", "right"])
        selection_form.addRow("Alignment", self.alignment)
        self.rotation = QDoubleSpinBox()
        self.rotation.setRange(-180.0, 180.0)
        self.rotation.setDecimals(1)
        self.rotation.setSingleStep(1.0)
        self.rotation.setSuffix("°")
        self.rotation.setToolTip("Rotate only the replacement lettering so it follows a slanted sign or panel.")
        selection_form.addRow("Text rotation", self.rotation)

        self.boundary_mode = QComboBox()
        self.boundary_mode.addItem("Rectangular resize handles", "rectangle")
        self.boundary_mode.addItem("Automatic detection", "auto")
        self.boundary_mode.addItem("Manual anchor adjustment", "manual")
        self.boundary_mode.setToolTip(
            "Automatic detection only runs when you press Run auto detection. "
            "Manual mode creates or keeps editable anchor points without analysing the artwork."
        )
        self.boundary_mode.currentIndexChanged.connect(self.boundary_mode_changed)
        selection_form.addRow("Boundary mode", self.boundary_mode)

        boundary_row = QHBoxLayout()
        self.boundary_padding = QSpinBox()
        self.boundary_padding.setRange(-20, 30)
        self.boundary_padding.setValue(0)
        self.boundary_padding.setSuffix(" px")
        self.boundary_padding.setToolTip("Positive values expand the detected shape; negative values pull it inward.")
        self.detect_boundary_button = QPushButton("Run auto detection")
        self.detect_boundary_button.clicked.connect(self.auto_find_boundary)
        boundary_row.addWidget(self.detect_boundary_button, 1)
        boundary_row.addWidget(self.boundary_padding)
        boundary_widget = QWidget()
        boundary_widget.setLayout(boundary_row)
        selection_form.addRow("Automatic boundary", boundary_widget)
        self.adjust_shape_button = QPushButton("Edit / drag anchor points")
        self.adjust_shape_button.setCheckable(True)
        self.adjust_shape_button.setToolTip("Show draggable yellow anchor points for irregular, L-shaped or custom boxes.")
        self.adjust_shape_button.toggled.connect(self.toggle_shape_edit)
        self.add_anchor_button = QPushButton("Add anchor")
        self.add_anchor_button.setCheckable(True)
        self.add_anchor_button.setToolTip("Click this, then click close to a polygon edge to insert a new anchor point.")
        self.add_anchor_button.toggled.connect(self.toggle_add_anchor)
        self.remove_anchor_button = QPushButton("Remove anchor")
        self.remove_anchor_button.setToolTip("Select a yellow anchor point, then remove it. A polygon must keep at least three points.")
        self.remove_anchor_button.clicked.connect(self.remove_selected_anchor)
        self.remove_anchor_button.setEnabled(False)
        self.anchor_status = QLabel("No anchor selected")
        self.anchor_status.setWordWrap(True)
        self.anchor_status.setProperty("muted", True)
        self.reset_shape_button = QPushButton("Use rectangular boundary")
        self.reset_shape_button.setEnabled(False)
        self.reset_shape_button.setToolTip("Discard the detected polygon and return to the draggable rectangular boundary.")
        self.reset_shape_button.clicked.connect(self.reset_shape_to_rectangle)
        shape_buttons = QHBoxLayout()
        shape_buttons.addWidget(self.adjust_shape_button, 1)
        shape_buttons.addWidget(self.add_anchor_button)
        shape_buttons.addWidget(self.remove_anchor_button)
        shape_widget = QWidget()
        shape_widget.setLayout(shape_buttons)
        selection_form.addRow("Manual polygon", shape_widget)
        selection_form.addRow("Selected anchor", self.anchor_status)
        selection_form.addRow(self.reset_shape_button)

        self.prevent_overlap = QCheckBox("Keep neighbouring text boxes separate")
        self.prevent_overlap.setChecked(True)
        self.prevent_overlap.setToolTip(
            "Stops dragging, resizing or anchor editing before a boundary enters another text box. "
            "Existing overlaps can still be reduced or repaired."
        )
        self.prevent_overlap.toggled.connect(self.overlap_policy_changed)
        self.overlap_gap = QSpinBox()
        self.overlap_gap.setRange(0, 20)
        self.overlap_gap.setValue(2)
        self.overlap_gap.setSuffix(" px gap")
        self.overlap_gap.setToolTip("Minimum clear space maintained between neighbouring text boxes.")
        self.overlap_gap.valueChanged.connect(self.overlap_policy_changed)
        overlap_policy_row = QHBoxLayout()
        overlap_policy_row.addWidget(self.prevent_overlap, 1)
        overlap_policy_row.addWidget(self.overlap_gap)
        overlap_policy_widget = QWidget()
        overlap_policy_widget.setLayout(overlap_policy_row)
        selection_form.addRow("Overlap protection", overlap_policy_widget)
        self.repair_overlap_button = QPushButton("Repair selected overlap")
        self.repair_overlap_button.setToolTip(
            "Cuts neighbouring box shapes out of the selected boundary and keeps the piece covering its original OCR text."
        )
        self.repair_overlap_button.clicked.connect(self.repair_selected_overlap)
        self.overlap_status = QLabel("No overlapping boxes detected")
        self.overlap_status.setWordWrap(True)
        self.overlap_status.setProperty("muted", True)
        repair_row = QHBoxLayout()
        repair_row.addWidget(self.repair_overlap_button)
        repair_row.addWidget(self.overlap_status, 1)
        repair_widget = QWidget()
        repair_widget.setLayout(repair_row)
        selection_form.addRow("Existing overlaps", repair_widget)
        self.canvas.set_overlap_policy(True, self.overlap_gap.value())

        colour_row = QHBoxLayout()
        self.fill_button = QPushButton("Text: black")
        self.stroke_button = QPushButton("Outline: white")
        self.fill_colour = "#000000"
        self.stroke_colour = "#ffffff"
        self.fill_button.clicked.connect(self.choose_fill)
        self.stroke_button.clicked.connect(self.choose_stroke)
        colour_row.addWidget(self.fill_button)
        colour_row.addWidget(self.stroke_button)
        colour_widget = QWidget()
        colour_widget.setLayout(colour_row)
        selection_form.addRow("Colours", colour_widget)
        self.stroke_width = QSpinBox()
        self.stroke_width.setRange(0, 15)
        self.stroke_width.setValue(0)
        selection_form.addRow("Outline width", self.stroke_width)
        self.text_edit.textChanged.connect(self.schedule_form_preview)
        self.font_size.valueChanged.connect(self.schedule_form_preview)
        self.font_choice.currentIndexChanged.connect(self.schedule_form_preview)
        self.auto_fit.toggled.connect(self.schedule_form_preview)
        self.alignment.currentTextChanged.connect(self.schedule_form_preview)
        self.rotation.valueChanged.connect(self.schedule_form_preview)
        self.stroke_width.valueChanged.connect(self.schedule_form_preview)
        self.add_box_button = QPushButton("Add new text box")
        self.add_box_button.setProperty("primary", True)
        self.add_box_button.clicked.connect(self.add_or_update_box)
        selection_form.addRow(self.add_box_button)
        self.autosave_status = QLabel("Autosave: ready")
        self.autosave_status.setWordWrap(True)
        self.autosave_status.setProperty("muted", True)
        self.autosave_status.setToolTip(
            "Text and formatting are automatically applied after you pause. If you switch boxes before autosave finishes, Torii Kado asks whether to save, discard or cancel."
        )
        selection_form.addRow(self.autosave_status)

        list_group = QWidget()
        list_layout = QVBoxLayout(list_group)
        self.box_list = QListWidget()
        self.box_list.currentRowChanged.connect(self.box_selected)
        list_layout.addWidget(self.box_list)
        box_buttons = QHBoxLayout()
        self.edit_text_button = QPushButton("Edit selected text")
        self.edit_text_button.clicked.connect(self.edit_selected_text)
        self.update_box_button = QPushButton("Apply changes")
        self.update_box_button.clicked.connect(self.update_selected_box)
        self.remove_box_button = QPushButton("Remove")
        self.remove_box_button.clicked.connect(self.remove_selected_box)
        box_buttons.addWidget(self.edit_text_button)
        box_buttons.addWidget(self.update_box_button)
        box_buttons.addWidget(self.remove_box_button)
        list_layout.addLayout(box_buttons)

        audit_group = QWidget()
        audit_layout = QVBoxLayout(audit_group)
        self.audit_summary = QLabel("Not checked yet")
        self.audit_summary.setWordWrap(True)
        audit_layout.addWidget(self.audit_summary)
        self.audit_hint = QLabel("Click a result to expand its exact finding and suggested fix. The related box or OCR region will be highlighted on the page.")
        self.audit_hint.setWordWrap(True)
        self.audit_hint.setProperty("muted", True)
        audit_layout.addWidget(self.audit_hint)
        self.audit_list = QTreeWidget()
        self.audit_list.setHeaderHidden(True)
        self.audit_list.setRootIsDecorated(False)
        self.audit_list.setItemsExpandable(True)
        self.audit_list.setExpandsOnDoubleClick(False)
        self.audit_list.setWordWrap(True)
        self.audit_list.setIndentation(18)
        self.audit_list.setMinimumHeight(125)
        self.audit_list.itemClicked.connect(self.audit_item_clicked)
        audit_layout.addWidget(self.audit_list, 1)

        review_group = QWidget()
        review_layout = QVBoxLayout(review_group)
        self.save_button = QPushButton("Save corrected page")
        self.save_button.setProperty("primary", True)
        self.save_button.clicked.connect(self.save_page)
        self.approve_button = QPushButton("Approve without changes")
        self.approve_button.clicked.connect(self.approve_page)
        self.restore_button = QPushButton("Restore automatic translation")
        self.restore_button.clicked.connect(self.restore_page)
        review_layout.addWidget(self.save_button)
        review_layout.addWidget(self.approve_button)
        review_layout.addWidget(self.restore_button)

        self.selection_dock = self._create_editor_dock(
            "Text and box settings", selection_group, "EditorTextSettingsDock", scroll=True
        )
        self.box_list_dock = self._create_editor_dock(
            "Editable text boxes on this page", list_group, "EditorBoxListDock"
        )
        self.audit_dock = self._create_editor_dock(
            "Page self-check", audit_group, "EditorAuditDock"
        )
        self.review_dock = self._create_editor_dock(
            "Save and review", review_group, "EditorReviewDock"
        )
        self.editor_docks = [self.selection_dock, self.box_list_dock, self.audit_dock, self.review_dock]
        self._apply_default_dock_layout()

        # The property workspace remains independent of the top toolbar. Its
        # divider and internal dock sizes are user-controlled and persist while
        # moving between manga pages.
        self.property_column = QWidget()
        property_column_layout = QVBoxLayout(self.property_column)
        property_column_layout.setContentsMargins(0, 0, 0, 0)
        property_column_layout.setSpacing(0)
        property_column_layout.addWidget(self.property_workspace, 1)
        splitter.addWidget(self.property_column)
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([760, 430])
        root.addWidget(splitter, 1)
        self._compact_splitter = False
        self._compact_docks = False
        self._precompact_dock_state = QByteArray()
        self.restore_workspace_layout()
        self.set_enabled(False)

    def _editor_splitter_moved(self, *_args: object) -> None:
        self.schedule_workspace_layout_save()
        QTimer.singleShot(0, self._position_page_navigation)

    def _capture_page_switch_layout(self) -> dict[str, Any]:
        """Snapshot user-controlled editor geometry before page content changes."""

        self._layout_save_timer.stop()
        return {
            "orientation": self.main_splitter.orientation(),
            "splitter_sizes": list(self.main_splitter.sizes()),
            "dock_state": QByteArray(self.property_workspace.saveState(7)),
            "compact_docks": bool(getattr(self, "_compact_docks", False)),
        }

    def _restore_page_switch_layout(self, snapshot: dict[str, Any] | None) -> None:
        """Restore splitter and dock sizes without reverting to default layout."""

        if not snapshot or not self.isVisible():
            return
        self._restoring_workspace = True
        try:
            saved_compact = bool(snapshot.get("compact_docks", False))
            dock_state = snapshot.get("dock_state")
            if (
                saved_compact == bool(getattr(self, "_compact_docks", False))
                and isinstance(dock_state, QByteArray)
                and not dock_state.isEmpty()
            ):
                self.property_workspace.restoreState(dock_state, 7)

            saved_orientation = snapshot.get("orientation")
            sizes = snapshot.get("splitter_sizes")
            if (
                saved_orientation == self.main_splitter.orientation()
                and isinstance(sizes, list)
                and len(sizes) == 2
                and all(isinstance(value, int) and value > 0 for value in sizes)
            ):
                self.main_splitter.setSizes(sizes)
        finally:
            self._restoring_workspace = False
        self.main_splitter.updateGeometry()
        self.property_workspace.updateGeometry()
        self.schedule_workspace_layout_save()
        QTimer.singleShot(0, self._position_page_navigation)

    def _finish_page_switch_layout(self, snapshot: dict[str, Any] | None) -> None:
        if not self.isVisible():
            return
        refresh_flow_widgets(self)
        self._apply_responsive_splitter()
        self._restore_page_switch_layout(snapshot)

    def _position_page_navigation(self) -> None:
        if not hasattr(self, "canvas") or not hasattr(self, "previous_page_button"):
            return
        rect = self.canvas.display_rect
        canvas_geometry = self.canvas.geometry()
        if rect.isEmpty():
            centre_y = canvas_geometry.center().y()
            left_edge = canvas_geometry.left() + 6
            right_edge = canvas_geometry.right() - 6
        else:
            centre_y = canvas_geometry.top() + int(round(rect.center().y()))
            left_edge = canvas_geometry.left() + int(round(rect.left()))
            right_edge = canvas_geometry.left() + int(round(rect.right()))
        gap = 8
        previous_x = max(canvas_geometry.left() + 4, left_edge - self.previous_page_button.width() - gap)
        next_x = min(canvas_geometry.right() - self.next_page_button.width() - 4, right_edge + gap)
        previous_y = max(canvas_geometry.top() + 4, min(canvas_geometry.bottom() - self.previous_page_button.height() - 4, centre_y - self.previous_page_button.height() // 2))
        next_y = max(canvas_geometry.top() + 4, min(canvas_geometry.bottom() - self.next_page_button.height() - 4, centre_y - self.next_page_button.height() // 2))
        self.previous_page_button.move(previous_x, previous_y)
        self.next_page_button.move(next_x, next_y)
        self.previous_page_button.raise_()
        self.next_page_button.raise_()

    def set_page_navigation_enabled(self, previous_enabled: bool, next_enabled: bool) -> None:
        self.previous_page_button.setEnabled(bool(previous_enabled))
        self.next_page_button.setEnabled(bool(next_enabled))

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        """Stack the canvas and property panels on narrow laptop windows."""

        self._apply_responsive_splitter()
        super().resizeEvent(event)
        QTimer.singleShot(0, self._position_page_navigation)

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        # A page inside QStackedWidget can receive its first resize while still
        # hidden at a placeholder width. Re-evaluate after it becomes current,
        # then once more after Windows/Qt applies fractional-DPI metrics.
        for delay in (0, 40, 140):
            QTimer.singleShot(delay, self.stabilize_layout)

    def stabilize_layout(self) -> None:
        if not self.isVisible():
            return
        refresh_flow_widgets(self)
        self._apply_responsive_splitter(force=True)
        self.main_splitter.updateGeometry()
        self.property_column.updateGeometry()
        self.property_workspace.updateGeometry()
        QTimer.singleShot(0, self._position_page_navigation)

    def _set_toolbar_stack_mode(self, stacked: bool) -> None:
        """Keep both tool groups on one row unless the window is genuinely narrow."""

        stacked = bool(stacked)
        if stacked == getattr(self, "_toolbar_stacked", False):
            return
        self.toolbar_row_layout.removeWidget(self.editor_actions_widget)
        if stacked:
            self.toolbar_row_layout.addWidget(
                self.editor_actions_widget,
                1,
                0,
                1,
                3,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            )
        else:
            self.toolbar_row_layout.addWidget(
                self.editor_actions_widget,
                0,
                2,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
            )
        self._toolbar_stacked = stacked
        self.toolbar_row_layout.invalidate()
        self.toolbar_row_widget.updateGeometry()

    def _apply_responsive_splitter(self, *, force: bool = False) -> None:
        """Update responsive constraints without overwriting user splitter sizes."""

        # ``force`` now means recalculate visibility/constraints immediately. It
        # deliberately does not restore default splitter sizes; page changes and
        # delayed DPI layout passes must preserve the geometry the user dragged.
        _ = force
        width = max(1, self.width())
        height = max(1, self.height())
        compact = width < 430
        toolbar_compact = width < 1200 or height < 520
        toolbar_ultra = width < 840 or height < 380
        if width >= 1300:
            preferred_property_width = 600
        elif width >= 1000:
            preferred_property_width = 400
        elif width >= 760:
            preferred_property_width = 280
        else:
            preferred_property_width = 205

        self.erase_mode.setText("Erase" if toolbar_compact else "Erase brush")
        self.text_mode.setText("Boxes" if toolbar_compact else "Select / resize boxes")
        self.erase_button.setText("Apply" if toolbar_compact else "Apply erase")
        self.check_button.setText("CHECK" if toolbar_compact else "CHECK PAGE")
        self.fix_button.setText("FIX" if toolbar_compact else "FIX PAGE")
        self.reset_layout_button.setText("Reset" if toolbar_compact else "Reset panels")
        nav_compact = width < 1180 or height < 650
        self.previous_page_button.setText("←" if nav_compact else "← Previous")
        self.next_page_button.setText("→" if nav_compact else "Next →")
        self.previous_page_button.setFixedWidth(
            max(44 if nav_compact else 96, self.previous_page_button.sizeHint().width() + 4)
        )
        self.next_page_button.setFixedWidth(
            max(44 if nav_compact else 96, self.next_page_button.sizeHint().width() + 4)
        )
        self.brush_slider.setMaximumWidth(88 if toolbar_compact else 150)
        self.panel_layout_label.setVisible(not toolbar_ultra and width >= 1160)
        self.workspace_preset.setVisible(True)
        self.workspace_preset.setMinimumWidth(110)
        self.workspace_preset.setMaximumWidth(150 if toolbar_compact else 280)
        self.reset_layout_button.setVisible(True)

        for widget in (
            self.erase_mode,
            self.text_mode,
            self.erase_button,
            self.check_button,
            self.fix_button,
            self.reset_layout_button,
        ):
            widget.updateGeometry()
        self.toolbar_widget.layout().invalidate()
        self.editor_actions_widget.layout().invalidate()
        self.toolbar_widget.updateGeometry()
        self.editor_actions_widget.updateGeometry()
        toolbar_required = (
            self.toolbar_widget.sizeHint().width()
            + self.editor_actions_widget.sizeHint().width()
            + 36
        )
        self._set_toolbar_stack_mode(width < toolbar_required)

        previous_compact = getattr(self, "_compact_splitter", None)
        orientation_changed = previous_compact is None or compact != previous_compact
        self._compact_splitter = compact
        self._toolbar_compact = toolbar_compact

        current_sizes = self.main_splitter.sizes() if hasattr(self, "main_splitter") else []
        if compact:
            if self.main_splitter.orientation() != Qt.Orientation.Vertical:
                self.main_splitter.setOrientation(Qt.Orientation.Vertical)
                orientation_changed = True
            self.property_column.setMinimumWidth(0)
            self.property_column.setMinimumHeight(150)
            self.property_column.setMaximumHeight(330)
            self.property_workspace.setMinimumWidth(0)
            self.property_workspace.setMinimumHeight(110)
            if orientation_changed or len(current_sizes) < 2 or min(current_sizes) <= 0:
                self.main_splitter.setSizes([max(150, self.height() - 230), 230])
        else:
            if self.main_splitter.orientation() != Qt.Orientation.Horizontal:
                self.main_splitter.setOrientation(Qt.Orientation.Horizontal)
                orientation_changed = True
            # Keep the edit section usable, but do not force it back to a
            # release-specific default width after the user drags the divider.
            minimum_property_width = 205 if width < 760 else 240
            self.property_column.setMinimumWidth(minimum_property_width)
            self.property_column.setMinimumHeight(0)
            self.property_column.setMaximumHeight(16777215)
            self.property_workspace.setMinimumWidth(0)
            self.property_workspace.setMinimumHeight(70)
            self.property_workspace.setMaximumHeight(16777215)
            if orientation_changed or len(current_sizes) < 2 or min(current_sizes) <= 0:
                target = min(max(preferred_property_width, minimum_property_width), max(minimum_property_width, int(width * 0.55)))
                self.main_splitter.setSizes([max(120, width - target), target])

        # Compact dock tabs are selected from the actual window size, not from
        # a user-adjusted property-column width. Dragging the editor divider can
        # therefore never cause the panel arrangement to switch or reset.
        self._apply_compact_dock_mode(width < 860 or height < 520)
        QTimer.singleShot(0, self._position_page_navigation)

    def _apply_compact_dock_mode(self, compact: bool) -> None:
        """Use tabs when there is not enough height for four dock panels."""

        if compact == getattr(self, "_compact_docks", False):
            return
        self._restoring_workspace = True
        try:
            if compact:
                self._precompact_dock_state = self.property_workspace.saveState(3)
                for dock in self.editor_docks:
                    dock.setFloating(False)
                    self.property_workspace.removeDockWidget(dock)
                    dock.show()
                first = self.selection_dock
                self.property_workspace.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, first)
                for dock in (self.box_list_dock, self.audit_dock, self.review_dock):
                    self.property_workspace.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
                    self.property_workspace.tabifyDockWidget(first, dock)
                first.raise_()
                self._compact_docks = True
            else:
                self._compact_docks = False
                if isinstance(self._precompact_dock_state, QByteArray) and not self._precompact_dock_state.isEmpty():
                    self.property_workspace.restoreState(self._precompact_dock_state, 3)
                else:
                    self._apply_default_dock_layout()
        finally:
            self._restoring_workspace = False

    def _create_editor_dock(
        self,
        title: str,
        content: QWidget,
        object_name: str,
        *,
        scroll: bool = False,
    ) -> QDockWidget:
        dock = QDockWidget(title, self.property_workspace)
        dock.setObjectName(object_name)
        dock.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        if scroll:
            area = QScrollArea()
            area.setWidgetResizable(True)
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
            area.setWidget(content)
            dock.setWidget(area)
        else:
            dock.setWidget(content)
        dock.dockLocationChanged.connect(lambda *_args: self.schedule_workspace_layout_save())
        dock.topLevelChanged.connect(lambda *_args: self.schedule_workspace_layout_save())
        return dock

    def _normalised_workspace_preset(self) -> str:
        if not hasattr(self, "workspace_preset"):
            return "independent"
        value = str(self.workspace_preset.currentData() or "independent")
        return value if value in {"independent", "stacked", "settings_left"} else "independent"

    def workspace_preset_changed(self, _index: int = -1) -> None:
        if getattr(self, "_restoring_workspace", False):
            return
        self._settings.setValue("correction_editor/layout_preset", self._normalised_workspace_preset())
        self._apply_default_dock_layout()
        self.schedule_workspace_layout_save()
        self.status_message.emit(
            "Panel layout changed. Drag the separators inside either column to resize each section independently."
        )

    def _apply_default_dock_layout(self) -> None:
        if not hasattr(self, "editor_docks"):
            docks = [
                getattr(self, "selection_dock", None),
                getattr(self, "box_list_dock", None),
                getattr(self, "audit_dock", None),
                getattr(self, "review_dock", None),
            ]
        else:
            docks = list(self.editor_docks)
        docks = [dock for dock in docks if isinstance(dock, QDockWidget)]
        if len(docks) != 4:
            return
        for dock in docks:
            dock.setFloating(False)
            self.property_workspace.removeDockWidget(dock)
            dock.show()
        selection, box_list, audit, review = docks
        preset = self._normalised_workspace_preset()
        if preset == "stacked":
            self.property_workspace.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, selection)
            self.property_workspace.splitDockWidget(selection, box_list, Qt.Orientation.Vertical)
            self.property_workspace.splitDockWidget(box_list, audit, Qt.Orientation.Vertical)
            self.property_workspace.splitDockWidget(audit, review, Qt.Orientation.Vertical)
            self.property_workspace.resizeDocks(
                [selection, box_list, audit, review],
                [520, 230, 175, 145],
                Qt.Orientation.Vertical,
            )
            return

        if preset == "settings_left":
            self.property_workspace.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, selection)
            self.property_workspace.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, box_list)
            self.property_workspace.splitDockWidget(box_list, audit, Qt.Orientation.Vertical)
            self.property_workspace.splitDockWidget(audit, review, Qt.Orientation.Vertical)
            self.property_workspace.resizeDocks([selection, box_list], [540, 340], Qt.Orientation.Horizontal)
            self.property_workspace.resizeDocks([box_list, audit, review], [310, 210, 165], Qt.Orientation.Vertical)
            return

        # Independent columns: the settings panel occupies its own full-height
        # column. The box list, checker and review controls use a separate
        # vertical splitter tree, so resizing either column does not force the
        # panels in the other column to the same row height.
        self.property_workspace.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, box_list)
        self.property_workspace.splitDockWidget(box_list, audit, Qt.Orientation.Vertical)
        self.property_workspace.splitDockWidget(audit, review, Qt.Orientation.Vertical)
        self.property_workspace.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, selection)
        self.property_workspace.resizeDocks([box_list, selection], [350, 520], Qt.Orientation.Horizontal)
        self.property_workspace.resizeDocks([box_list, audit, review], [320, 215, 165], Qt.Orientation.Vertical)

    def schedule_workspace_layout_save(self) -> None:
        if getattr(self, "_restoring_workspace", False) or getattr(self, "_compact_docks", False):
            return
        if hasattr(self, "_layout_save_timer"):
            self._layout_save_timer.start()

    def save_workspace_layout(self) -> None:
        if not hasattr(self, "property_workspace") or not hasattr(self, "main_splitter"):
            return
        self._settings.setValue("correction_editor/layout_schema", 7)
        self._settings.setValue("correction_editor/layout_preset", self._normalised_workspace_preset())
        self._settings.setValue("correction_editor/dock_state", self.property_workspace.saveState(7))
        self._settings.setValue("correction_editor/splitter_state", self.main_splitter.saveState())
        self._settings.sync()

    def restore_workspace_layout(self) -> None:
        self._restoring_workspace = True
        try:
            schema = int(self._settings.value("correction_editor/layout_schema", 0) or 0)
            saved_preset = str(self._settings.value("correction_editor/layout_preset", "independent") or "independent")
            index = self.workspace_preset.findData(saved_preset)
            self.workspace_preset.setCurrentIndex(index if index >= 0 else 0)
            self._apply_default_dock_layout()
            if schema == 7:
                dock_state = self._settings.value("correction_editor/dock_state")
                if isinstance(dock_state, QByteArray) and not dock_state.isEmpty():
                    self.property_workspace.restoreState(dock_state, 7)
                splitter_state = self._settings.value("correction_editor/splitter_state")
                if isinstance(splitter_state, QByteArray) and not splitter_state.isEmpty():
                    self.main_splitter.restoreState(splitter_state)
            else:
                # v2.0.0.5/6 could save geometry before the stacked editor had
                # its final DPI-adjusted size. Reusing it clipped wrapped rows
                # until a divider or the whole window was manually resized.
                self._settings.remove("correction_editor/dock_state")
                self._settings.remove("correction_editor/workspace_geometry")
                self._settings.remove("correction_editor/splitter_state")
                self._settings.setValue("correction_editor/layout_schema", 7)
                self.main_splitter.setSizes([720, 520])
                self._settings.sync()
        finally:
            self._restoring_workspace = False

    def reset_workspace_layout(self) -> None:
        self._settings.remove("correction_editor/dock_state")
        self._settings.remove("correction_editor/workspace_geometry")
        self._settings.remove("correction_editor/splitter_state")
        self._settings.setValue("correction_editor/layout_schema", 7)
        self._apply_default_dock_layout()
        self.main_splitter.setSizes([720, 520])
        self.save_workspace_layout()
        self.stabilize_layout()
        self.status_message.emit(
            "Editor panels reset. Each column now has independent vertical dividers; drag a panel title to move it between columns."
        )

    def _editable_widgets(self) -> tuple[QWidget, ...]:
        return (
            self.erase_mode,
            self.text_mode,
            self.brush_slider,
            self.erase_button,
            self.undo_button,
            self.text_edit,
            self.font_size,
            self.font_smaller_button,
            self.font_larger_button,
            self.font_choice,
            self.add_font_button,
            self.auto_fit,
            self.alignment,
            self.rotation,
            self.boundary_mode,
            self.boundary_padding,
            self.detect_boundary_button,
            self.adjust_shape_button,
            self.add_anchor_button,
            self.remove_anchor_button,
            self.reset_shape_button,
            self.prevent_overlap,
            self.overlap_gap,
            self.repair_overlap_button,
            self.fill_button,
            self.stroke_button,
            self.stroke_width,
            self.add_box_button,
            self.box_list,
            self.edit_text_button,
            self.update_box_button,
            self.remove_box_button,
            self.ai_translate_button,
            self.check_button,
            self.fix_button,
            self.save_button,
            self.approve_button,
            self.restore_button,
        )

    def set_enabled(self, enabled: bool) -> None:
        for widget in self._editable_widgets():
            widget.setEnabled(enabled)

    def set_busy(self, busy: bool, message: str = "") -> None:
        for widget in self._editable_widgets():
            widget.setEnabled(not busy)
        if busy and message:
            self.audit_summary.setText(message)
        elif not busy and self.page:
            self.restore_button.setEnabled(self.page.edited)

    def refresh_compare_settings(self) -> None:
        settings = self.settings_provider()
        opacity = max(5, min(100, int(settings.get("original_compare_opacity", 100))))
        self.canvas.set_original_overlay_opacity(opacity / 100.0)

    def set_original_overlay_visible(self, visible: bool) -> None:
        self.refresh_compare_settings()
        self.canvas.set_original_overlay_visible(visible)

    @property
    def original_overlay_visible(self) -> bool:
        return self.canvas.original_overlay_visible

    def overlap_policy_changed(self, *_args: object) -> None:
        self.canvas.set_overlap_policy(self.prevent_overlap.isChecked(), self.overlap_gap.value())
        self._update_overlap_status()

    def canvas_overlap_state_changed(self, _box_ids: object) -> None:
        self._update_overlap_status()

    def _update_overlap_status(self) -> None:
        ids = overlapping_box_ids(self.boxes, threshold=0.004, gap=0)
        count = len(ids)
        self.repair_overlap_button.setEnabled(bool(count) and self.box_list.currentRow() >= 0)
        if count:
            self.overlap_status.setText(
                f"{count} box{'es' if count != 1 else ''} overlap. They are outlined in red; select one and repair it."
            )
        else:
            self.overlap_status.setText("No overlapping boxes detected")

    def _box_exclusion_shapes(self, selected_row: int) -> list[object]:
        result: list[object] = []
        for index, other in enumerate(self.boxes):
            if index == selected_row:
                continue
            result.append(other.boundary_points if len(other.boundary_points) >= 3 else (
                other.x, other.y, other.x + other.width, other.y + other.height
            ))
        return result

    def _separate_box(self, row: int, *, show_error: bool = True) -> bool:
        if row < 0 or row >= len(self.boxes) or self.canvas.image.isNull():
            return False
        box = self.boxes[row]
        neighbours = [other for index, other in enumerate(self.boxes) if index != row]
        if not neighbours:
            return True
        result = subtract_neighbour_shapes(
            box,
            neighbours,
            (self.canvas.image.width(), self.canvas.image.height()),
            gap=self.overlap_gap.value() if self.prevent_overlap.isChecked() else 0,
        )
        if result is None:
            if show_error:
                QMessageBox.information(
                    self,
                    "Could not separate this boundary",
                    "The selected boundary is almost completely covered by neighbouring boxes. "
                    "Switch to Manual anchor adjustment and drag its anchors away from the red boundaries.",
                )
            return False
        if result.overlap_pixels <= 0:
            return True
        x1, y1, x2, y2 = result.bbox
        box.x, box.y = x1, y1
        box.width, box.height = max(1, x2 - x1), max(1, y2 - y1)
        box.boundary_points = result.points
        box.boundary_mode = "manual"
        box.issue = ""
        return True

    def repair_selected_overlap(self) -> None:
        row = self.box_list.currentRow()
        if row < 0 or row >= len(self.boxes):
            QMessageBox.information(self, "Select a text box", "Select one of the red overlapping boxes first.")
            return
        box = self.boxes[row]
        if not any(
            overlap_ratio_smaller(box_shape(box), box_shape(other), gap=0) > 0.004
            for index, other in enumerate(self.boxes) if index != row
        ):
            QMessageBox.information(self, "No overlap", "The selected box is not currently overlapping another boundary.")
            return
        self.push_undo()
        if not self._separate_box(row):
            self.undo_stack.pop()
            return
        box = self.boxes[row]
        self._clean_box(box)
        self._refresh_preview()
        self._refresh_box_list(select=row)
        self._set_boundary_mode_combo("manual")
        self.adjust_shape_button.setChecked(True)
        self.schedule_page_autosave("Autosave: saving repaired overlap…")
        self.status_message.emit(
            "The selected boundary was separated from its neighbours. Fine-tune the yellow anchors if required."
        )

    def canvas_brush_changed(self, value: int) -> None:
        self.canvas.set_brush_size(value)

    def _restore_active_box_after_cancelled_selection(self) -> None:
        row = self._row_for_box_id(self._active_form_box_id)
        if 0 <= row < len(self.boxes):
            box = self.boxes[row]
            self.canvas.set_boxes(self.boxes, box.id)
            self.canvas.set_selection(QRect(box.x, box.y, box.width, box.height), active_box_id=box.id)

    def _focus_new_text_editor(self) -> None:
        """Focus the manual text field after a popup selection menu closes."""
        if not self.page or not self.text_edit.isEnabled():
            return
        self.selection_dock.show()
        self.selection_dock.raise_()
        scroll_area = self.selection_dock.widget()
        if isinstance(scroll_area, QScrollArea):
            scroll_area.ensureWidgetVisible(self.text_edit, 20, 60)
        self.text_edit.setFocus(Qt.FocusReason.OtherFocusReason)
        self.text_edit.activateWindow()

    def prepare_new_text_box_from_selection(
        self, rectangle: QRect | None = None, *, keep_background: bool = True
    ) -> bool:
        selected = (rectangle or self.canvas.selection).normalized()
        if selected.width() < 5 or selected.height() < 5:
            return False
        if self._form_dirty and not self._resolve_pending_before_box_switch():
            self._restore_active_box_after_cancelled_selection()
            return False
        self._loading_box = True
        self.box_list.blockSignals(True)
        self.box_list.setCurrentRow(-1)
        self.box_list.clearSelection()
        self.box_list.blockSignals(False)
        self._active_form_box_id = ""
        self._form_dirty = False
        self._form_original_box = None
        self._pending_new_box_rect = QRect(selected)
        self._pending_new_keep_background = bool(keep_background)
        source = ""
        if self.project and self.page:
            source = source_text_for_rectangle(
                self.project,
                self.page,
                (selected.x(), selected.y(), selected.x() + selected.width(), selected.y() + selected.height()),
            )
        self.source_preview.setPlainText(source)
        self.text_edit.clear()
        self.font_size.setValue(32)
        self.auto_fit.setChecked(True)
        self.alignment.setCurrentText("center")
        self.rotation.setValue(0.0)
        self.stroke_width.setValue(0)
        self.fill_colour = "#000000"
        self.stroke_colour = "#ffffff"
        self.fill_button.setText("Text: #000000")
        self.stroke_button.setText("Outline: #ffffff")
        self.refresh_font_choices(str(self.settings_provider().get("font_path", "") or ""))
        self.rendered_font_label.setText("Rendered size: — start typing to preview this new box")
        self._loading_box = False
        self.canvas.set_boxes(self.boxes, "")
        self.canvas.set_selection(selected)
        self.text_mode.setChecked(True)
        self.canvas.set_mode("text")
        self.selection_dock.show()
        self.selection_dock.raise_()
        # QMenu.exec() temporarily owns keyboard focus. Queue the focus request
        # until after the menu has fully closed, and repeat it once for Windows
        # systems where the first activation event is delayed.
        QTimer.singleShot(0, self._focus_new_text_editor)
        QTimer.singleShot(120, self._focus_new_text_editor)
        self.add_box_button.setText("Insert text box now")
        self.autosave_status.setText("New text box ready — start typing; it will preview and autosave automatically")
        self.status_message.emit(
            "New text area prepared. Start typing immediately: the text previews live and is inserted automatically after you pause."
        )
        return True

    def translate_new_selection_with_ai(self, rectangle: QRect | None = None) -> None:
        if not self.prepare_new_text_box_from_selection(rectangle, keep_background=False):
            return
        self._create_box_after_translation = True
        self.translate_selected_box()

    def use_selection_as_erase_mask(self, rectangle: QRect | None = None) -> None:
        selected = (rectangle or self.canvas.selection).normalized()
        if selected.width() < 5 or selected.height() < 5:
            return
        if self._form_dirty and not self._resolve_pending_before_box_switch():
            self._restore_active_box_after_cancelled_selection()
            return
        if self.canvas.fill_selection_mask(selected, clear_first=True):
            self.erase_mode.setChecked(True)
            self.canvas.set_mode("erase")
            self.status_message.emit(
                "The selection is now an erase mask. Paint more with the brush if needed, then press Apply erase."
            )

    def erase_selected_area(self, rectangle: QRect | None = None) -> None:
        selected = (rectangle or self.canvas.selection).normalized()
        if selected.width() < 5 or selected.height() < 5:
            return
        if self._form_dirty and not self._resolve_pending_before_box_switch():
            self._restore_active_box_after_cancelled_selection()
            return
        if self.canvas.fill_selection_mask(selected, clear_first=True):
            self.apply_erase()
            self.canvas.clear_selection()

    def selection_action_menu(self, rectangle: QRect, global_position: object) -> None:
        selected = rectangle.normalized()
        if selected.width() < 5 or selected.height() < 5:
            return
        menu = QMenu("Selection actions", self)
        create_action = menu.addAction("Create blank text box and type…")
        ai_action = menu.addAction("AI translate and create text box")
        menu.addSeparator()
        erase_now_action = menu.addAction("Erase and blend selected area now")
        erase_mask_action = menu.addAction("Use selection as erase mask")
        menu.addSeparator()
        cancel_action = menu.addAction("Cancel selection")
        try:
            chosen = menu.exec(global_position)
        except TypeError:
            chosen = menu.exec()
        if chosen == create_action:
            self.prepare_new_text_box_from_selection(selected)
        elif chosen == ai_action:
            self.translate_new_selection_with_ai(selected)
        elif chosen == erase_now_action:
            self.erase_selected_area(selected)
        elif chosen == erase_mask_action:
            self.use_selection_as_erase_mask(selected)
        elif chosen == cancel_action:
            self.canvas.clear_selection()

    def load_page(self, project: ProjectManifest, page: PageRecord, *, preserve_view: bool = False) -> None:
        layout_snapshot = self._capture_page_switch_layout()
        if self.project is not None and self.page is not None and self.base_bytes:
            self._form_preview_timer.stop()
            self._autosave_timer.stop()
            self._commit_pending_form(write_to_disk=True, show_empty_warning=False)
        self.project = project
        self.page = page
        self.canvas.set_original_overlay_visible(False)
        original_path = project.path_for(page.prepared_file)
        self.original_bytes = original_path.read_bytes() if original_path and original_path.exists() else b""
        self.canvas.set_original_image(image_from_bytes(self.original_bytes) if self.original_bytes else QImage())
        self.refresh_compare_settings()
        base_path = project.path_for(page.edit_base_file) if page.edit_base_file else project.automatic_path(page)
        if not base_path or not base_path.exists():
            self.header.setText(f"Page {page.index} is unavailable")
            self.set_enabled(False)
            self.canvas.set_boxes([])
            return
        self.base_bytes = base_path.read_bytes()
        self.box_list.blockSignals(True)
        self.box_list.setCurrentRow(-1)
        self.box_list.clearSelection()
        self.box_list.blockSignals(False)
        self.boxes = copy.deepcopy(page.text_boxes)
        self._clear_pending_new_box()
        loaded_image = image_from_bytes(self.base_bytes)
        ownership_repairs = 0
        if not loaded_image.isNull() and self.boxes:
            ownership_repairs = normalise_automatic_ownership(
                self.boxes,
                (loaded_image.width(), loaded_image.height()),
                gap=max(1, self.overlap_gap.value()),
            )
        self.undo_stack.clear()
        self._page_dirty = False
        self._form_dirty = False
        self._active_form_box_id = ""
        self._form_original_box = None
        self._refresh_preview(preserve_view=preserve_view)
        self.canvas.clear_mask()
        self.canvas.clear_selection()
        self.header.setText(f"Edit page {page.index} — {page.source_relative}")
        self._refresh_box_list()
        self.set_enabled(True)
        self.restore_button.setEnabled(page.edited)
        self.approve_button.setText("Mark unreviewed" if page.reviewed else "Approve without changes")
        self._show_saved_audit()
        self.source_preview.clear()
        self.text_edit.clear()
        self.text_mode.setChecked(True)
        self.adjust_shape_button.setChecked(False)
        self.canvas.set_shape_edit_enabled(False)
        self.rotation.setValue(0.0)
        self.rendered_font_label.setText("Rendered size: —")
        self.autosave_status.setText("Autosave: ready — select a text box")
        self.canvas.set_overlap_policy(self.prevent_overlap.isChecked(), self.overlap_gap.value())
        self.canvas.set_mode("text")
        self._update_overlap_status()
        if ownership_repairs:
            self.status_message.emit(
                f"Separated {ownership_repairs} connected automatic caption boundary"
                f"{'ies' if ownership_repairs != 1 else 'y'} using the original OCR regions."
            )
        for delay in (0, 50, 140):
            QTimer.singleShot(
                delay,
                lambda snapshot=layout_snapshot: self._finish_page_switch_layout(snapshot),
            )

    def push_undo(self) -> None:
        self.undo_stack.append((self.base_bytes, copy.deepcopy(self.boxes)))
        if len(self.undo_stack) > 30:
            self.undo_stack.pop(0)

    def undo(self) -> None:
        if not self.undo_stack:
            return
        self.base_bytes, self.boxes = self.undo_stack.pop()
        self._refresh_preview()
        self._refresh_box_list()
        self.canvas.clear_mask()
        self.schedule_page_autosave("Autosave: saving undo…")
        self.status_message.emit("Undid the last editor change.")

    def _selected_box_id(self) -> str:
        row = self.box_list.currentRow()
        return self.boxes[row].id if 0 <= row < len(self.boxes) else ""

    def _update_rendered_font_label(self, preview_boxes: list[TextBox], metrics: list[object], active_id: str) -> None:
        if not active_id:
            self.rendered_font_label.setText("Rendered size: —")
            return
        box = next((item for item in preview_boxes if item.id == active_id), None)
        metric = next((item for item in metrics if getattr(item, "box_id", "") == active_id), None)
        if box is None or metric is None:
            self.rendered_font_label.setText("Rendered size: —")
            return
        used = int(getattr(metric, "used_font_size", box.font_size))
        requested = int(box.font_size)
        overflow = int(getattr(metric, "overflow", 0))
        if box.auto_fit and used < requested:
            message = f"Rendered size: {used}px — Auto-fit reduced it from {requested}px."
            message += " Turn Auto-fit off to force the exact selected size."
        elif box.auto_fit:
            message = f"Rendered size: {used}px — using the full selected size."
        else:
            message = f"Rendered size: {used}px — manual exact-size mode."
        if overflow:
            message += f" The checker detects about {overflow}px of overflow; enlarge the boundary or shorten the text if needed."
        self.rendered_font_label.setText(message)

    def _render_preview_boxes(
        self,
        preview_boxes: list[TextBox],
        *,
        active_id: str | None = None,
        canvas_boxes: list[TextBox] | None = None,
        preserve_view: bool = True,
    ) -> None:
        if not self.base_bytes:
            return
        if active_id is None:
            active_id = self._selected_box_id()
        visible_boxes = self.boxes if canvas_boxes is None else canvas_boxes
        self.preview_bytes, metrics = render_text_boxes_with_metrics(self.base_bytes, preview_boxes)
        self.canvas.set_image(image_from_bytes(self.preview_bytes), preserve_view=preserve_view)
        self.canvas.set_boxes(visible_boxes, active_id or "")
        if active_id:
            active = next((item for item in preview_boxes if item.id == active_id), None)
            if active is not None:
                self.canvas.set_selection(
                    QRect(active.x, active.y, active.width, active.height),
                    active_box_id=active.id,
                )
        self._update_rendered_font_label(preview_boxes, metrics, active_id or "")

    def _refresh_preview(self, *, preserve_view: bool = True) -> None:
        self._render_preview_boxes(self.boxes, preserve_view=preserve_view)

    def schedule_form_preview(self, *_args: object) -> None:
        if self._loading_box or not self.base_bytes:
            return
        row = self.box_list.currentRow()
        if row < 0 or row >= len(self.boxes):
            if self._pending_new_box_rect is None:
                return
            self._form_dirty = bool(self.text_edit.toPlainText().strip())
            self._page_dirty = self._page_dirty or self._form_dirty
            self._active_form_box_id = ""
            self.autosave_status.setText(
                "Autosave: new text box pending — keep typing; it will be inserted after a short pause"
            )
            self._form_preview_timer.start()
            if self._form_dirty:
                self._autosave_timer.start()
            return
        self._form_dirty = True
        self._page_dirty = True
        self._active_form_box_id = self.boxes[row].id
        self.autosave_status.setText("Autosave: pending — keep typing; changes save after a short pause")
        self._form_preview_timer.start()
        self._autosave_timer.start()

    def preview_form_changes(self) -> None:
        if self._loading_box or not self.base_bytes:
            return
        row = self.box_list.currentRow()
        if row < 0 or row >= len(self.boxes):
            if self._pending_new_box_rect is None:
                return
            pending_text = self.text_edit.toPlainText().strip()
            if not pending_text:
                self._refresh_preview()
                self.canvas.set_selection(self._pending_new_box_rect)
                self.rendered_font_label.setText("Rendered size: — start typing to preview this new box")
                return
            box = self._new_box_from_form(self._pending_new_box_rect)
            if box is None:
                return
            box.id = "__pending_new_text_box__"
            box.box_kind = "manual_overlay" if self._pending_new_keep_background else "manual"
            preview_boxes = copy.deepcopy(self.boxes) + [box]
            self._render_preview_boxes(preview_boxes, active_id=box.id, canvas_boxes=preview_boxes)
            return
        preview_boxes = copy.deepcopy(self.boxes)
        box = preview_boxes[row]
        pending_text = self.text_edit.toPlainText().strip()
        if pending_text:
            box.text = pending_text
        box.font_size = self.font_size.value()
        box.font_path = self.selected_font_path()
        box.auto_fit = self.auto_fit.isChecked()
        box.align = self.alignment.currentText()
        box.rotation = float(self.rotation.value())
        box.fill = self.fill_colour
        box.stroke = self.stroke_colour
        box.stroke_width = self.stroke_width.value()
        self._render_preview_boxes(preview_boxes)

    def _row_for_box_id(self, box_id: str) -> int:
        return next((index for index, box in enumerate(self.boxes) if box.id == box_id), -1)

    def _pending_box_from_form(self, row: int) -> TextBox | None:
        if row < 0 or row >= len(self.boxes):
            return None
        existing = self.boxes[row]
        text = self.text_edit.toPlainText().strip()
        if not text:
            return None
        rectangle = QRect(existing.x, existing.y, existing.width, existing.height)
        if self.canvas.active_box_id == existing.id and not self.canvas.selection.isNull():
            rectangle = self.canvas.selection.normalized()
        box = copy.deepcopy(existing)
        box.x = rectangle.x()
        box.y = rectangle.y()
        box.width = max(1, rectangle.width())
        box.height = max(1, rectangle.height())
        box.text = text
        box.source_text = self.source_preview.toPlainText().strip() or existing.source_text
        box.font_size = self.font_size.value()
        box.font_path = self.selected_font_path()
        box.auto_fit = self.auto_fit.isChecked()
        box.align = self.alignment.currentText()
        box.rotation = float(self.rotation.value())
        box.fill = self.fill_colour
        box.stroke = self.stroke_colour
        box.stroke_width = self.stroke_width.value()
        box.issue = ""
        return box

    def _update_box_list_item(self, row: int) -> None:
        if row < 0 or row >= len(self.boxes) or row >= self.box_list.count():
            return
        box = self.boxes[row]
        preview = box.text.replace("\n", " ")
        if len(preview) > 48:
            preview = preview[:45] + "…"
        flag = " ⚠" if box.issue else ""
        self.box_list.item(row).setText(f"{row + 1}. {preview}{flag}")

    def _clear_pending_new_box(self) -> None:
        self._pending_new_box_rect = None
        self._pending_new_keep_background = True
        self._pending_new_clean_base_bytes = b""
        self.add_box_button.setText("Add new text box")

    def _commit_pending_new_box(self, *, write_to_disk: bool, show_empty_warning: bool = True) -> bool:
        if self._pending_new_box_rect is None:
            return True
        text = self.text_edit.toPlainText().strip()
        if not text:
            if show_empty_warning:
                QMessageBox.warning(
                    self,
                    "New text box is empty",
                    "Type the text to place in this box, or cancel the selection.",
                )
            self.autosave_status.setText("Autosave paused: the new text box is empty")
            return False
        rectangle = QRect(self._pending_new_box_rect)
        box = self._new_box_from_form(rectangle)
        if box is None:
            return False
        pending_clean = self._pending_new_clean_base_bytes
        box.box_kind = "manual_overlay" if self._pending_new_keep_background or pending_clean else "manual"
        self.push_undo()
        if pending_clean:
            self.base_bytes = pending_clean
        self.boxes.append(box)
        row = len(self.boxes) - 1
        if box.box_kind != "manual_overlay" and self.prevent_overlap.isChecked() and not self._separate_box(row):
            self.base_bytes, self.boxes = self.undo_stack.pop()
            self._refresh_preview()
            return False
        box = self.boxes[row]
        if box.box_kind != "manual_overlay":
            self._clean_box(box)
        self._clear_pending_new_box()
        self._form_dirty = False
        self._page_dirty = True
        self._active_form_box_id = box.id
        self._form_original_box = copy.deepcopy(box)
        self._refresh_preview()
        self._refresh_box_list(select=row)
        if write_to_disk:
            return self._write_autosave()
        self.schedule_page_autosave("Autosave: saving new text box…")
        return True

    def _commit_pending_form(self, *, write_to_disk: bool, show_empty_warning: bool = True) -> bool:
        if self._pending_new_box_rect is not None:
            if self.text_edit.toPlainText().strip():
                return self._commit_pending_new_box(write_to_disk=write_to_disk, show_empty_warning=show_empty_warning)
            if write_to_disk:
                self._clear_pending_new_box()
                self._refresh_preview()
            return not show_empty_warning
        if not self._form_dirty:
            if write_to_disk and self._page_dirty:
                return self._write_autosave()
            return True
        row = self._row_for_box_id(self._active_form_box_id)
        if row < 0:
            return True
        pending = self._pending_box_from_form(row)
        if pending is None:
            if show_empty_warning:
                QMessageBox.warning(
                    self,
                    "Replacement text is empty",
                    "Enter replacement text before leaving this box, or choose Discard when prompted.",
                )
            self.autosave_status.setText("Autosave paused: replacement text is empty")
            return False
        if self._form_original_box is None or pending != self.boxes[row]:
            self.push_undo()
            self.boxes[row] = pending
            self._update_box_list_item(row)
            self._refresh_preview()
        self._form_dirty = False
        self._page_dirty = True
        self._form_original_box = copy.deepcopy(self.boxes[row])
        if write_to_disk:
            return self._write_autosave()
        self.autosave_status.setText("Autosave: changes applied in memory")
        return True

    def _write_autosave(self) -> bool:
        if not self.project or not self.page or not self.base_bytes:
            return False
        if not self._page_dirty:
            self.autosave_status.setText("Autosave: all changes saved")
            return True
        self.autosave_status.setText("Autosave: saving…")
        final_bytes = render_text_boxes(self.base_bytes, self.boxes)
        try:
            autosave_page_edit(
                self.project,
                self.page,
                self.base_bytes,
                final_bytes,
                copy.deepcopy(self.boxes),
            )
        except Exception as exc:
            self.autosave_status.setText(f"Autosave failed: {exc}")
            return False
        self.preview_bytes = final_bytes
        self._page_dirty = False
        self.restore_button.setEnabled(True)
        self.approve_button.setText("Approve without changes")
        stamp = datetime.now().strftime("%H:%M:%S")
        self.autosave_status.setText(f"Autosaved at {stamp} — page remains unreviewed until final save")
        return True

    def autosave_pending_changes(self) -> None:
        self._commit_pending_form(write_to_disk=True, show_empty_warning=False)

    def schedule_page_autosave(self, message: str = "Autosave: pending page changes") -> None:
        if not self.project or not self.page:
            return
        self._page_dirty = True
        self.autosave_status.setText(message)
        self._autosave_timer.start()

    def _discard_pending_form(self) -> None:
        self._form_preview_timer.stop()
        self._autosave_timer.stop()
        self._form_dirty = False
        if self._pending_new_box_rect is not None:
            self._clear_pending_new_box()
            self.text_edit.clear()
            self.source_preview.clear()
            self.canvas.clear_selection()
        self._refresh_preview()
        self.autosave_status.setText("Autosave: pending box changes discarded")

    def _resolve_pending_before_box_switch(self) -> bool:
        if not self._form_dirty and self._pending_new_box_rect is None:
            return True
        message = QMessageBox(self)
        message.setIcon(QMessageBox.Icon.Question)
        message.setWindowTitle("Save changes to this text box?")
        message.setText("This box has changes that have not autosaved yet.")
        message.setInformativeText(
            "Save applies and autosaves them, Discard restores the last saved box, and Cancel keeps editing this box."
        )
        message.setStandardButtons(
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel
        )
        message.setDefaultButton(QMessageBox.StandardButton.Save)
        result = message.exec()
        if result == QMessageBox.StandardButton.Save:
            self._form_preview_timer.stop()
            self._autosave_timer.stop()
            return self._commit_pending_form(write_to_disk=True, show_empty_warning=True)
        if result == QMessageBox.StandardButton.Discard:
            self._discard_pending_form()
            return True
        return False

    def selection_changed(self, rectangle: QRect) -> None:
        if rectangle.isNull():
            self.selection_label.setText("Draw a rectangle around a bubble or click an existing boundary")
            return
        shape_note = " • irregular boundary" if self.canvas.active_polygon else " • rectangular boundary"
        rotation_note = f" • rotation {self.canvas.active_rotation:.1f}°" if abs(self.canvas.active_rotation) >= 0.05 else ""
        self.selection_label.setText(
            f"x {rectangle.x()}, y {rectangle.y()}, width {rectangle.width()}, height {rectangle.height()}"
            f"{shape_note}{rotation_note} — drag the box, resize handles, or the blue rotation handle"
        )
        row = self.box_list.currentRow()
        if 0 <= row < len(self.boxes) and self.boxes[row].id == self.canvas.active_box_id:
            source = self.boxes[row].source_text
        elif self.project and self.page:
            source = source_text_for_rectangle(
                self.project,
                self.page,
                (rectangle.x(), rectangle.y(), rectangle.x() + rectangle.width(), rectangle.y() + rectangle.height()),
            )
        else:
            source = ""
        if source and source != self.source_preview.toPlainText():
            self.source_preview.setPlainText(source)

    def apply_erase(self) -> None:
        if not self.base_bytes:
            return
        mask = self.canvas.mask_image()
        if mask.isNull():
            return
        mask_bytes = qimage_to_png(mask)
        self.push_undo()
        try:
            self.base_bytes = inpaint_bytes(self.base_bytes, mask_bytes, radius=5)
        except Exception as exc:
            self.undo_stack.pop()
            QMessageBox.critical(self, "Erase failed", str(exc))
            return
        self._refresh_preview()
        self.canvas.clear_mask()
        self.schedule_page_autosave("Autosave: saving erased background…")
        self.status_message.emit("Painted text was removed locally and blended into the page.")

    def _new_box_from_form(self, rectangle: QRect, existing: TextBox | None = None) -> TextBox | None:
        rectangle = rectangle.normalized()
        if rectangle.width() < 5 or rectangle.height() < 5:
            QMessageBox.information(self, "Choose a text area", "Switch to box mode and draw a rectangle first.")
            return None
        text = self.text_edit.toPlainText().strip()
        if not text:
            QMessageBox.information(self, "Enter replacement text", "Type replacement dialogue or use the AI button first.")
            return None
        source = self.source_preview.toPlainText().strip()
        return TextBox(
            id=existing.id if existing else TextBox().id,
            x=rectangle.x(),
            y=rectangle.y(),
            width=rectangle.width(),
            height=rectangle.height(),
            text=text,
            font_size=self.font_size.value(),
            fill=self.fill_colour,
            stroke=self.stroke_colour,
            stroke_width=self.stroke_width.value(),
            align=self.alignment.currentText(),
            font_path=self.selected_font_path(),
            source_text=source or (existing.source_text if existing else ""),
            draft_text=existing.draft_text if existing else "",
            auto_fit=self.auto_fit.isChecked(),
            detected_box=existing.detected_box if existing else None,
            boundary_points=copy.deepcopy(existing.boundary_points) if existing else [],
            boundary_mode=(existing.boundary_mode if existing else "rectangle"),
            rotation=float(self.rotation.value()),
            box_kind=existing.box_kind if existing else "manual",
            issue="",
        )

    def _clean_box(self, box: TextBox) -> None:
        if not self.project or not self.page:
            return
        self.base_bytes = clean_editor_box(
            self.project,
            self.page,
            self.base_bytes,
            box,
            self.boxes,
            gap=max(1, self.overlap_gap.value() if self.prevent_overlap.isChecked() else 1),
        )

    def add_or_update_box(self) -> None:
        if self._pending_new_box_rect is not None:
            if self._commit_pending_new_box(write_to_disk=False, show_empty_warning=True):
                self.status_message.emit("New text box inserted and scheduled for autosave.")
            return
        rectangle = self.canvas.selection
        box = self._new_box_from_form(rectangle)
        if not box:
            return
        self.push_undo()
        self.boxes.append(box)
        if self.prevent_overlap.isChecked() and not self._separate_box(len(self.boxes) - 1):
            self.boxes.pop()
            self.undo_stack.pop()
            return
        box = self.boxes[-1]
        rectangle = QRect(box.x, box.y, box.width, box.height)
        self._clean_box(box)
        self._refresh_preview()
        self._refresh_box_list(select=len(self.boxes) - 1)
        self.schedule_page_autosave("Autosave: saving new text box…")
        self.status_message.emit("Replacement text box added and the original lettering was restored from the clean background.")

    def update_selected_box(self) -> None:
        row = self.box_list.currentRow()
        if row < 0 or row >= len(self.boxes):
            return
        existing = self.boxes[row]
        rectangle = self.canvas.selection if not self.canvas.selection.isNull() else QRect(
            existing.x, existing.y, existing.width, existing.height
        )
        box = self._new_box_from_form(rectangle, existing)
        if not box:
            return
        self.push_undo()
        self.boxes[row] = box
        if box.box_kind != "manual_overlay" and self.prevent_overlap.isChecked() and not self._separate_box(row):
            self.base_bytes, self.boxes = self.undo_stack.pop()
            self._refresh_preview()
            self._refresh_box_list(select=row)
            return
        box = self.boxes[row]
        rectangle = QRect(box.x, box.y, box.width, box.height)
        if box.box_kind != "manual_overlay":
            self._clean_box(box)
        self._refresh_preview()
        self._refresh_box_list(select=row)
        self._form_dirty = False
        self._form_original_box = copy.deepcopy(self.boxes[row])
        self.schedule_page_autosave("Autosave: saving applied text changes…")
        self.status_message.emit("Selected text box was updated, refitted and re-rendered.")

    def box_geometry_committed(self, box_id: str, rectangle: QRect, boundary_points: object) -> None:
        row = next((index for index, box in enumerate(self.boxes) if box.id == box_id), -1)
        if row < 0:
            return
        self.push_undo()
        box = self.boxes[row]
        box.x, box.y, box.width, box.height = rectangle.x(), rectangle.y(), rectangle.width(), rectangle.height()
        if isinstance(boundary_points, list):
            box.boundary_points = [
                [int(point[0]), int(point[1])]
                for point in boundary_points
                if isinstance(point, (list, tuple)) and len(point) == 2
            ]
            if len(box.boundary_points) >= 3 and box.boundary_mode not in {"auto", "manual"}:
                box.boundary_mode = "manual"
        if box.box_kind != "manual_overlay":
            self._clean_box(box)
        box.issue = ""
        self._refresh_preview()
        self._refresh_box_list(select=row)
        self.schedule_page_autosave("Autosave: saving resized boundary…")
        self.status_message.emit("Boundary moved/resized; its irregular shape and text were refitted together.")

    def box_polygon_committed(self, box_id: str, boundary_points: object) -> None:
        row = next((index for index, box in enumerate(self.boxes) if box.id == box_id), -1)
        if row < 0 or not isinstance(boundary_points, list):
            return
        cleaned = [
            [int(point[0]), int(point[1])]
            for point in boundary_points
            if isinstance(point, (list, tuple)) and len(point) == 2
        ]
        if len(cleaned) < 3:
            return
        self.push_undo()
        box = self.boxes[row]
        box.boundary_points = cleaned
        xs = [point[0] for point in cleaned]
        ys = [point[1] for point in cleaned]
        box.x = min(xs)
        box.y = min(ys)
        box.width = max(1, max(xs) - box.x)
        box.height = max(1, max(ys) - box.y)
        box.boundary_mode = "manual"
        if box.box_kind != "manual_overlay":
            self._clean_box(box)
        box.issue = ""
        self._refresh_preview()
        self._refresh_box_list(select=row)
        self._set_boundary_mode_combo("manual")
        self.adjust_shape_button.setChecked(True)
        self.schedule_page_autosave("Autosave: saving manual anchor changes…")
        self.status_message.emit("Manual boundary anchors were updated and the lettering was refitted inside the new shape.")

    def box_rotation_committed(self, box_id: str, angle: float) -> None:
        row = next((index for index, box in enumerate(self.boxes) if box.id == box_id), -1)
        if row < 0:
            return
        self.push_undo()
        self.boxes[row].rotation = float(angle)
        self.boxes[row].issue = ""
        self.rotation.blockSignals(True)
        self.rotation.setValue(float(angle))
        self.rotation.blockSignals(False)
        self._refresh_preview()
        self._refresh_box_list(select=row)
        self.schedule_page_autosave("Autosave: saving text rotation…")
        self.status_message.emit(f"Text rotation set to {angle:.1f}° and automatically refitted.")

    def canvas_box_clicked(self, box_id: str) -> None:
        row = next((index for index, box in enumerate(self.boxes) if box.id == box_id), -1)
        if row >= 0:
            self.box_list.setCurrentRow(row)

    def remove_selected_box(self) -> None:
        row = self.box_list.currentRow()
        if row < 0 or row >= len(self.boxes):
            return
        self.push_undo()
        self.boxes.pop(row)
        self._refresh_preview()
        self._refresh_box_list(select=min(row, len(self.boxes) - 1))
        self.canvas.clear_selection()
        self.schedule_page_autosave("Autosave: saving removed text box…")
        self.status_message.emit("Text box removed. The clean background remains underneath.")

    def _refresh_box_list(self, select: int = -1) -> None:
        previous_id = self._selected_box_id()
        self._loading_box = True
        self.box_list.blockSignals(True)
        self.box_list.clear()
        for index, box in enumerate(self.boxes, 1):
            preview = box.text.replace("\n", " ")
            if len(preview) > 48:
                preview = preview[:45] + "…"
            flag = " ⚠" if box.issue else ""
            self.box_list.addItem(f"{index}. {preview}{flag}")

        target = select if 0 <= select < self.box_list.count() else -1
        if target < 0 and previous_id:
            target = next((index for index, box in enumerate(self.boxes) if box.id == previous_id), -1)
        self.box_list.setCurrentRow(target)
        self.box_list.blockSignals(False)
        self._loading_box = False

        if 0 <= target < len(self.boxes):
            self._load_box_form(target, refresh_preview=False)
        else:
            self.canvas.set_boxes(self.boxes, "")
        self._update_overlap_status()

    def _load_box_form(self, row: int, *, refresh_preview: bool) -> None:
        if row < 0 or row >= len(self.boxes):
            self._active_form_box_id = ""
            self._form_dirty = False
            self._form_original_box = None
            return
        self._loading_box = True
        box = self.boxes[row]
        if not str(box.font_path or "").strip():
            box.font_path = self.automatic_translation_font_path()
        self.text_edit.setPlainText(box.text)
        self.source_preview.setPlainText(box.source_text)
        self.font_size.setValue(box.font_size)
        self.refresh_font_choices(box.font_path)
        self.auto_fit.setChecked(box.auto_fit)
        self.stroke_width.setValue(box.stroke_width)
        self.fill_colour = box.fill
        self.stroke_colour = box.stroke
        self.fill_button.setText(f"Text: {box.fill}")
        self.stroke_button.setText(f"Outline: {box.stroke}")
        self.alignment.setCurrentText(box.align)
        self.rotation.setValue(float(box.rotation or 0.0))
        has_shape = len(box.boundary_points) >= 3
        mode = box.boundary_mode if box.boundary_mode in {"rectangle", "auto", "manual"} else ("auto" if has_shape else "rectangle")
        if mode == "manual" and not has_shape:
            mode = "rectangle"
        self._set_boundary_mode_combo(mode)
        self.adjust_shape_button.blockSignals(True)
        self.adjust_shape_button.setChecked(has_shape and mode == "manual")
        self.adjust_shape_button.setEnabled(has_shape and mode == "manual")
        self.reset_shape_button.setEnabled(has_shape)
        self.adjust_shape_button.blockSignals(False)
        self.add_anchor_button.blockSignals(True)
        self.add_anchor_button.setChecked(False)
        self.add_anchor_button.blockSignals(False)
        self.add_anchor_button.setEnabled(has_shape and mode == "manual")
        self.remove_anchor_button.setEnabled(False)
        self.anchor_status.setText(f"{len(box.boundary_points)} anchors • click one to select" if has_shape and mode == "manual" else "No anchor selected")
        self.detect_boundary_button.setEnabled(mode == "auto")
        self.boundary_padding.setEnabled(mode == "auto")
        self.canvas.set_anchor_add_enabled(False)
        self.canvas.set_shape_edit_enabled(self.adjust_shape_button.isChecked() and has_shape and mode == "manual")
        self.canvas.set_boxes(self.boxes, box.id)
        self.canvas.set_selection(QRect(box.x, box.y, box.width, box.height), active_box_id=box.id)
        self.text_mode.setChecked(True)
        self.canvas.set_mode("text")
        self._active_form_box_id = box.id
        self._form_dirty = False
        self._form_original_box = copy.deepcopy(box)
        self._form_preview_timer.stop()
        self._autosave_timer.stop()
        self.autosave_status.setText("Autosave: all changes saved")
        self._loading_box = False
        self._update_overlap_status()
        if refresh_preview:
            self._refresh_preview()

    def box_selected(self, row: int) -> None:
        if self._loading_box or self._switch_in_progress:
            return
        new_id = self.boxes[row].id if 0 <= row < len(self.boxes) else ""
        previous_id = self._active_form_box_id
        if self._pending_new_box_rect is not None and new_id:
            target_id = new_id
            if self.text_edit.toPlainText().strip():
                if not self._resolve_pending_before_box_switch():
                    self._switch_in_progress = True
                    self.box_list.blockSignals(True)
                    self.box_list.setCurrentRow(-1)
                    self.box_list.blockSignals(False)
                    self._switch_in_progress = False
                    if self._pending_new_box_rect is not None:
                        self.canvas.set_selection(self._pending_new_box_rect)
                    QTimer.singleShot(0, self._focus_new_text_editor)
                    return
                target_row = self._row_for_box_id(target_id)
                if target_row >= 0:
                    self._switch_in_progress = True
                    self.box_list.setCurrentRow(target_row)
                    self._switch_in_progress = False
                    self._load_box_form(target_row, refresh_preview=True)
                return
            self._clear_pending_new_box()
            self._refresh_preview()
        if previous_id and new_id != previous_id and self._form_dirty:
            if not self._resolve_pending_before_box_switch():
                previous_row = self._row_for_box_id(previous_id)
                self._switch_in_progress = True
                self.box_list.blockSignals(True)
                self.box_list.setCurrentRow(previous_row)
                self.box_list.blockSignals(False)
                self._switch_in_progress = False
                if previous_row >= 0:
                    self.canvas.set_boxes(self.boxes, previous_id)
                    previous = self.boxes[previous_row]
                    self.canvas.set_selection(
                        QRect(previous.x, previous.y, previous.width, previous.height),
                        active_box_id=previous.id,
                    )
                return
        self._load_box_form(row, refresh_preview=True)


    def edit_selected_text(self) -> None:
        row = self.box_list.currentRow()
        if row < 0 or row >= len(self.boxes):
            QMessageBox.information(self, "Select a text box", "Click a bubble on the page or select it from the list first.")
            return
        self.text_edit.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.text_edit.selectAll()
        self.status_message.emit(
            "Type your own replacement wording. It previews immediately and autosaves after you pause; Apply changes still saves it instantly."
        )

    def reset_shape_to_rectangle(self) -> None:
        row = self.box_list.currentRow()
        if row < 0 or row >= len(self.boxes):
            return
        box = self.boxes[row]
        if len(box.boundary_points) < 3:
            return
        self.push_undo()
        box.boundary_points = []
        box.boundary_mode = "rectangle"
        box.issue = ""
        if box.box_kind != "manual_overlay":
            self._clean_box(box)
        self.adjust_shape_button.blockSignals(True)
        self.adjust_shape_button.setChecked(False)
        self.adjust_shape_button.setEnabled(False)
        self.adjust_shape_button.blockSignals(False)
        self.reset_shape_button.setEnabled(False)
        self.add_anchor_button.setEnabled(False)
        self.remove_anchor_button.setEnabled(False)
        self.anchor_status.setText("No anchor selected")
        self.canvas.set_shape_edit_enabled(False)
        self._set_boundary_mode_combo("rectangle")
        self._refresh_preview()
        self._refresh_box_list(select=row)
        self.schedule_page_autosave("Autosave: saving rectangular boundary…")
        self.status_message.emit("Irregular points were removed. Drag the green handles to adjust the rectangular boundary.")

    def _set_boundary_mode_combo(self, mode: str) -> None:
        index = self.boundary_mode.findData(mode)
        if index < 0:
            index = self.boundary_mode.findData("rectangle")
        self.boundary_mode.blockSignals(True)
        self.boundary_mode.setCurrentIndex(max(0, index))
        self.boundary_mode.blockSignals(False)

    @staticmethod
    def _rectangle_polygon(box: TextBox) -> list[list[int]]:
        right = box.x + max(1, box.width)
        bottom = box.y + max(1, box.height)
        return [[box.x, box.y], [right, box.y], [right, bottom], [box.x, bottom]]

    def boundary_mode_changed(self, _index: int) -> None:
        if self._loading_box:
            return
        row = self.box_list.currentRow()
        if row < 0 or row >= len(self.boxes):
            return
        mode = str(self.boundary_mode.currentData() or "manual")
        box = self.boxes[row]
        if mode == "manual":
            if len(box.boundary_points) < 3:
                self.push_undo()
                box.boundary_points = self._rectangle_polygon(box)
                box.issue = ""
            box.boundary_mode = "manual"
            self.detect_boundary_button.setEnabled(False)
            self.boundary_padding.setEnabled(False)
            self.adjust_shape_button.setEnabled(True)
            self.adjust_shape_button.setChecked(True)
            self.add_anchor_button.setEnabled(True)
            self.reset_shape_button.setEnabled(True)
            self._refresh_preview()
            self._refresh_box_list(select=row)
            self.schedule_page_autosave("Autosave: saving manual boundary mode…")
            self.status_message.emit(
                "Manual boundary mode is active. Drag yellow anchors, or use Add anchor and Remove anchor."
            )
        elif mode == "auto":
            box.boundary_mode = "auto"
            self.adjust_shape_button.blockSignals(True)
            self.adjust_shape_button.setChecked(False)
            self.adjust_shape_button.blockSignals(False)
            self.adjust_shape_button.setEnabled(False)
            self.add_anchor_button.blockSignals(True)
            self.add_anchor_button.setChecked(False)
            self.add_anchor_button.blockSignals(False)
            self.add_anchor_button.setEnabled(False)
            self.remove_anchor_button.setEnabled(False)
            self.anchor_status.setText("Automatic mode — press Run auto detection when ready")
            self.detect_boundary_button.setEnabled(True)
            self.boundary_padding.setEnabled(True)
            self.canvas.set_anchor_add_enabled(False)
            self.canvas.set_shape_edit_enabled(False)
            self.schedule_page_autosave("Autosave: saving automatic boundary mode…")
            self.status_message.emit(
                "Automatic boundary mode selected. Detection will not run until you press Run auto detection."
            )
        else:
            had_shape = len(box.boundary_points) >= 3
            if had_shape:
                self.push_undo()
                box.boundary_points = []
                box.issue = ""
                if box.box_kind != "manual_overlay":
                    self._clean_box(box)
            box.boundary_mode = "rectangle"
            self.adjust_shape_button.blockSignals(True)
            self.adjust_shape_button.setChecked(False)
            self.adjust_shape_button.blockSignals(False)
            self.adjust_shape_button.setEnabled(False)
            self.add_anchor_button.blockSignals(True)
            self.add_anchor_button.setChecked(False)
            self.add_anchor_button.blockSignals(False)
            self.add_anchor_button.setEnabled(False)
            self.remove_anchor_button.setEnabled(False)
            self.reset_shape_button.setEnabled(False)
            self.detect_boundary_button.setEnabled(False)
            self.boundary_padding.setEnabled(False)
            self.anchor_status.setText("Rectangle mode — drag the eight green resize handles")
            self.canvas.set_anchor_add_enabled(False)
            self.canvas.set_shape_edit_enabled(False)
            if had_shape:
                self._refresh_preview()
                self._refresh_box_list(select=row)
                self.schedule_page_autosave("Autosave: saving rectangular boundary mode…")
            self.status_message.emit("Rectangular boundary mode selected. Drag the green handles to fit the box.")

    def toggle_shape_edit(self, enabled: bool) -> None:
        row = self.box_list.currentRow()
        has_shape = 0 <= row < len(self.boxes) and len(self.boxes[row].boundary_points) >= 3
        manual_mode = 0 <= row < len(self.boxes) and self.boxes[row].boundary_mode == "manual"
        if enabled and not has_shape:
            self.adjust_shape_button.blockSignals(True)
            self.adjust_shape_button.setChecked(False)
            self.adjust_shape_button.blockSignals(False)
            self.canvas.set_shape_edit_enabled(False)
            QMessageBox.information(
                self,
                "No irregular shape yet",
                "Choose Manual anchor adjustment to create four starting anchors, or use automatic detection first.",
            )
            return
        if enabled and not manual_mode:
            self.adjust_shape_button.blockSignals(True)
            self.adjust_shape_button.setChecked(False)
            self.adjust_shape_button.blockSignals(False)
            QMessageBox.information(self, "Manual mode required", "Choose Manual anchor adjustment before editing anchor points.")
            return
        self.canvas.set_shape_edit_enabled(enabled and has_shape and manual_mode)
        self.add_anchor_button.setEnabled(enabled and has_shape and manual_mode)
        if not enabled:
            self.add_anchor_button.blockSignals(True)
            self.add_anchor_button.setChecked(False)
            self.add_anchor_button.blockSignals(False)
            self.canvas.set_anchor_add_enabled(False)
            self.remove_anchor_button.setEnabled(False)
        if enabled:
            self.status_message.emit("Drag the yellow anchors to match the bubble. Click Add anchor to create extra corners.")

    def toggle_add_anchor(self, enabled: bool) -> None:
        row = self.box_list.currentRow()
        allowed = (
            0 <= row < len(self.boxes)
            and self.boxes[row].boundary_mode == "manual"
            and len(self.boxes[row].boundary_points) >= 3
            and self.adjust_shape_button.isChecked()
        )
        if enabled and not allowed:
            self.add_anchor_button.blockSignals(True)
            self.add_anchor_button.setChecked(False)
            self.add_anchor_button.blockSignals(False)
            return
        self.canvas.set_anchor_add_enabled(enabled and allowed)
        if enabled:
            self.status_message.emit("Click close to a yellow polygon edge to insert a new anchor point.")

    def anchor_add_mode_finished(self) -> None:
        self.add_anchor_button.blockSignals(True)
        self.add_anchor_button.setChecked(False)
        self.add_anchor_button.blockSignals(False)

    def anchor_selection_changed(self, index: int, count: int) -> None:
        row = self.box_list.currentRow()
        manual_mode = 0 <= row < len(self.boxes) and self.boxes[row].boundary_mode == "manual"
        if index >= 0 and count >= 3 and manual_mode:
            self.anchor_status.setText(f"Anchor {index + 1} of {count} selected")
            self.remove_anchor_button.setEnabled(count > 3)
        elif manual_mode and count >= 3:
            self.anchor_status.setText(f"{count} anchors • click one to select")
            self.remove_anchor_button.setEnabled(False)
        else:
            self.anchor_status.setText("No anchor selected")
            self.remove_anchor_button.setEnabled(False)

    def remove_selected_anchor(self) -> None:
        if not self.canvas.remove_selected_anchor():
            QMessageBox.information(
                self,
                "Select an anchor",
                "Click a yellow anchor first. A manual polygon must keep at least three anchor points.",
            )

    def auto_find_boundary(self) -> None:
        if not self.project or not self.page:
            return
        row = self.box_list.currentRow()
        if row < 0 or row >= len(self.boxes):
            QMessageBox.information(
                self,
                "Select a text box",
                "Click the incorrect bubble first, then press Auto-find bubble shape.",
            )
            return
        original = self.project.path_for(self.page.prepared_file)
        if not original or not original.exists():
            QMessageBox.warning(self, "Original page unavailable", "The original prepared page is required for boundary detection.")
            return
        box = self.boxes[row]
        rectangle = (box.x, box.y, box.x + box.width, box.y + box.height)
        try:
            detection = detect_boundary(
                original.read_bytes(),
                rectangle,
                padding=self.boundary_padding.value(),
                exclusion_shapes=self._box_exclusion_shapes(row),
                exclusion_gap=self.overlap_gap.value() if self.prevent_overlap.isChecked() else 0,
            )
        except Exception as exc:
            QMessageBox.critical(self, "Boundary detection failed", str(exc))
            return
        if not detection or detection.confidence < 0.25:
            QMessageBox.information(
                self,
                "No reliable boundary found",
                "No conservative boundary could be separated from the artwork. Keep the rectangular handles, adjust the padding, or draw the box more tightly and try again.",
            )
            return
        self.push_undo()
        x1, y1, x2, y2 = detection.bbox
        new_rect = QRect(x1, y1, x2 - x1, y2 - y1)
        box.x, box.y, box.width, box.height = x1, y1, x2 - x1, y2 - y1
        box.boundary_points = copy.deepcopy(detection.points)
        box.boundary_mode = "auto"
        if self.prevent_overlap.isChecked():
            self._separate_box(row, show_error=False)
            box.boundary_mode = "auto"
            new_rect = QRect(box.x, box.y, box.width, box.height)
        normalise_automatic_ownership(
            self.boxes,
            (self.canvas.image.width(), self.canvas.image.height()),
            gap=max(1, self.overlap_gap.value()),
        )
        box = self.boxes[row]
        new_rect = QRect(box.x, box.y, box.width, box.height)
        self._clean_box(box)
        box.issue = ""
        self._refresh_preview()
        self._refresh_box_list(select=row)
        self._set_boundary_mode_combo("auto")
        self.adjust_shape_button.blockSignals(True)
        self.adjust_shape_button.setChecked(False)
        self.adjust_shape_button.blockSignals(False)
        self.adjust_shape_button.setEnabled(False)
        self.add_anchor_button.setEnabled(False)
        self.remove_anchor_button.setEnabled(False)
        self.reset_shape_button.setEnabled(True)
        self.canvas.set_anchor_add_enabled(False)
        self.canvas.set_shape_edit_enabled(False)
        self.anchor_status.setText("Automatic boundary detected — switch to Manual mode to edit anchors")
        self.schedule_page_autosave("Autosave: saving detected bubble boundary…")
        shape_name = "irregular" if detection.irregular else "contoured"
        self.status_message.emit(
            f"Found a {shape_name} bubble boundary at {int(detection.confidence * 100)}% confidence. "
            "Switch to Manual anchor adjustment only if it needs fine-tuning."
        )

    def automatic_translation_font_path(self) -> str:
        """Resolve the exact font file passed to the automatic manga renderer."""
        configured = str(self.settings_provider().get("font_path", "") or "").strip()
        return discover_comic_font(configured)

    def refresh_font_choices(self, selected_path: str | None = None) -> None:
        if not hasattr(self, "font_choice"):
            return
        current = selected_path
        if current is None and self.font_choice.count():
            current = str(self.font_choice.currentData() or "")
        default_path = self.automatic_translation_font_path()
        # Older boxes stored an empty path even though the automatic renderer had
        # resolved a real manga font. Treat empty as the automatic font so edits
        # do not silently fall back to Pillow's visually different default.
        if not current:
            current = default_path
        self.font_choice.blockSignals(True)
        self.font_choice.clear()
        default_label = "Automatic translation font"
        if default_path:
            default_label += f" ({default_path.rsplit('/', 1)[-1].rsplit(chr(92), 1)[-1]})"
        self.font_choice.addItem(default_label, default_path)
        known = {default_path.casefold()} if default_path else {""}
        for entry in available_fonts():
            if entry.path.casefold() in known:
                continue
            known.add(entry.path.casefold())
            self.font_choice.addItem(entry.name, entry.path)
        if current and current.casefold() not in known:
            name = current.rsplit("/", 1)[-1].rsplit(chr(92), 1)[-1] or "External font"
            self.font_choice.addItem(name, current)
        target = 0
        if current:
            for index in range(self.font_choice.count()):
                if str(self.font_choice.itemData(index) or "").casefold() == current.casefold():
                    target = index
                    break
        self.font_choice.setCurrentIndex(target)
        self.font_choice.blockSignals(False)

    def selected_font_path(self) -> str:
        if not hasattr(self, "font_choice"):
            return self.automatic_translation_font_path()
        selected = str(self.font_choice.currentData() or "").strip()
        return selected or self.automatic_translation_font_path()

    def add_custom_font(self) -> None:
        start = self.selected_font_path()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Add a font to Torii Kado",
            start,
            "Font files (*.ttf *.otf *.ttc)",
        )
        if not path:
            return
        try:
            entry = import_font(path)
        except Exception as exc:
            QMessageBox.critical(self, "Could not add font", str(exc))
            return
        self.refresh_font_choices(entry.path)
        self.schedule_form_preview()
        self.status_message.emit(f"Added {entry.name} to Torii Kado's font library and selected it for this box.")

    def choose_fill(self) -> None:
        colour = QColorDialog.getColor(QColor(self.fill_colour), self, "Choose text colour")
        if colour.isValid():
            self.fill_colour = colour.name()
            self.fill_button.setText(f"Text: {self.fill_colour}")
            self.schedule_form_preview()

    def choose_stroke(self) -> None:
        colour = QColorDialog.getColor(QColor(self.stroke_colour), self, "Choose outline colour")
        if colour.isValid():
            self.stroke_colour = colour.name()
            self.stroke_button.setText(f"Outline: {self.stroke_colour}")
            self.schedule_form_preview()

    def translate_selected_box(self) -> None:
        if not self.project or not self.page or self._translation_worker or self._selection_ocr_worker:
            return
        rectangle = QRect(self.canvas.selection)
        row = self.box_list.currentRow()
        existing = self.boxes[row] if 0 <= row < len(self.boxes) else None
        source = (existing.source_text if existing else "").strip()
        if not source and not rectangle.isNull():
            source = source_text_for_rectangle(
                self.project,
                self.page,
                (rectangle.x(), rectangle.y(), rectangle.x() + rectangle.width(), rectangle.y() + rectangle.height()),
            )
        if not source:
            if rectangle.isNull() or rectangle.width() < 5 or rectangle.height() < 5:
                QMessageBox.information(
                    self,
                    "Choose the source lettering",
                    "Draw a rectangle tightly around the untranslated source lettering, then choose AI translate and create text box again.",
                )
                return
            self._start_selected_area_ocr(rectangle, existing, row)
            return
        self._start_selected_text_translation(source, rectangle, existing, row)

    def _start_selected_area_ocr(self, rectangle: QRect, existing: TextBox | None, row: int) -> None:
        if not self.project or not self.page or not self.original_bytes or not self.base_bytes:
            return
        settings = dict(self.settings_provider())
        project_id = self.project.id
        page_index = self.page.index
        selected = QRect(rectangle.normalized())
        worker = FunctionWorker(
            recognise_selection,
            self.original_bytes,
            self.base_bytes,
            (selected.x(), selected.y(), selected.x() + selected.width(), selected.y() + selected.height()),
            settings,
        )
        self._selection_ocr_worker = worker
        self.ai_translate_button.setEnabled(False)
        self.audit_summary.setText(
            "No saved OCR covered this selection. Torii is reading the selected source directly and preparing a clean background…"
        )
        self.status_message.emit("Reading the selected untranslated lettering with the configured local OCR…")

        def completed(result: object) -> None:
            if not isinstance(result, SelectionRecognition):
                raise TypeError("The selected-area OCR returned an invalid result.")
            if not self.project or not self.page or self.project.id != project_id or self.page.index != page_index:
                return
            source = result.source_text.strip()
            self.source_preview.setPlainText(source)
            if existing is None and self._pending_new_box_rect is not None:
                self._pending_new_clean_base_bytes = result.cleaned_page_bytes
                self._pending_new_keep_background = True
            self.status_message.emit(
                f"Recognised the selected source with {result.method}. Localising it into natural {self.project.target_language_name}…"
            )
            self._start_selected_text_translation(source, selected, existing, row)

        def failed(message: str, trace: str) -> None:
            QMessageBox.critical(
                self,
                "Selected-area OCR failed",
                message
                + "\n\nTry drawing the boundary more tightly around the lettering, or select Manga OCR in Settings and retry.",
            )

        worker.signals.result.connect(completed)
        worker.signals.error.connect(failed)
        worker.signals.finished.connect(self._selected_area_ocr_finished)
        self.thread_pool.start(worker)

    def _selected_area_ocr_finished(self) -> None:
        self._selection_ocr_worker = None
        if self._translation_worker is None:
            self._create_box_after_translation = False
            self.ai_translate_button.setEnabled(bool(self.page))
            self._show_saved_audit()

    def _start_selected_text_translation(
        self,
        source: str,
        rectangle: QRect,
        existing: TextBox | None,
        row: int,
    ) -> None:
        if not self.project or not self.page or self._translation_worker:
            return
        source = source.strip()
        if not source:
            QMessageBox.information(
                self,
                "No source text found",
                "Torii Kado could not read source text from this selection. Tighten the box around the lettering and try again.",
            )
            return
        settings = self.settings_provider()
        current = self.text_edit.toPlainText().strip()
        prompt = self.project.prompt.strip()
        fit_note = (
            f"This is one selected manga lettering box measuring {rectangle.width()} by {rectangle.height()} pixels. "
            "Translate the source as natural, publication-quality dialogue or narration, not word-for-word Japanese. "
            "Restructure the sentence for fluent target-language grammar while preserving meaning, tone and story context. "
            "Keep it concise enough to fit and return only the final reader-facing lettering."
        )
        if current:
            fit_note += " Improve this current draft rather than explaining it: " + current
        prompt = (prompt + "\n" + fit_note).strip()
        worker = make_text_translation_worker(
            str(settings.get("ollama_url", "http://127.0.0.1:11434")),
            str(settings.get("localisation_model") or settings.get("ollama_model", "qwen3:8b")),
            source,
            self.project.target_language_name,
            self.project.context,
            prompt,
            str(settings.get("hardware_mode", "auto")),
        )
        self._translation_worker = worker
        self.ai_translate_button.setEnabled(False)
        self.audit_summary.setText("AI is localising the selected source and fitting the replacement lettering…")

        def completed(result: object) -> None:
            text = str(result).strip()
            self.text_edit.setPlainText(text)
            self.source_preview.setPlainText(source)
            if existing is not None and 0 <= row < len(self.boxes):
                self.push_undo()
                self.boxes[row].text = text
                self.boxes[row].source_text = source
                self.boxes[row].issue = ""
                self._refresh_preview()
                self._refresh_box_list(select=row)
                self.schedule_page_autosave("Autosave: saving AI-rewritten text…")
                self.status_message.emit("AI translation was inserted into the selected bubble and automatically refitted.")
            else:
                if self._create_box_after_translation:
                    self.add_or_update_box()
                    self.status_message.emit(
                        "The missed source lettering was recognised, removed, infilled and replaced with a new editable translation box."
                    )
                else:
                    self.status_message.emit("AI translation is ready. Press Add new text box to insert it.")

        worker.signals.result.connect(completed)
        worker.signals.error.connect(lambda message, trace: QMessageBox.critical(self, "Selected-box translation failed", message))
        worker.signals.finished.connect(self._selected_translation_finished)
        self.thread_pool.start(worker)

    def _selected_translation_finished(self) -> None:
        self._translation_worker = None
        self._create_box_after_translation = False
        if self._selection_ocr_worker is None:
            self.ai_translate_button.setEnabled(bool(self.page))
            self._show_saved_audit()

    @staticmethod
    def _saved_audit_counts(issues: list[str]) -> tuple[int, int, int, int]:
        untranslated = sum("untranslated" in issue.casefold() for issue in issues)
        overflow = sum(
            any(token in issue.casefold() for token in ("overflow", "exceeds its boundary", "not fully contained"))
            for issue in issues
        )
        small = sum(
            "too small" in issue.casefold() or ("fitted text is only" in issue.casefold() and "px" in issue.casefold())
            for issue in issues
        )
        overlap = sum("overlap" in issue.casefold() for issue in issues)
        return untranslated, overflow, small, overlap

    @staticmethod
    def _audit_child(label: str, value: str) -> QTreeWidgetItem | None:
        cleaned = str(value or "").strip()
        if not cleaned:
            return None
        child = QTreeWidgetItem([f"{label}: {cleaned}"])
        child.setToolTip(0, cleaned)
        return child

    def _add_audit_detail(self, detail: AuditIssueDetail) -> None:
        item = QTreeWidgetItem([f"▸ {detail.title}"])
        item.setData(0, Qt.ItemDataRole.UserRole, detail)
        item.setToolTip(0, "Click to expand this finding and highlight its location on the page.")
        for label, value in (
            ("Finding", detail.finding),
            ("Suggested fix", detail.suggestion),
            ("Location", detail.location),
            ("Source OCR", detail.source_text),
            ("Current English", detail.current_text),
        ):
            child = self._audit_child(label, value)
            if child is not None:
                item.addChild(child)
        self.audit_list.addTopLevelItem(item)

    def _focus_audit_detail(self, detail: AuditIssueDetail) -> None:
        if detail.related_indexes and self.page and self.page.text_boxes:
            first = detail.related_indexes[0] - 1
            if 0 <= first < len(self.boxes):
                self.box_list.setCurrentRow(first)
        if detail.rectangle:
            x1, y1, x2, y2 = detail.rectangle
            rectangle = QRect(x1, y1, max(1, x2 - x1), max(1, y2 - y1))
            active_id = ""
            if detail.related_indexes:
                first = detail.related_indexes[0] - 1
                if 0 <= first < len(self.boxes):
                    active_id = self.boxes[first].id
            self.canvas.set_selection(rectangle, active_box_id=active_id)
            self.canvas.focus_on_rectangle(rectangle)
            self.text_mode.setChecked(True)
            self.canvas.set_mode("text")
        self.status_message.emit(
            "Self-check finding selected. Review the expanded suggestion and the highlighted page region."
        )

    def audit_item_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        root = item if item.parent() is None else item.parent()
        if root is None:
            return
        detail = root.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(detail, AuditIssueDetail):
            return
        if item.parent() is None:
            expanded = not root.isExpanded()
            root.setExpanded(expanded)
            root.setText(0, f"{'▾' if expanded else '▸'} {detail.title}")
        self._focus_audit_detail(detail)

    def _show_audit(self, audit: PageAudit) -> None:
        label = {
            "pass": "PASS",
            "warning": "CHECK",
            "needs_fix": "NEEDS FIX",
            "unchecked": "NOT CHECKED",
        }.get(audit.status, audit.status.upper())
        self.audit_summary.setText(
            f"{label} — score {audit.score}/100 • {audit.box_count} editable/detected box(es) • "
            f"{audit.untranslated_count} untranslated • {audit.overflow_count} overflow • "
            f"{audit.small_text_count} too small • {audit.overlap_count} overlap"
        )
        self.audit_list.clear()
        if audit.issues and self.project and self.page:
            for issue in audit.issues:
                self._add_audit_detail(describe_audit_issue(self.project, self.page, issue))
        else:
            item = QTreeWidgetItem(["✓ No untranslated text, boundary overflow, overlap or text-size problems were found."])
            item.setToolTip(0, "This page passed every enabled self-check.")
            self.audit_list.addTopLevelItem(item)

    def _show_saved_audit(self) -> None:
        if not self.page:
            return
        untranslated, overflow, small, overlap = self._saved_audit_counts(list(self.page.audit_issues))
        audit = PageAudit(
            status=self.page.audit_status,
            score=self.page.audit_score,
            issues=list(self.page.audit_issues),
            box_count=len(self.page.text_boxes),
            untranslated_count=untranslated,
            overflow_count=overflow,
            small_text_count=small,
            overlap_count=overlap,
            checked_at=self.page.audit_checked_at,
        )
        self._show_audit(audit)

    def check_page(self) -> None:
        if not self.project or not self.page or self._active_worker:
            return
        self._form_preview_timer.stop()
        self._autosave_timer.stop()
        if not self._commit_pending_form(write_to_disk=True, show_empty_warning=True):
            return
        settings = self.settings_provider()
        worker = FunctionWorker(audit_page, self.project, self.page, settings, deep_grammar=True)
        self._active_worker = worker
        self.set_busy(True, "Checking OCR coverage, untranslated text, grammar/style, boundaries, overlap and fitted text size…")

        def completed(result: object) -> None:
            if isinstance(result, PageAudit):
                self._show_audit(result)
                self.page_changed.emit()
                self.status_message.emit(f"Page {self.page.index if self.page else ''} self-check completed: {result.status.replace('_', ' ')}.")

        worker.signals.result.connect(completed)
        worker.signals.error.connect(lambda message, trace: QMessageBox.critical(self, "Page check failed", message))
        worker.signals.finished.connect(self._review_worker_finished)
        self.thread_pool.start(worker)

    def fix_current_page(self) -> None:
        if not self.project or not self.page or self._active_worker:
            return
        self._form_preview_timer.stop()
        self._autosave_timer.stop()
        if not self._commit_pending_form(write_to_disk=True, show_empty_warning=True):
            return
        settings = self.settings_provider()
        worker = FunctionWorker(fix_page, self.project, self.page, settings)
        self._active_worker = worker
        self.set_busy(True, "FIX is re-reading the original regions, re-localising the page and rebuilding editable fitted boxes…")

        def completed(result: object) -> None:
            if not isinstance(result, PageFixResult) or not self.project:
                return
            refreshed = PROJECTS.get(self.project.id, refresh=True)
            if refreshed:
                self.project = refreshed
                self.page = next((item for item in refreshed.pages if item.index == result.page_index), self.page)
            if self.page:
                self.load_page(self.project, self.page)
            self._show_audit(result.audit)
            self.page_changed.emit()
            warning_note = f" {len(result.warnings)} non-fatal warning(s) were recorded." if result.warnings else ""
            self.status_message.emit(
                f"FIX rebuilt {result.box_count} editable bubble(s) on page {result.page_index}.{warning_note}"
            )

        worker.signals.result.connect(completed)
        worker.signals.error.connect(lambda message, trace: QMessageBox.critical(self, "Page FIX failed", message))
        worker.signals.finished.connect(self._review_worker_finished)
        self.thread_pool.start(worker)

    def _review_worker_finished(self) -> None:
        self._active_worker = None
        self.set_busy(False)

    def save_page(self) -> None:
        if not self.project or not self.page or not self.base_bytes:
            return
        self._form_preview_timer.stop()
        self._autosave_timer.stop()
        if not self._commit_pending_form(write_to_disk=False, show_empty_warning=True):
            return
        final_bytes = render_text_boxes(self.base_bytes, self.boxes)
        try:
            save_page_edit(self.project, self.page, self.base_bytes, final_bytes, copy.deepcopy(self.boxes))
            audit = audit_page(self.project, self.page, self.settings_provider(), save=True)
        except Exception as exc:
            QMessageBox.critical(self, "Could not save page", str(exc))
            return
        self.preview_bytes = final_bytes
        self._page_dirty = False
        self._form_dirty = False
        self.autosave_status.setText("Saved and reviewed — all changes are current")
        self.restore_button.setEnabled(True)
        self.approve_button.setText("Mark unreviewed")
        self._show_audit(audit)
        self.page_changed.emit()
        self.status_message.emit(f"Saved corrections and rechecked page {self.page.index}.")

    def approve_page(self) -> None:
        if not self.project or not self.page:
            return
        self._form_preview_timer.stop()
        self._autosave_timer.stop()
        if not self._commit_pending_form(write_to_disk=True, show_empty_warning=True):
            return
        mark_reviewed(self.project, self.page, not self.page.reviewed)
        self.approve_button.setText("Mark unreviewed" if self.page.reviewed else "Approve without changes")
        self.page_changed.emit()
        self.status_message.emit(
            f"Page {self.page.index} marked {'approved' if self.page.reviewed else 'unreviewed'}."
        )

    def restore_page(self) -> None:
        if not self.project or not self.page or not self.page.edited:
            return
        response = QMessageBox.question(
            self,
            "Restore automatic translation",
            "Remove the saved correction, editable boxes and audit result, then restore the automatically translated page?",
        )
        if response != QMessageBox.StandardButton.Yes:
            return
        restore_automatic_page(self.project, self.page)
        self.page.audit_status = "unchecked"
        self.page.audit_score = 0
        self.page.audit_issues = []
        self.page.audit_checked_at = ""
        self.project.save()
        self.load_page(self.project, self.page)
        self.page_changed.emit()
        self.status_message.emit(f"Restored page {self.page.index} to the automatic translation.")

    def shutdown(self) -> None:
        """Flush editor state before the application process exits."""
        self._form_preview_timer.stop()
        self._autosave_timer.stop()
        self._layout_save_timer.stop()
        self._commit_pending_form(write_to_disk=True, show_empty_warning=False)
        self.save_workspace_layout()

    def closeEvent(self, event: object) -> None:  # type: ignore[override]
        self.shutdown()
        super().closeEvent(event)  # type: ignore[arg-type]
