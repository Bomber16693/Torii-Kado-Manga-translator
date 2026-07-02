from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer
from PySide6.QtWidgets import QApplication, QLayout, QLayoutItem, QSizePolicy, QWidget


class FlowLayout(QLayout):
    """A non-stretching wrapping layout with dependable height-for-width.

    The earlier implementation positioned wrapped controls correctly, but a
    plain QWidget could retain the old one-line height until the user resized
    the window. On Windows at fractional DPI that clipped entire rows of
    buttons. FlowWidget below owns this layout and explicitly synchronises its
    height whenever its width or a child's visibility changes.
    """

    def __init__(
        self,
        parent: QWidget | None = None,
        margin: int = 0,
        horizontal_spacing: int = 7,
        vertical_spacing: int = 7,
    ) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._h_space = horizontal_spacing
        self._v_space = vertical_spacing
        self.setContentsMargins(margin, margin, margin, margin)

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802 - Qt API
        self._items.append(item)
        self.invalidate()

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802 - Qt API
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802 - Qt API
        if not 0 <= index < len(self._items):
            return None
        item = self._items.pop(index)
        self.invalidate()
        return item

    def expandingDirections(self) -> Qt.Orientations:  # noqa: N802 - Qt API
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        return self._do_layout(QRect(0, 0, max(1, width), 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802 - Qt API
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        minimum = self.minimumSize()
        parent = self.parentWidget()
        width = parent.contentsRect().width() if parent is not None and parent.width() > 1 else minimum.width()
        return QSize(minimum.width(), self.heightForWidth(max(1, width)))

    def minimumSize(self) -> QSize:  # noqa: N802 - Qt API
        width = 0
        height = 0
        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            hint = self._item_hint(item)
            width = max(width, hint.width())
            height = max(height, hint.height())
        margins = self.contentsMargins()
        return QSize(
            width + margins.left() + margins.right(),
            height + margins.top() + margins.bottom(),
        )

    @staticmethod
    def _item_hint(item: QLayoutItem) -> QSize:
        widget = item.widget()
        if widget is None:
            return item.sizeHint().expandedTo(item.minimumSize())
        # QWidget.sizeHint() remains the natural label/control size even after a
        # previous bad layout temporarily stretched the widget across a row.
        return widget.sizeHint().expandedTo(widget.minimumSizeHint()).expandedTo(widget.minimumSize())

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        margins = self.contentsMargins()
        effective = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        available_width = max(1, effective.width())
        x = effective.x()
        y = effective.y()
        line_height = 0
        visible_items = 0

        for item in self._items:
            widget = item.widget()
            # isHidden() only excludes controls explicitly hidden by responsive
            # mode; it does not incorrectly exclude every child before its
            # parent is first shown.
            if widget is not None and widget.isHidden():
                continue
            hint = self._item_hint(item)
            item_width = min(max(1, hint.width()), available_width)
            item_height = max(1, hint.height())
            next_x = x + item_width + self._h_space
            if visible_items and x > effective.x() and next_x - self._h_space > effective.right() + 1:
                x = effective.x()
                y += line_height + self._v_space
                next_x = x + item_width + self._h_space
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), QSize(item_width, item_height)))
            x = next_x
            line_height = max(line_height, item_height)
            visible_items += 1

        if not visible_items:
            return margins.top() + margins.bottom()
        return y + line_height - rect.y() + margins.bottom()


class FlowWidget(QWidget):
    """QWidget wrapper that always reserves the exact wrapped-flow height."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        margin: int = 0,
        horizontal_spacing: int = 7,
        vertical_spacing: int = 7,
    ) -> None:
        super().__init__(parent)
        self.flow = FlowLayout(
            self,
            margin=margin,
            horizontal_spacing=horizontal_spacing,
            vertical_spacing=vertical_spacing,
        )
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._syncing_height = False
        self._reflow_queued = False

    def addWidget(self, widget: QWidget) -> None:  # noqa: N802 - Qt-style convenience
        self.flow.addWidget(widget)
        self.queue_reflow()

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        return self.flow.heightForWidth(max(1, width))

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        minimum = self.flow.minimumSize()
        width = self.contentsRect().width() if self.width() > 1 else minimum.width()
        return QSize(minimum.width(), self.heightForWidth(width))

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return self.sizeHint()

    def queue_reflow(self) -> None:
        if self._reflow_queued:
            return
        self._reflow_queued = True
        QTimer.singleShot(0, self.reflow)

    def reflow(self) -> None:
        self._reflow_queued = False
        if self._syncing_height:
            return
        self._syncing_height = True
        try:
            self.flow.invalidate()
            width = max(1, self.contentsRect().width())
            required = max(0, self.flow.heightForWidth(width))
            if self.minimumHeight() != required or self.maximumHeight() != required:
                self.setFixedHeight(required)
            self.flow.activate()
            self.updateGeometry()
        finally:
            self._syncing_height = False

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self.reflow()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self.queue_reflow()


def refresh_flow_widgets(root: QWidget) -> None:
    """Force all wrapped rows to settle after a stacked page becomes visible."""

    widgets: list[FlowWidget] = []
    if isinstance(root, FlowWidget):
        widgets.append(root)
    widgets.extend(root.findChildren(FlowWidget))
    for widget in widgets:
        widget.reflow()
    layout = root.layout()
    if layout is not None:
        layout.invalidate()
        layout.activate()
    root.updateGeometry()


def bounded_window_size(preferred: QSize, minimum: QSize, coverage: float = 0.94) -> QSize:
    """Return a logical-pixel window size that fits the current desktop."""

    screen = QApplication.primaryScreen()
    if screen is None:
        return preferred.expandedTo(minimum)
    available = screen.availableGeometry().size()
    limit = QSize(max(1, int(available.width() * coverage)), max(1, int(available.height() * coverage)))
    return QSize(
        max(minimum.width(), min(preferred.width(), limit.width())),
        max(minimum.height(), min(preferred.height(), limit.height())),
    )


def fit_dialog_to_screen(dialog: QWidget, preferred: QSize, minimum: QSize = QSize(420, 340)) -> None:
    """Keep a dialog within the usable desktop at high DPI."""

    dialog.setMinimumSize(minimum)
    dialog.resize(bounded_window_size(preferred, minimum, coverage=0.90))
