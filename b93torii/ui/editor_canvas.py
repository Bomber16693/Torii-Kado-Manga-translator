from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSizeF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeyEvent, QMouseEvent, QPainter, QPen, QPolygonF, QWheelEvent
from PySide6.QtWidgets import QWidget

from ..box_geometry import intersection_pixels
from ..models import TextBox


class EditorCanvas(QWidget):
    selection_changed = Signal(object)
    # Emitted only after the user finishes drawing a brand-new rectangle.
    # Arguments: image-space QRect and global cursor position for the action menu.
    selection_created = Signal(object, object)
    mask_changed = Signal(bool)
    box_clicked = Signal(str)
    # box id, new rectangle, transformed irregular boundary points
    box_geometry_committed = Signal(str, object, object)
    box_polygon_committed = Signal(str, object)
    box_rotation_committed = Signal(str, float)
    anchor_selection_changed = Signal(int, int)
    anchor_add_mode_finished = Signal()
    overlap_state_changed = Signal(object)
    overlap_guard_message = Signal(str)
    zoom_changed = Signal(int)

    _HANDLE_NAMES = ("nw", "n", "ne", "e", "se", "s", "sw", "w")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # The canvas scales its page internally, so it does not need to force
        # a large top-level window. This keeps the correction editor usable on
        # 1366×768 laptops at 125–175% Windows display scaling.
        self.setMinimumSize(120, 120)
        self.setMouseTracking(True)
        self._image = QImage()
        self._original_image = QImage()
        self._show_original_overlay = False
        self._original_overlay_opacity = 1.0
        self._mask = QImage()
        self._mode = "erase"
        self._shape_edit_enabled = False
        self._anchor_add_enabled = False
        self._brush_size = 32
        self._drawing = False
        self._last_image_point: QPoint | None = None
        self._selection_start: QPoint | None = None
        self._selection = QRect()
        self._display_rect = QRectF()
        self._zoom_factor = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self._panning = False
        self._space_pressed = False
        self._pan_last_position = QPointF()
        self._boxes: dict[str, QRect] = {}
        self._box_polygons: dict[str, list[QPoint]] = {}
        self._box_rotations: dict[str, float] = {}
        self._active_box_id = ""
        self._interaction = ""
        self._resize_handle = ""
        self._vertex_index = -1
        self._selected_vertex_index = -1
        self._vertex_moved = False
        self._drag_origin: QPoint | None = None
        self._original_selection = QRect()
        self._original_polygon: list[QPoint] = []
        self._active_rotation = 0.0
        self._prevent_overlap = True
        self._minimum_gap = 2
        self._last_overlap_pixels = 0
        self._overlapping_box_ids: set[str] = set()
        self._blocked_overlap_ids: set[str] = set()
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    @property
    def zoom_percent(self) -> int:
        return int(round(self._zoom_factor * 100))

    @property
    def display_rect(self) -> QRectF:
        return QRectF(self._display_rect if not self._display_rect.isEmpty() else self._fit_rect())

    def set_zoom_percent(self, percent: int, anchor: QPointF | None = None) -> None:
        if self._image.isNull():
            return
        old_rect = QRectF(self._display_rect if not self._display_rect.isEmpty() else self._fit_rect())
        old_zoom = self._zoom_factor
        new_zoom = max(0.25, min(8.0, float(percent) / 100.0))
        if abs(new_zoom - old_zoom) < 0.0001:
            return
        anchor_point = anchor or QPointF(self.width() / 2.0, self.height() / 2.0)
        if old_rect.isEmpty():
            self._zoom_factor = new_zoom
            self._pan_offset = QPointF()
        else:
            u = (anchor_point.x() - old_rect.x()) / max(1.0, old_rect.width())
            v = (anchor_point.y() - old_rect.y()) / max(1.0, old_rect.height())
            self._zoom_factor = new_zoom
            base = self._base_scaled_size()
            new_width = base.width() * self._zoom_factor
            new_height = base.height() * self._zoom_factor
            centred_x = (self.width() - new_width) / 2.0
            centred_y = (self.height() - new_height) / 2.0
            desired_x = anchor_point.x() - u * new_width
            desired_y = anchor_point.y() - v * new_height
            self._pan_offset = QPointF(desired_x - centred_x, desired_y - centred_y)
            self._clamp_pan()
        self._display_rect = self._fit_rect()
        self.zoom_changed.emit(self.zoom_percent)
        self.update()

    def zoom_in(self) -> None:
        self.set_zoom_percent(int(round(self.zoom_percent * 1.25)))

    def zoom_out(self) -> None:
        self.set_zoom_percent(int(round(self.zoom_percent / 1.25)))

    def reset_zoom(self) -> None:
        self._zoom_factor = 1.0
        self._pan_offset = QPointF()
        self._display_rect = self._fit_rect()
        self.zoom_changed.emit(100)
        self.update()

    def focus_on_rectangle(self, rectangle: QRect, *, margin: float = 1.7) -> None:
        """Zoom and pan so an image-space audit region is easy to inspect."""
        if self._image.isNull() or self.width() <= 0 or self.height() <= 0:
            return
        target = rectangle.normalized().intersected(self._image.rect())
        if target.width() < 2 or target.height() < 2:
            return
        base = self._base_scaled_size()
        if base.isEmpty():
            return
        base_scale = base.width() / max(1.0, float(self._image.width()))
        available_width = max(80.0, self.width() * 0.78)
        available_height = max(80.0, self.height() * 0.72)
        desired_scale = min(
            available_width / max(1.0, target.width() * max(1.0, float(margin))),
            available_height / max(1.0, target.height() * max(1.0, float(margin))),
        )
        self._zoom_factor = max(1.0, min(8.0, desired_scale / max(0.0001, base_scale)))
        display_width = base.width() * self._zoom_factor
        display_height = base.height() * self._zoom_factor
        u = target.center().x() / max(1.0, float(self._image.width()))
        v = target.center().y() / max(1.0, float(self._image.height()))
        centred_x = (self.width() - display_width) / 2.0
        centred_y = (self.height() - display_height) / 2.0
        desired_x = self.width() / 2.0 - u * display_width
        desired_y = self.height() / 2.0 - v * display_height
        self._pan_offset = QPointF(desired_x - centred_x, desired_y - centred_y)
        self._clamp_pan()
        self._display_rect = self._fit_rect()
        self.zoom_changed.emit(self.zoom_percent)
        self.update()

    def _base_scaled_size(self) -> QSizeF:
        if self._image.isNull() or self.width() <= 0 or self.height() <= 0:
            return QSizeF()
        scale = min(self.width() / self._image.width(), self.height() / self._image.height())
        return QSizeF(self._image.width() * scale, self._image.height() * scale)

    def _clamp_pan(self) -> None:
        base = self._base_scaled_size()
        width = base.width() * self._zoom_factor
        height = base.height() * self._zoom_factor
        visible_margin = 80.0
        max_x = max(0.0, (width - self.width()) / 2.0 + visible_margin)
        max_y = max(0.0, (height - self.height()) / 2.0 + visible_margin)
        self._pan_offset.setX(max(-max_x, min(max_x, self._pan_offset.x())))
        self._pan_offset.setY(max(-max_y, min(max_y, self._pan_offset.y())))


    def set_overlap_policy(self, enabled: bool, gap: int = 2) -> None:
        self._prevent_overlap = bool(enabled)
        self._minimum_gap = max(0, int(gap))
        self._blocked_overlap_ids.clear()
        self._update_overlap_state()
        self.update()

    @staticmethod
    def _rect_shape(rectangle: QRect) -> list[tuple[int, int]]:
        rect = rectangle.normalized()
        if rect.width() <= 0 or rect.height() <= 0:
            return []
        return [
            (rect.left(), rect.top()),
            (rect.right(), rect.top()),
            (rect.right(), rect.bottom()),
            (rect.left(), rect.bottom()),
        ]

    def _shape_for(
        self,
        box_id: str,
        rectangle: QRect | None = None,
        polygon: Iterable[QPoint] | None = None,
    ) -> list[tuple[int, int]]:
        points = list(polygon) if polygon is not None else list(self._box_polygons.get(box_id, []))
        if len(points) >= 3:
            return [(point.x(), point.y()) for point in points]
        rect = rectangle if rectangle is not None else self._boxes.get(box_id, QRect())
        return self._rect_shape(rect)

    def _overlap_pixels_for(
        self,
        box_id: str,
        rectangle: QRect,
        polygon: Iterable[QPoint] | None = None,
        *,
        gap: int | None = None,
    ) -> tuple[int, set[str]]:
        active_shape = self._shape_for(box_id, rectangle, polygon)
        if len(active_shape) < 3:
            return 0, set()
        total = 0
        collisions: set[str] = set()
        actual_gap = self._minimum_gap if gap is None else max(0, int(gap))
        for other_id, other_rect in self._boxes.items():
            if other_id == box_id:
                continue
            other_shape = self._shape_for(other_id, other_rect)
            overlap = intersection_pixels(active_shape, other_shape, gap=actual_gap)
            if overlap > 0:
                total += overlap
                collisions.add(other_id)
        return total, collisions

    def _candidate_allowed(
        self,
        rectangle: QRect,
        polygon: Iterable[QPoint] | None = None,
    ) -> bool:
        if not self._prevent_overlap or not self._active_box_id:
            return True
        score, collisions = self._overlap_pixels_for(
            self._active_box_id, rectangle, polygon
        )
        tolerance = 2
        if self._last_overlap_pixels <= tolerance:
            allowed = score <= tolerance
        else:
            # Existing bad overlaps can still be repaired: every accepted drag must
            # keep or reduce the intersection until the boxes are fully separated.
            allowed = score <= self._last_overlap_pixels
        if allowed:
            self._last_overlap_pixels = score
            self._blocked_overlap_ids.clear()
            return True
        self._blocked_overlap_ids = collisions
        self.overlap_guard_message.emit(
            "Movement stopped before this boundary entered a neighbouring text box. "
            "Drag away from the red box, reduce the gap, or use Repair selected overlap."
        )
        self.update()
        return False

    def _update_overlap_state(self) -> None:
        overlapping: set[str] = set()
        ids = list(self._boxes)
        for left, left_id in enumerate(ids):
            left_shape = self._shape_for(left_id, self._boxes[left_id])
            for right_id in ids[left + 1:]:
                right_shape = self._shape_for(right_id, self._boxes[right_id])
                if intersection_pixels(left_shape, right_shape, gap=0) > 6:
                    overlapping.add(left_id)
                    overlapping.add(right_id)
        if overlapping != self._overlapping_box_ids:
            self._overlapping_box_ids = overlapping
            self.overlap_state_changed.emit(sorted(overlapping))

    @property
    def image(self) -> QImage:
        return self._image

    @property
    def selection(self) -> QRect:
        return self._selection.normalized()

    @property
    def active_box_id(self) -> str:
        return self._active_box_id

    @property
    def active_polygon(self) -> list[list[int]]:
        return [[point.x(), point.y()] for point in self._box_polygons.get(self._active_box_id, [])]

    @property
    def active_rotation(self) -> float:
        return float(self._active_rotation)

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self.setCursor(Qt.CursorShape.CrossCursor)

    def set_shape_edit_enabled(self, enabled: bool) -> None:
        self._shape_edit_enabled = bool(enabled)
        if not self._shape_edit_enabled:
            self._anchor_add_enabled = False
            self._selected_vertex_index = -1
            self.anchor_selection_changed.emit(-1, len(self._box_polygons.get(self._active_box_id, [])))
        self.update()

    def set_anchor_add_enabled(self, enabled: bool) -> None:
        self._anchor_add_enabled = bool(enabled) and self._shape_edit_enabled and bool(self._active_box_id)
        if self._anchor_add_enabled:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()

    @property
    def selected_anchor_index(self) -> int:
        return int(self._selected_vertex_index)

    @property
    def active_anchor_count(self) -> int:
        return len(self._box_polygons.get(self._active_box_id, []))

    def set_brush_size(self, size: int) -> None:
        self._brush_size = max(2, int(size))

    def set_original_image(self, image: QImage) -> None:
        """Set the untranslated page used by the momentary compare overlay."""
        self._original_image = (
            image.convertToFormat(QImage.Format.Format_RGBA8888)
            if not image.isNull()
            else QImage()
        )
        self.update()

    def set_original_overlay_visible(self, visible: bool) -> None:
        self._show_original_overlay = bool(visible) and not self._original_image.isNull()
        self.update()

    @property
    def original_overlay_visible(self) -> bool:
        return bool(self._show_original_overlay)

    def set_original_overlay_opacity(self, opacity: float) -> None:
        self._original_overlay_opacity = max(0.05, min(1.0, float(opacity)))
        self.update()

    def fill_selection_mask(self, rectangle: QRect | None = None, *, clear_first: bool = True) -> bool:
        """Turn a selection rectangle into an erase/inpaint mask."""
        if self._mask.isNull():
            return False
        selected = (rectangle or self._selection).normalized()
        if selected.width() < 1 or selected.height() < 1:
            return False
        if clear_first:
            self._mask.fill(0)
        painter = QPainter(self._mask)
        painter.fillRect(selected, QColor(255, 255, 255))
        painter.end()
        self.mask_changed.emit(True)
        self.update()
        return True

    def set_image(self, image: QImage, *, preserve_view: bool = False) -> None:
        previous_zoom = self._zoom_factor
        previous_pan = QPointF(self._pan_offset)
        self._image = image.convertToFormat(QImage.Format.Format_RGBA8888)
        if preserve_view and not self._image.isNull():
            self._zoom_factor = previous_zoom
            self._pan_offset = previous_pan
            self._clamp_pan()
        else:
            self._zoom_factor = 1.0
            self._pan_offset = QPointF()
        self._display_rect = self._fit_rect()
        self.zoom_changed.emit(self.zoom_percent)
        self._mask = QImage(self._image.size(), QImage.Format.Format_Grayscale8)
        self._mask.fill(0)
        self._selection = QRect()
        self._last_image_point = None
        self.mask_changed.emit(False)
        self.selection_changed.emit(QRect())
        self.update()

    def view_state(self) -> tuple[int, float, float]:
        """Return zoom and pan without exposing mutable Qt objects."""

        return (self.zoom_percent, float(self._pan_offset.x()), float(self._pan_offset.y()))

    def restore_view_state(self, state: tuple[int, float, float] | None) -> None:
        if not state or self._image.isNull():
            return
        percent, pan_x, pan_y = state
        self._zoom_factor = max(0.25, min(8.0, float(percent) / 100.0))
        self._pan_offset = QPointF(float(pan_x), float(pan_y))
        self._clamp_pan()
        self._display_rect = self._fit_rect()
        self.zoom_changed.emit(self.zoom_percent)
        self.update()

    @staticmethod
    def _clean_polygon(raw_points: Iterable[Sequence[int]]) -> list[QPoint]:
        points: list[QPoint] = []
        for raw in raw_points:
            if len(raw) != 2:
                continue
            try:
                points.append(QPoint(int(round(float(raw[0]))), int(round(float(raw[1])))))
            except (TypeError, ValueError):
                continue
        return points if len(points) >= 3 else []

    def set_boxes(self, boxes: Iterable[TextBox], active_id: str = "") -> None:
        box_list = list(boxes)
        self._boxes = {
            box.id: QRect(int(box.x), int(box.y), max(1, int(box.width)), max(1, int(box.height)))
            for box in box_list
        }
        self._box_polygons = {
            box.id: self._clean_polygon(box.boundary_points)
            for box in box_list
            if len(self._clean_polygon(box.boundary_points)) >= 3
        }
        self._box_rotations = {box.id: float(box.rotation or 0.0) for box in box_list}
        self._active_box_id = active_id if active_id in self._boxes else ""
        self._selected_vertex_index = -1
        if self._active_box_id:
            self._selection = QRect(self._boxes[self._active_box_id])
            self._active_rotation = self._box_rotations.get(self._active_box_id, 0.0)
        else:
            self._active_rotation = 0.0
        self.anchor_selection_changed.emit(-1, len(self._box_polygons.get(self._active_box_id, [])))
        self._update_overlap_state()
        self.update()

    def set_active_box(self, box_id: str) -> None:
        self._active_box_id = box_id if box_id in self._boxes else ""
        self._selected_vertex_index = -1
        if self._active_box_id:
            self._selection = QRect(self._boxes[self._active_box_id])
            self._active_rotation = self._box_rotations.get(self._active_box_id, 0.0)
            self.selection_changed.emit(self._selection)
        self.anchor_selection_changed.emit(-1, len(self._box_polygons.get(self._active_box_id, [])))
        self.update()

    def clear_mask(self) -> None:
        if not self._mask.isNull():
            self._mask.fill(0)
        self.mask_changed.emit(False)
        self.update()

    def clear_selection(self) -> None:
        self._selection = QRect()
        self._active_box_id = ""
        self._active_rotation = 0.0
        self._selected_vertex_index = -1
        self._anchor_add_enabled = False
        self.anchor_selection_changed.emit(-1, 0)
        self.selection_changed.emit(QRect())
        self.update()

    def set_selection(self, rectangle: QRect, *, active_box_id: str = "") -> None:
        self._selection = rectangle.normalized()
        if active_box_id:
            self._active_box_id = active_box_id if active_box_id in self._boxes else ""
            self._active_rotation = self._box_rotations.get(self._active_box_id, 0.0)
            self._selected_vertex_index = -1
            self.anchor_selection_changed.emit(-1, len(self._box_polygons.get(self._active_box_id, [])))
        self.selection_changed.emit(self._selection)
        self.update()

    def mask_image(self) -> QImage:
        return self._mask.copy()

    def _fit_rect(self) -> QRectF:
        if self._image.isNull() or self.width() <= 0 or self.height() <= 0:
            return QRectF()
        base = self._base_scaled_size()
        width = base.width() * self._zoom_factor
        height = base.height() * self._zoom_factor
        return QRectF(
            (self.width() - width) / 2.0 + self._pan_offset.x(),
            (self.height() - height) / 2.0 + self._pan_offset.y(),
            width,
            height,
        )

    def _widget_to_image(self, point: QPoint) -> QPoint | None:
        rect = self._display_rect
        if rect.isEmpty() or not rect.contains(point):
            return None
        x = int((point.x() - rect.x()) * self._image.width() / rect.width())
        y = int((point.y() - rect.y()) * self._image.height() / rect.height())
        return QPoint(max(0, min(self._image.width() - 1, x)), max(0, min(self._image.height() - 1, y)))

    def _image_to_widget_point(self, point: QPoint) -> QPointF:
        if self._image.isNull() or self._display_rect.isEmpty():
            return QPointF()
        return QPointF(
            self._display_rect.x() + point.x() * self._display_rect.width() / self._image.width(),
            self._display_rect.y() + point.y() * self._display_rect.height() / self._image.height(),
        )

    def _image_to_widget_rect(self, rectangle: QRect) -> QRectF:
        if self._image.isNull() or self._display_rect.isEmpty():
            return QRectF()
        selected = rectangle.normalized()
        return QRectF(
            self._display_rect.x() + selected.x() * self._display_rect.width() / self._image.width(),
            self._display_rect.y() + selected.y() * self._display_rect.height() / self._image.height(),
            selected.width() * self._display_rect.width() / self._image.width(),
            selected.height() * self._display_rect.height() / self._image.height(),
        )

    def _widget_polygon(self, points: Iterable[QPoint]) -> QPolygonF:
        return QPolygonF([self._image_to_widget_point(point) for point in points])

    def _handle_points(self, rectangle: QRect) -> dict[str, QPoint]:
        rect = rectangle.normalized()
        center = rect.center()
        return {
            "nw": rect.topLeft(),
            "n": QPoint(center.x(), rect.top()),
            "ne": rect.topRight(),
            "e": QPoint(rect.right(), center.y()),
            "se": rect.bottomRight(),
            "s": QPoint(center.x(), rect.bottom()),
            "sw": rect.bottomLeft(),
            "w": QPoint(rect.left(), center.y()),
        }

    def _rotation_handle(self, rectangle: QRect, angle: float) -> QPoint:
        rect = rectangle.normalized()
        center = rect.center()
        distance = max(28.0, rect.height() / 2 + max(20.0, rect.height() * 0.10))
        radians = math.radians(float(angle) - 90.0)
        return QPoint(
            int(round(center.x() + math.cos(radians) * distance)),
            int(round(center.y() + math.sin(radians) * distance)),
        )

    def _rotated_rect_points(self, rectangle: QRect, angle: float) -> list[QPoint]:
        rect = rectangle.normalized()
        center = rect.center()
        radians = math.radians(float(angle))
        cosine, sine = math.cos(radians), math.sin(radians)
        result: list[QPoint] = []
        for point in (rect.topLeft(), rect.topRight(), rect.bottomRight(), rect.bottomLeft()):
            dx, dy = point.x() - center.x(), point.y() - center.y()
            result.append(QPoint(
                int(round(center.x() + dx * cosine - dy * sine)),
                int(round(center.y() + dx * sine + dy * cosine)),
            ))
        return result

    def _image_tolerance(self) -> int:
        if self._display_rect.width() <= 0 or self._image.isNull():
            return 6
        return max(4, int(round(9 * self._image.width() / self._display_rect.width())))

    def _handle_at(self, point: QPoint, rectangle: QRect) -> str:
        tolerance = self._image_tolerance()
        for name, handle in self._handle_points(rectangle).items():
            if abs(point.x() - handle.x()) <= tolerance and abs(point.y() - handle.y()) <= tolerance:
                return name
        return ""

    def _vertex_at(self, point: QPoint) -> int:
        if not self._active_box_id or not self._shape_edit_enabled:
            return -1
        tolerance = self._image_tolerance() + 2
        for index, vertex in enumerate(self._box_polygons.get(self._active_box_id, [])):
            if abs(point.x() - vertex.x()) <= tolerance and abs(point.y() - vertex.y()) <= tolerance:
                return index
        return -1

    @staticmethod
    def _project_to_segment(point: QPoint, start: QPoint, end: QPoint) -> tuple[float, QPoint]:
        dx = end.x() - start.x()
        dy = end.y() - start.y()
        length_sq = dx * dx + dy * dy
        if length_sq <= 0:
            distance = math.hypot(point.x() - start.x(), point.y() - start.y())
            return distance, QPoint(start)
        t = ((point.x() - start.x()) * dx + (point.y() - start.y()) * dy) / length_sq
        t = max(0.0, min(1.0, t))
        projected = QPoint(int(round(start.x() + t * dx)), int(round(start.y() + t * dy)))
        distance = math.hypot(point.x() - projected.x(), point.y() - projected.y())
        return distance, projected

    def _nearest_polygon_edge(self, point: QPoint) -> tuple[int, QPoint] | None:
        polygon = self._box_polygons.get(self._active_box_id, [])
        if len(polygon) < 3:
            return None
        best: tuple[float, int, QPoint] | None = None
        for index, start in enumerate(polygon):
            end = polygon[(index + 1) % len(polygon)]
            distance, projected = self._project_to_segment(point, start, end)
            if best is None or distance < best[0]:
                best = (distance, index, projected)
        if best is None:
            return None
        tolerance = max(self._image_tolerance() * 2.5, 12)
        if best[0] > tolerance:
            return None
        return best[1], self._clamp_point(best[2])

    @staticmethod
    def _polygon_bbox(points: Iterable[QPoint]) -> QRect:
        values = list(points)
        if not values:
            return QRect()
        xs = [point.x() for point in values]
        ys = [point.y() for point in values]
        return QRect(min(xs), min(ys), max(1, max(xs) - min(xs)), max(1, max(ys) - min(ys)))

    def _sync_selection_to_active_polygon(self) -> None:
        if not self._active_box_id:
            return
        polygon = self._box_polygons.get(self._active_box_id, [])
        if len(polygon) < 3:
            return
        bounds = self._clamp_rect(self._polygon_bbox(polygon), minimum=1)
        self._selection = bounds
        self._boxes[self._active_box_id] = QRect(bounds)
        self.selection_changed.emit(self._selection)

    def remove_selected_anchor(self) -> bool:
        polygon = self._box_polygons.get(self._active_box_id, [])
        index = self._selected_vertex_index
        if not self._shape_edit_enabled or len(polygon) <= 3 or index < 0 or index >= len(polygon):
            return False
        polygon.pop(index)
        self._selected_vertex_index = min(index, len(polygon) - 1)
        self._sync_selection_to_active_polygon()
        points = [[point.x(), point.y()] for point in polygon]
        self.box_polygon_committed.emit(self._active_box_id, points)
        self.anchor_selection_changed.emit(self._selected_vertex_index, len(polygon))
        self.update()
        return True

    def _is_rotation_handle(self, point: QPoint) -> bool:
        if self._selection.isNull() or not self._active_box_id:
            return False
        handle = self._rotation_handle(self._selection, self._active_rotation)
        tolerance = self._image_tolerance() + 3
        return abs(point.x() - handle.x()) <= tolerance and abs(point.y() - handle.y()) <= tolerance

    def _box_at(self, point: QPoint) -> str:
        candidates: list[tuple[int, str]] = []
        for box_id, rect in self._boxes.items():
            polygon = self._box_polygons.get(box_id, [])
            inside = QPolygonF([QPointF(vertex) for vertex in polygon]).containsPoint(
                QPointF(point), Qt.FillRule.OddEvenFill
            ) if polygon else rect.normalized().contains(point)
            if inside:
                candidates.append((rect.width() * rect.height(), box_id))
        return min(candidates)[1] if candidates else ""

    def _clamp_rect(self, rectangle: QRect, minimum: int = 8) -> QRect:
        rect = rectangle.normalized()
        width = max(minimum, rect.width())
        height = max(minimum, rect.height())
        x = max(0, min(max(0, self._image.width() - width), rect.x()))
        y = max(0, min(max(0, self._image.height() - height), rect.y()))
        width = min(width, self._image.width() - x)
        height = min(height, self._image.height() - y)
        return QRect(x, y, width, height)

    def _clamp_point(self, point: QPoint) -> QPoint:
        return QPoint(
            max(0, min(self._image.width() - 1, point.x())),
            max(0, min(self._image.height() - 1, point.y())),
        )

    def _resize_rect(self, original: QRect, point: QPoint, handle: str) -> QRect:
        rect = QRect(original).normalized()
        left, top, right, bottom = rect.left(), rect.top(), rect.right(), rect.bottom()
        if "w" in handle:
            left = point.x()
        if "e" in handle:
            right = point.x()
        if "n" in handle:
            top = point.y()
        if "s" in handle:
            bottom = point.y()
        candidate = QRect(QPoint(left, top), QPoint(right, bottom)).normalized()
        if candidate.width() < 8:
            if "w" in handle:
                candidate.setLeft(candidate.right() - 8)
            else:
                candidate.setRight(candidate.left() + 8)
        if candidate.height() < 8:
            if "n" in handle:
                candidate.setTop(candidate.bottom() - 8)
            else:
                candidate.setBottom(candidate.top() + 8)
        return self._clamp_rect(candidate)

    @staticmethod
    def _transform_polygon(points: Iterable[QPoint], old_rect: QRect, new_rect: QRect) -> list[QPoint]:
        old = old_rect.normalized()
        new = new_rect.normalized()
        old_width, old_height = max(1, old.width()), max(1, old.height())
        return [
            QPoint(
                int(round(new.x() + (point.x() - old.x()) * new.width() / old_width)),
                int(round(new.y() + (point.y() - old.y()) * new.height() / old_height)),
            )
            for point in points
        ]

    def _paint_mask_line(self, start: QPoint, end: QPoint) -> None:
        if self._mask.isNull():
            return
        painter = QPainter(self._mask)
        pen = QPen(
            QColor(255, 255, 255),
            self._brush_size,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(pen)
        painter.drawLine(start, end)
        painter.end()
        self.mask_changed.emit(True)
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#080c11"))
        if self._image.isNull():
            painter.setPen(QColor("#7d8792"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Open a translated manga page to begin editing")
            return
        self._display_rect = self._fit_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawImage(self._display_rect, self._image)
        if self._show_original_overlay and not self._original_image.isNull():
            painter.save()
            painter.setOpacity(self._original_overlay_opacity)
            painter.drawImage(self._display_rect, self._original_image)
            painter.restore()
        if not self._mask.isNull():
            # Use the grayscale values as alpha. Drawing Grayscale8 directly as
            # an RGBA source makes zero-valued pixels opaque black, which used to
            # tint the entire editor red even when no erase mask was painted.
            overlay = QImage(self._mask.size(), QImage.Format.Format_ARGB32)
            overlay.fill(QColor(255, 50, 70, 110))
            overlay.setAlphaChannel(self._mask)
            painter.drawImage(self._display_rect, overlay)

        for box_id, rectangle in self._boxes.items():
            active = box_id == self._active_box_id
            overlapping = box_id in self._overlapping_box_ids or box_id in self._blocked_overlap_ids
            if overlapping:
                colour = QColor("#ff5d6c")
                brush = QColor(255, 70, 90, 34)
            else:
                colour = QColor("#39d98a") if active else QColor("#f0b44d")
                brush = QColor(40, 210, 140, 28) if active else QColor(240, 180, 77, 18)
            painter.setPen(QPen(colour, 2, Qt.PenStyle.DashLine))
            painter.setBrush(brush)
            polygon = self._box_polygons.get(box_id, [])
            if polygon:
                painter.drawPolygon(self._widget_polygon(polygon))
            else:
                painter.drawRect(self._image_to_widget_rect(rectangle))

        if not self._selection.isNull():
            display = self._image_to_widget_rect(self._selection)
            selection_colour = QColor("#ff5d6c") if self._active_box_id in self._overlapping_box_ids else QColor("#39d98a")
            painter.setPen(QPen(selection_colour, 2, Qt.PenStyle.SolidLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(display)
            handle_size = 8.0
            painter.setPen(QPen(QColor("#d8fff0"), 1))
            painter.setBrush(QColor("#39d98a"))
            for handle in self._handle_points(self._selection).values():
                widget_point = self._image_to_widget_point(handle)
                painter.drawRect(QRectF(widget_point.x() - 4, widget_point.y() - 4, handle_size, handle_size))

            if self._active_box_id:
                center = self._selection.center()
                rotation_handle = self._rotation_handle(self._selection, self._active_rotation)
                painter.setPen(QPen(QColor("#58b7ff"), 2))
                painter.drawLine(self._image_to_widget_point(center), self._image_to_widget_point(rotation_handle))
                painter.setBrush(QColor("#58b7ff"))
                hp = self._image_to_widget_point(rotation_handle)
                painter.drawEllipse(QRectF(hp.x() - 5, hp.y() - 5, 10, 10))
                if abs(self._active_rotation) >= 0.05:
                    painter.setPen(QPen(QColor("#58b7ff"), 1, Qt.PenStyle.DashLine))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawPolygon(self._widget_polygon(self._rotated_rect_points(self._selection, self._active_rotation)))

                polygon = self._box_polygons.get(self._active_box_id, [])
                if self._shape_edit_enabled and polygon:
                    painter.setPen(QPen(QColor("#fff4a3"), 1))
                    for index, vertex in enumerate(polygon):
                        painter.setBrush(QColor("#ff6b6b") if index == self._selected_vertex_index else QColor("#ffca3a"))
                        wp = self._image_to_widget_point(vertex)
                        radius = 6 if index == self._selected_vertex_index else 5
                        painter.drawEllipse(QRectF(wp.x() - radius, wp.y() - radius, radius * 2, radius * 2))

                    if self._anchor_add_enabled:
                        painter.setPen(QPen(QColor("#66c7ff"), 2, Qt.PenStyle.DashLine))
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        painter.drawPolygon(self._widget_polygon(polygon))

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        self._clamp_pan()
        self._display_rect = self._fit_rect()
        super().resizeEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # type: ignore[override]
        if self._image.isNull():
            return super().wheelEvent(event)
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.18 if delta > 0 else 1.0 / 1.18
        self.set_zoom_percent(int(round(self.zoom_percent * factor)), event.position())
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_pressed = True
            if not self._panning:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_pressed = False
            if not self._panning:
                self.setCursor(Qt.CursorShape.CrossCursor)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._image.isNull():
            return
        if event.button() == Qt.MouseButton.MiddleButton or (event.button() == Qt.MouseButton.LeftButton and self._space_pressed):
            self._panning = True
            self._pan_last_position = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        point = self._widget_to_image(event.position().toPoint())
        if point is None:
            return
        self._drawing = True
        self._interaction = ""
        self._blocked_overlap_ids.clear()
        if self._mode == "erase":
            self._interaction = "erase"
            self._last_image_point = point
            self._paint_mask_line(point, point)
            return

        if self._anchor_add_enabled and self._shape_edit_enabled and self._active_box_id:
            edge = self._nearest_polygon_edge(point)
            if edge is not None:
                edge_index, projected = edge
                polygon = self._box_polygons.get(self._active_box_id, [])
                polygon.insert(edge_index + 1, projected)
                self._selected_vertex_index = edge_index + 1
                self._interaction = "vertex"
                self._vertex_index = self._selected_vertex_index
                self._vertex_moved = True
                self._original_polygon = [QPoint(item) for item in polygon]
                self._sync_selection_to_active_polygon()
                self.anchor_selection_changed.emit(self._selected_vertex_index, len(polygon))
                self._anchor_add_enabled = False
                self.anchor_add_mode_finished.emit()
                self.update()
                return
            self._drawing = False
            return

        vertex_index = self._vertex_at(point)
        if vertex_index >= 0:
            self._interaction = "vertex"
            self._vertex_index = vertex_index
            self._selected_vertex_index = vertex_index
            self._vertex_moved = False
            self._original_polygon = [QPoint(item) for item in self._box_polygons.get(self._active_box_id, [])]
            self._last_overlap_pixels, _ = self._overlap_pixels_for(
                self._active_box_id, self._selection, self._original_polygon
            )
            self.anchor_selection_changed.emit(vertex_index, len(self._original_polygon))
            return
        if self._is_rotation_handle(point):
            self._interaction = "rotate"
            return
        if not self._selection.isNull():
            handle = self._handle_at(point, self._selection)
            if handle:
                self._interaction = "resize"
                self._resize_handle = handle
                self._drag_origin = point
                self._original_selection = QRect(self._selection)
                self._original_polygon = [QPoint(item) for item in self._box_polygons.get(self._active_box_id, [])]
                self._last_overlap_pixels, _ = self._overlap_pixels_for(
                    self._active_box_id, self._selection, self._original_polygon
                )
                return

        box_id = self._box_at(point)
        if box_id:
            self._active_box_id = box_id
            self._selection = QRect(self._boxes[box_id])
            self._active_rotation = self._box_rotations.get(box_id, 0.0)
            self._selected_vertex_index = -1
            self.box_clicked.emit(box_id)
            self.anchor_selection_changed.emit(-1, len(self._box_polygons.get(box_id, [])))
            self.selection_changed.emit(self._selection)
            self._interaction = "move"
            self._drag_origin = point
            self._original_selection = QRect(self._selection)
            self._original_polygon = [QPoint(item) for item in self._box_polygons.get(box_id, [])]
            self._last_overlap_pixels, _ = self._overlap_pixels_for(
                box_id, self._selection, self._original_polygon
            )
            self.update()
            return

        if not self._selection.isNull() and self._selection.contains(point):
            self._interaction = "move"
            self._drag_origin = point
            self._original_selection = QRect(self._selection)
            self._original_polygon = [QPoint(item) for item in self._box_polygons.get(self._active_box_id, [])]
            self._last_overlap_pixels, _ = self._overlap_pixels_for(
                self._active_box_id, self._selection, self._original_polygon
            )
            return

        self._active_box_id = ""
        self._active_rotation = 0.0
        self._selected_vertex_index = -1
        self.anchor_selection_changed.emit(-1, 0)
        self._interaction = "draw"
        self._selection_start = point
        self._selection = QRect(point, point)
        self.selection_changed.emit(self._selection.normalized())
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            delta = event.position() - self._pan_last_position
            self._pan_last_position = event.position()
            self._pan_offset = self._pan_offset + delta
            self._clamp_pan()
            self._display_rect = self._fit_rect()
            self.update()
            event.accept()
            return
        if not self._drawing:
            return
        point = self._widget_to_image(event.position().toPoint())
        if point is None:
            return
        if self._interaction == "erase" and self._last_image_point is not None:
            self._paint_mask_line(self._last_image_point, point)
            self._last_image_point = point
        elif self._interaction == "draw" and self._selection_start is not None:
            self._selection = self._clamp_rect(QRect(self._selection_start, point).normalized(), minimum=1)
            self.selection_changed.emit(self._selection)
            self.update()
        elif self._interaction == "move" and self._drag_origin is not None:
            delta = point - self._drag_origin
            moved = QRect(self._original_selection)
            moved.translate(delta)
            candidate = self._clamp_rect(moved)
            candidate_polygon = self._transform_polygon(
                self._original_polygon, self._original_selection, candidate
            ) if self._active_box_id and self._original_polygon else []
            if self._candidate_allowed(candidate, candidate_polygon):
                self._selection = candidate
                if self._active_box_id and candidate_polygon:
                    self._box_polygons[self._active_box_id] = candidate_polygon
                self.selection_changed.emit(self._selection)
                self.update()
        elif self._interaction == "resize":
            candidate = self._resize_rect(self._original_selection, point, self._resize_handle)
            candidate_polygon = self._transform_polygon(
                self._original_polygon, self._original_selection, candidate
            ) if self._active_box_id and self._original_polygon else []
            if self._candidate_allowed(candidate, candidate_polygon):
                self._selection = candidate
                if self._active_box_id and candidate_polygon:
                    self._box_polygons[self._active_box_id] = candidate_polygon
                self.selection_changed.emit(self._selection)
                self.update()
        elif self._interaction == "vertex" and self._active_box_id and self._vertex_index >= 0:
            polygon = self._box_polygons.get(self._active_box_id, [])
            if self._vertex_index < len(polygon):
                updated = self._clamp_point(point)
                if polygon[self._vertex_index] != updated:
                    candidate_polygon = [QPoint(item) for item in polygon]
                    candidate_polygon[self._vertex_index] = updated
                    candidate_rect = self._clamp_rect(self._polygon_bbox(candidate_polygon), minimum=1)
                    if self._candidate_allowed(candidate_rect, candidate_polygon):
                        polygon[self._vertex_index] = updated
                        self._vertex_moved = True
                        self._sync_selection_to_active_polygon()
                        self.update()
        elif self._interaction == "rotate" and self._active_box_id:
            center = self._selection.center()
            angle = math.degrees(math.atan2(point.y() - center.y(), point.x() - center.x())) + 90.0
            while angle > 180:
                angle -= 360
            while angle < -180:
                angle += 360
            self._active_rotation = round(angle, 1)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning and event.button() in {Qt.MouseButton.MiddleButton, Qt.MouseButton.LeftButton}:
            self._panning = False
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._space_pressed else Qt.CursorShape.CrossCursor)
            event.accept()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        was_interaction = self._interaction
        self._drawing = False
        self._last_image_point = None
        if self._mode == "text" and not self._selection.isNull():
            selected = self._selection.normalized()
            if selected.width() < 5 or selected.height() < 5:
                self._selection = QRect()
            self.selection_changed.emit(self._selection.normalized())
            if was_interaction == "draw" and not self._selection.isNull() and not self._active_box_id:
                self.selection_created.emit(
                    self._selection.normalized(),
                    event.globalPosition().toPoint(),
                )
            if self._active_box_id and was_interaction in {"move", "resize"} and self._selection != self._original_selection:
                points = [[point.x(), point.y()] for point in self._box_polygons.get(self._active_box_id, [])]
                self.box_geometry_committed.emit(self._active_box_id, self._selection.normalized(), points)
            elif self._active_box_id and was_interaction == "vertex" and self._vertex_moved:
                points = [[point.x(), point.y()] for point in self._box_polygons.get(self._active_box_id, [])]
                self.box_polygon_committed.emit(self._active_box_id, points)
                self.anchor_selection_changed.emit(self._selected_vertex_index, len(points))
            elif self._active_box_id and was_interaction == "rotate":
                self._box_rotations[self._active_box_id] = self._active_rotation
                self.box_rotation_committed.emit(self._active_box_id, float(self._active_rotation))
        self._selection_start = None
        self._drag_origin = None
        self._resize_handle = ""
        self._vertex_index = -1
        self._vertex_moved = False
        self._interaction = ""
        self._blocked_overlap_ids.clear()
        self._update_overlap_state()
        self.update()
