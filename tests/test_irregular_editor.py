from __future__ import annotations

import io
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PIL import Image, ImageDraw
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QScrollArea

from b93torii.boundary_detection import detect_boundary
from b93torii.box_geometry import box_shape, overlap_ratio_smaller, owned_page_mask, subtract_neighbour_shapes
from b93torii.imaging import render_text_boxes_with_metrics, restore_mask_from_clean
from b93torii.models import TextBox
from b93torii.ui.editor_panel import EditorPanel


def png_bytes(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, "PNG")
    return output.getvalue()




def textured_background_case() -> None:
    rng = np.random.default_rng(42)
    noise = rng.integers(0, 145, (600, 720), dtype=np.uint8)
    background = np.clip(30 + noise, 0, 195).astype(np.uint8)
    pixels = np.repeat(background[..., None], 3, axis=2)

    # Bright manga-like strokes and a nearby pale artwork block should not be
    # absorbed into the flat caption panel. A dark gutter keeps them physically
    # separate, matching the common case where screentone sits beside a box.
    for x in range(70, 245, 14):
        cv2.line(pixels, (x, 40), (min(x + 60, 275), 250), (225, 225, 225), 2)
    cv2.rectangle(pixels, (300, 170), (455, 470), (0, 0, 0), 7)
    cv2.rectangle(pixels, (307, 177), (448, 463), (248, 248, 248), -1)
    for y in range(230, 410, 30):
        cv2.rectangle(pixels, (335, y), (350, y + 18), (20, 20, 20), -1)
        cv2.rectangle(pixels, (370, y), (385, y + 18), (20, 20, 20), -1)
    cv2.rectangle(pixels, (485, 90), (555, 250), (230, 230, 230), -1)
    for y in range(100, 250, 12):
        cv2.line(pixels, (485, y), (555, y), (80, 80, 80), 2)

    source = png_bytes(Image.fromarray(pixels))
    # Deliberately oversized selection reproduces the reported case where a bad
    # previous polygon included some artwork. Detection must recover the panel.
    detection = detect_boundary(source, (240, 130, 500, 490))
    assert detection is not None
    x1, y1, x2, y2 = detection.bbox
    assert abs(x1 - 307) <= 5, detection
    assert abs(y1 - 177) <= 5, detection
    assert abs(x2 - 449) <= 5, detection
    assert abs(y2 - 464) <= 5, detection
    assert not detection.irregular, detection
    assert abs(detection.angle) < 0.1, detection



def adjacent_boundary_exclusion_case() -> None:
    image = Image.new("RGB", (500, 300), (40, 40, 40))
    draw = ImageDraw.Draw(image)
    # Two same-coloured captions deliberately touch, reproducing an automatic
    # detector combining neighbouring boxes into one large boundary.
    draw.rectangle((50, 50, 220, 250), fill="white")
    draw.rectangle((217, 80, 400, 220), fill="white")
    source = png_bytes(image)

    combined = detect_boundary(source, (70, 70, 200, 230))
    assert combined is not None and combined.bbox[2] > 250, combined

    separated = detect_boundary(
        source,
        (70, 70, 200, 230),
        exclusion_shapes=[(217, 80, 401, 221)],
        exclusion_gap=2,
    )
    assert separated is not None, "neighbour-aware detection failed"
    assert separated.bbox[2] <= 222, separated



def connected_caption_ownership_case() -> None:
    """A small caption must never erase or render through its connected neighbour."""
    width, height = 500, 320
    clean_image = Image.new("RGB", (width, height), (210, 120, 125))
    clean_draw = ImageDraw.Draw(clean_image)
    clean_draw.rectangle((70, 60, 245, 255), fill=(248, 190, 190))
    clean_draw.rectangle((240, 105, 390, 215), fill=(248, 190, 190))
    clean = png_bytes(clean_image)

    connected = [
        [70, 60], [245, 60], [245, 105], [390, 105],
        [390, 215], [245, 215], [245, 255], [70, 255],
    ]
    left = TextBox(
        x=70, y=60, width=176, height=196,
        text="THE LARGE LEFT CAPTION MUST STAY",
        font_size=24, stroke_width=0, auto_fit=True,
        detected_box=(92, 95, 215, 228),
        boundary_points=[[70, 60], [245, 60], [245, 255], [70, 255]],
        boundary_mode="auto",
    )
    small = TextBox(
        x=70, y=60, width=321, height=196,
        text="A sightseeing trail",
        font_size=22, stroke_width=0, auto_fit=True,
        detected_box=(275, 128, 365, 190),
        boundary_points=connected,
        boundary_mode="auto",
    )
    boxes = [left, small]
    owned = owned_page_mask(small, boxes, (width, height), gap=2)
    assert np.count_nonzero(owned[95:228, 92:215]) == 0, "small caption owns the neighbour OCR core"
    assert np.count_nonzero(owned[128:190, 275:365]) > 500, "small caption lost its own OCR core"

    left_only, _ = render_text_boxes_with_metrics(clean, [left])
    both, _ = render_text_boxes_with_metrics(clean, boxes)
    left_pixels = cv2.imdecode(np.frombuffer(left_only, np.uint8), cv2.IMREAD_COLOR)
    both_pixels = cv2.imdecode(np.frombuffer(both, np.uint8), cv2.IMREAD_COLOR)
    changed_in_left_core = np.max(
        np.abs(left_pixels[95:228, 92:215].astype(np.int16) - both_pixels[95:228, 92:215].astype(np.int16)),
        axis=2,
    ) > 10
    assert int(np.count_nonzero(changed_in_left_core)) < 8, int(np.count_nonzero(changed_in_left_core))

    # Simulate an already rendered page and clean only the selected small box.
    edited_image = Image.open(io.BytesIO(both)).convert("RGB")
    before = np.asarray(edited_image).copy()
    restored = restore_mask_from_clean(both, clean, owned, feather=1, inside_only=True)
    after = cv2.cvtColor(cv2.imdecode(np.frombuffer(restored, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    neighbour_delta = np.max(np.abs(before[95:228, 92:215].astype(np.int16) - after[95:228, 92:215].astype(np.int16)), axis=2)
    assert int(np.count_nonzero(neighbour_delta > 8)) == 0, "cleaning the small caption altered the large caption"

def overlap_repair_case() -> None:
    left = TextBox(x=100, y=100, width=180, height=150, text="Left")
    right = TextBox(
        x=230,
        y=120,
        width=180,
        height=150,
        text="Right",
        detected_box=(290, 140, 390, 240),
    )
    before = overlap_ratio_smaller(box_shape(left), box_shape(right))
    assert before > 0.10, before
    result = subtract_neighbour_shapes(right, [left], (720, 900), gap=2)
    assert result is not None and result.overlap_pixels > 0, result
    right.boundary_points = result.points
    x1, y1, x2, y2 = result.bbox
    right.x, right.y, right.width, right.height = x1, y1, x2 - x1, y2 - y1
    assert overlap_ratio_smaller(box_shape(left), box_shape(right)) == 0.0

def main() -> None:
    textured_background_case()
    adjacent_boundary_exclusion_case()
    overlap_repair_case()
    connected_caption_ownership_case()

    image = Image.new("RGB", (720, 900), (80, 80, 80))
    draw = ImageDraw.Draw(image)
    polygon = [(210, 250), (430, 250), (430, 430), (560, 430), (560, 650), (330, 650), (330, 470), (210, 470)]
    draw.polygon(polygon, fill="white", outline="black", width=5)
    # Dark OCR-like strokes should be closed by the detector rather than splitting the panel.
    for y in range(285, 445, 28):
        draw.rectangle((270, y, 285, y + 18), fill="black")
        draw.rectangle((305, y, 320, y + 18), fill="black")
    for y in range(465, 610, 30):
        draw.rectangle((410, y, 425, y + 20), fill="black")

    source = png_bytes(image)
    detection = detect_boundary(source, (235, 270, 530, 620))
    assert detection is not None, "irregular boundary was not detected"
    assert detection.irregular, f"expected concave shape, got {detection.points}"
    assert len(detection.points) >= 6

    x1, y1, x2, y2 = detection.bbox
    box = TextBox(
        x=x1,
        y=y1,
        width=x2 - x1,
        height=y2 - y1,
        text="This sealed place was forbidden for one simple reason: it was private property.",
        font_size=34,
        stroke_width=0,
        boundary_points=detection.points,
        auto_fit=True,
    )
    rendered, metrics = render_text_boxes_with_metrics(source, [box])
    assert metrics and metrics[0].overflow == 0, metrics
    before = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_COLOR)
    after = cv2.imdecode(np.frombuffer(rendered, np.uint8), cv2.IMREAD_COLOR)
    changed = np.max(np.abs(after.astype(np.int16) - before.astype(np.int16)), axis=2) > 20
    boundary_mask = np.zeros(changed.shape, np.uint8)
    cv2.fillPoly(boundary_mask, [np.asarray(detection.points, np.int32)], 255)
    outside_changes = int(np.count_nonzero(changed & (boundary_mask == 0)))
    assert outside_changes < 20, outside_changes

    box.rotation = 12.0
    rotated, rotated_metrics = render_text_boxes_with_metrics(source, [box])
    assert rotated and rotated_metrics
    assert rotated_metrics[0].used_font_size >= 8

    # Manual sizing must be a true override. Before v1.0.11.3 an exact size
    # that did not satisfy the conservative slot solver silently fell back to 8 px.
    manual = TextBox(
        x=80,
        y=80,
        width=180,
        height=90,
        text="This intentionally long line is forced larger.",
        font_size=42,
        stroke_width=0,
        auto_fit=False,
    )
    _, manual_metrics = render_text_boxes_with_metrics(source, [manual])
    assert manual_metrics and manual_metrics[0].used_font_size == 42, manual_metrics

    app = QApplication.instance() or QApplication([])
    panel = EditorPanel()
    panel.resize(840, 700)
    panel.show()
    app.processEvents()
    scrolls = [item for item in panel.findChildren(QScrollArea) if item.widgetResizable()]
    assert scrolls, "responsive property scroll area missing"
    property_scroll = max(scrolls, key=lambda item: item.width())
    assert property_scroll.geometry().right() <= panel.width() + 2
    assert panel.text_edit.width() >= 250, panel.text_edit.width()
    assert panel.canvas.minimumWidth() <= 300
    assert panel.font_smaller_button.text() == "A−"
    assert panel.font_larger_button.text() == "A+"
    assert "Rendered size" in panel.rendered_font_label.text()

    # Manual boundary mode must not run image analysis. It starts with a simple
    # four-anchor rectangle, then allows an edge anchor to be inserted and a
    # selected anchor to be removed again.
    manual_box = TextBox(
        x=180,
        y=180,
        width=260,
        height=180,
        text="Manual anchor test",
        font_size=30,
        stroke_width=0,
        boundary_mode="rectangle",
    )
    panel.base_bytes = source
    panel.boxes = [manual_box]
    panel.set_enabled(True)
    panel._refresh_preview()
    panel._refresh_box_list(select=0)
    panel.box_selected(0)
    manual_index = panel.boundary_mode.findData("manual")
    panel.boundary_mode.setCurrentIndex(manual_index)
    app.processEvents()
    assert panel.boxes[0].boundary_mode == "manual"
    assert len(panel.boxes[0].boundary_points) == 4
    assert panel.adjust_shape_button.isChecked()

    panel.add_anchor_button.setChecked(True)
    app.processEvents()
    top_mid = panel.canvas._image_to_widget_point(QPoint(310, 180)).toPoint()
    QTest.mouseClick(panel.canvas, Qt.MouseButton.LeftButton, pos=top_mid)
    app.processEvents()
    assert len(panel.boxes[0].boundary_points) == 5, panel.boxes[0].boundary_points
    assert not panel.add_anchor_button.isChecked()

    # Select the newly added top-edge point and remove it using the panel button.
    QTest.mouseClick(panel.canvas, Qt.MouseButton.LeftButton, pos=top_mid)
    app.processEvents()
    assert panel.remove_anchor_button.isEnabled()
    panel.remove_anchor_button.click()
    app.processEvents()
    assert len(panel.boxes[0].boundary_points) == 4

    # Refreshing the list after a geometry edit must reload the matching form.
    # The previous release could leave text from one row displayed while another
    # boundary was active, which made edits appear to jump between boxes.
    first = TextBox(x=80, y=80, width=120, height=90, text="First box", source_text="first")
    second = TextBox(x=300, y=80, width=120, height=90, text="Second box", source_text="second")
    panel.boxes = [first, second]
    panel._refresh_preview()
    panel._refresh_box_list(select=1)
    app.processEvents()
    assert panel.text_edit.toPlainText() == "Second box"
    assert panel.source_preview.toPlainText() == "second"
    assert panel.canvas.active_box_id == second.id

    # The default overlap guard rejects a new collision but still allows movement
    # away from existing geometry.
    panel.canvas.set_overlap_policy(True, 2)
    panel.canvas.set_boxes(panel.boxes, first.id)
    panel.canvas.set_selection(QRect(first.x, first.y, first.width, first.height), active_box_id=first.id)
    panel.canvas._last_overlap_pixels = 0
    assert not panel.canvas._candidate_allowed(QRect(240, 80, 120, 90), [])
    assert panel.canvas._candidate_allowed(QRect(120, 230, 120, 90), [])

    panel.close()
    print("boundary detection, connected-caption ownership, neighbour exclusion, overlap repair/guard, form sync, manual anchors, exact font sizing, rotation and responsive UI: PASS")


if __name__ == "__main__":
    main()
