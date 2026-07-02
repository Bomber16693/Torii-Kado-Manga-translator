from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import cv2
import numpy as np

from .models import TextBox

Point = tuple[int, int]
Shape = list[Point]


@dataclass(slots=True)
class SeparatedShape:
    points: list[list[int]]
    bbox: tuple[int, int, int, int]
    removed_pixels: int
    overlap_pixels: int


def _clean_points(raw_points: Iterable[Sequence[int]]) -> Shape:
    result: Shape = []
    for raw in raw_points:
        if len(raw) != 2:
            continue
        try:
            point = (int(round(float(raw[0]))), int(round(float(raw[1]))))
        except (TypeError, ValueError):
            continue
        if not result or result[-1] != point:
            result.append(point)
    if len(result) > 1 and result[0] == result[-1]:
        result.pop()
    return result if len(result) >= 3 else []


def rectangle_shape(rectangle: Sequence[int]) -> Shape:
    if len(rectangle) != 4:
        return []
    x1, y1, x2, y2 = [int(round(float(value))) for value in rectangle]
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    if x2 <= x1 or y2 <= y1:
        return []
    return [(x1, y1), (x2 - 1, y1), (x2 - 1, y2 - 1), (x1, y2 - 1)]


def box_shape(box: TextBox) -> Shape:
    points = _clean_points(box.boundary_points)
    if points:
        return points
    return rectangle_shape((box.x, box.y, box.x + box.width, box.y + box.height))


def shape_bbox(points: Iterable[Sequence[int]]) -> tuple[int, int, int, int] | None:
    clean = _clean_points(points)
    if not clean:
        return None
    xs = [point[0] for point in clean]
    ys = [point[1] for point in clean]
    return min(xs), min(ys), max(xs) + 1, max(ys) + 1


def _mask_for_shape(points: Shape, bounds: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = bounds
    mask = np.zeros((max(1, y2 - y1), max(1, x2 - x1)), dtype=np.uint8)
    shifted = np.asarray([(x - x1, y - y1) for x, y in points], dtype=np.int32)
    if len(shifted) >= 3:
        cv2.fillPoly(mask, [shifted], 255)
    return mask



def _clipped_rectangle(rectangle: Sequence[int], image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = max(1, int(image_size[0])), max(1, int(image_size[1]))
    try:
        x1, y1, x2, y2 = [int(round(float(value))) for value in rectangle]
    except (TypeError, ValueError):
        return 0, 0, 0, 0
    x1, x2 = sorted((max(0, min(width, x1)), max(0, min(width, x2))))
    y1, y2 = sorted((max(0, min(height, y1)), max(0, min(height, y2))))
    return x1, y1, x2, y2


def _seed_rectangle(box: TextBox, image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """Return the OCR-owned core of a text box.

    ``detected_box`` is the original OCR/localisation rectangle and is deliberately
    kept separate from the editable bubble boundary.  It is therefore a reliable
    ownership seed when two printed caption panels physically touch or one automatic
    polygon accidentally includes part of its neighbour.
    """
    if box.detected_box and len(box.detected_box) == 4:
        detected = _clipped_rectangle(box.detected_box, image_size)
        if detected[2] > detected[0] and detected[3] > detected[1]:
            return detected
    fallback = _clipped_rectangle((box.x, box.y, box.x + box.width, box.y + box.height), image_size)
    if fallback[2] <= fallback[0] or fallback[3] <= fallback[1]:
        return 0, 0, 1, 1
    # A small central seed is safer than treating an already-bad editable boundary
    # as belonging wholesale to this box.
    x1, y1, x2, y2 = fallback
    inset_x = max(0, int(round((x2 - x1) * 0.28)))
    inset_y = max(0, int(round((y2 - y1) * 0.28)))
    return x1 + inset_x, y1 + inset_y, max(x1 + inset_x + 1, x2 - inset_x), max(y1 + inset_y + 1, y2 - inset_y)


def _distance_to_rectangle_grid(
    xs: np.ndarray,
    ys: np.ndarray,
    rectangle: tuple[int, int, int, int],
) -> np.ndarray:
    x1, y1, x2, y2 = rectangle
    right = max(x1, x2 - 1)
    bottom = max(y1, y2 - 1)
    dx = np.maximum(np.maximum(x1 - xs, 0), xs - right)
    dy = np.maximum(np.maximum(y1 - ys, 0), ys - bottom)
    return dx.astype(np.float32) ** 2 + dy.astype(np.float32) ** 2



def _ownership_expansion_ratio(box: TextBox, image_size: tuple[int, int]) -> float:
    seed = _seed_rectangle(box, image_size)
    seed_area = max(1, (seed[2] - seed[0]) * (seed[3] - seed[1]))
    claim_area = max(1, shape_area(box_shape(box)))
    return claim_area / seed_area

def owned_page_mask(
    box: TextBox,
    boxes: Iterable[TextBox],
    image_size: tuple[int, int],
    *,
    gap: int = 1,
) -> np.ndarray:
    """Return the pixels owned by one editable box as a full-page mask.

    Automatic bubble detection can legitimately return one connected white region
    for two neighbouring caption panels.  Simple rectangle or polygon overlap tests
    cannot decide which words own that shared region.  This routine partitions every
    contested pixel by distance to each box's *original OCR rectangle*, then keeps
    the connected component that contains (or most strongly overlaps) the selected
    box's OCR seed.  Editing one caption therefore cannot clean or render through
    the caption beside it, even when the printed panels touch.
    """
    width, height = max(1, int(image_size[0])), max(1, int(image_size[1]))
    result = np.zeros((height, width), dtype=np.uint8)
    target_shape = box_shape(box)
    target_bounds = shape_bbox(target_shape)
    if not target_shape or not target_bounds:
        return result
    bx1 = max(0, target_bounds[0])
    by1 = max(0, target_bounds[1])
    bx2 = min(width, target_bounds[2])
    by2 = min(height, target_bounds[3])
    if bx2 <= bx1 or by2 <= by1:
        return result

    bounds = (bx1, by1, bx2, by2)
    original = _mask_for_shape(target_shape, bounds)
    owned = original.copy()
    if not np.any(owned):
        return result

    yy, xx = np.indices(owned.shape, dtype=np.int32)
    xx = xx + bx1
    yy = yy + by1
    target_seed = _seed_rectangle(box, image_size)
    target_distance = _distance_to_rectangle_grid(xx, yy, target_seed)
    target_expansion = _ownership_expansion_ratio(box, image_size)
    target_seed_mask = np.zeros_like(owned)
    sx1 = max(bx1, target_seed[0]) - bx1
    sy1 = max(by1, target_seed[1]) - by1
    sx2 = min(bx2, target_seed[2]) - bx1
    sy2 = min(by2, target_seed[3]) - by1
    if sx2 > sx1 and sy2 > sy1:
        target_seed_mask[sy1:sy2, sx1:sx2] = 255

    lost = np.zeros_like(owned)
    for other in boxes:
        if other.id == box.id:
            continue
        other_shape = box_shape(other)
        other_bounds = shape_bbox(other_shape)
        if not other_shape or not other_bounds:
            continue
        if other_bounds[2] <= bx1 or other_bounds[0] >= bx2 or other_bounds[3] <= by1 or other_bounds[1] >= by2:
            # Even a poor neighbour polygon must still protect its OCR lettering
            # when that core lies inside this oversized target polygon.
            other_claim = np.zeros_like(owned)
        else:
            other_claim = _mask_for_shape(other_shape, bounds)
        other_seed = _seed_rectangle(other, image_size)
        other_distance = _distance_to_rectangle_grid(xx, yy, other_seed)
        contested = (original > 0) & (other_claim > 0)
        other_expansion = _ownership_expansion_ratio(other, image_size)
        # Prefer the more specific boundary. A compact box closely surrounding
        # its OCR region must not be reflowed merely because a neighbour's bad
        # automatic polygon swallowed the whole connected caption panel.
        if target_expansion * 1.35 < other_expansion:
            target_loses = np.zeros_like(contested)
        elif other_expansion * 1.35 < target_expansion:
            target_loses = contested
        else:
            target_loses = contested & (other_distance < target_distance)
        lost[target_loses] = 255

        # Hard-protect the neighbour's source lettering rectangle. This is the
        # final safety net for malformed/connected polygons and directly prevents
        # the selected cleanup operation from erasing neighbouring words.
        ox1 = max(bx1, other_seed[0]) - bx1
        oy1 = max(by1, other_seed[1]) - by1
        ox2 = min(bx2, other_seed[2]) - bx1
        oy2 = min(by2, other_seed[3]) - by1
        if ox2 > ox1 and oy2 > oy1:
            lost[oy1:oy2, ox1:ox2] = 255

    pad = max(0, int(gap))
    if pad and np.any(lost):
        lost = cv2.dilate(lost, np.ones((pad * 2 + 1, pad * 2 + 1), np.uint8), iterations=1)
    # The selected box always owns its own OCR core, even if the OCR rectangles
    # slightly touch.
    lost[target_seed_mask > 0] = 0
    owned[lost > 0] = 0

    # Keep only the connected piece associated with the selected OCR rectangle.
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(owned, connectivity=8)
    if labels_count > 1:
        best_label = -1
        best_score = -1
        for label in range(1, labels_count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            seed_overlap = int(np.count_nonzero((labels == label) & (target_seed_mask > 0)))
            score = seed_overlap * 1_000_000 + area
            if score > best_score:
                best_score = score
                best_label = label
        if best_label > 0:
            owned = np.where(labels == best_label, 255, 0).astype(np.uint8)

    # Avoid losing the target completely when legacy metadata is very poor.
    if np.count_nonzero(owned) < 16:
        fallback = cv2.bitwise_and(original, target_seed_mask)
        if np.count_nonzero(fallback) >= 4:
            owned = fallback
        else:
            owned = original

    result[by1:by2, bx1:bx2] = owned
    return result



def isolate_owned_shape(
    box: TextBox,
    boxes: Iterable[TextBox],
    image_size: tuple[int, int],
    *,
    gap: int = 1,
    maximum_points: int = 32,
) -> SeparatedShape | None:
    """Convert a box's OCR-owned mask back into an editable polygon."""
    values = list(boxes)
    mask = owned_page_mask(box, values, image_size, gap=gap)
    pixels = int(np.count_nonzero(mask))
    if pixels < 16:
        return None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    epsilon = max(1.0, perimeter * 0.006)
    approximation = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    limit = max(4, int(maximum_points))
    while len(approximation) > limit and epsilon < max(2.0, perimeter * 0.05):
        epsilon *= 1.25
        approximation = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(approximation) < 3:
        x, y, width, height = cv2.boundingRect(contour)
        approximation = np.asarray(
            [[x, y], [x + width - 1, y], [x + width - 1, y + height - 1], [x, y + height - 1]],
            dtype=np.int32,
        )
    points = [[int(x), int(y)] for x, y in approximation]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    bbox = (min(xs), min(ys), max(xs) + 1, max(ys) + 1)
    original_pixels = shape_area(box_shape(box))
    return SeparatedShape(
        points=points,
        bbox=bbox,
        removed_pixels=max(0, original_pixels - pixels),
        overlap_pixels=max(0, original_pixels - pixels),
    )


def normalise_automatic_ownership(
    boxes: Iterable[TextBox],
    image_size: tuple[int, int],
    *,
    gap: int = 1,
) -> int:
    """Physically split oversized automatic polygons after all OCR boxes exist.

    Boundary detection historically processed boxes one at a time, so the first box
    in a connected caption cluster could consume a box discovered later.  A final
    all-pairs ownership pass removes only substantial foreign areas and leaves manual
    polygons untouched.
    """
    values = list(boxes)
    changed = 0
    for box in values:
        if box.boundary_mode != "auto" or box.detected_box is None:
            continue
        original_area = max(1, shape_area(box_shape(box)))
        result = isolate_owned_shape(box, values, image_size, gap=gap)
        if result is None:
            continue
        minimum_change = max(32, int(original_area * 0.015))
        if result.removed_pixels < minimum_change:
            continue
        x1, y1, x2, y2 = result.bbox
        if x2 <= x1 or y2 <= y1:
            continue
        box.x, box.y = x1, y1
        box.width, box.height = x2 - x1, y2 - y1
        box.boundary_points = result.points
        box.issue = ""
        changed += 1
    return changed

def owned_local_mask(
    box: TextBox,
    boxes: Iterable[TextBox],
    image_size: tuple[int, int],
    *,
    gap: int = 1,
) -> np.ndarray:
    """Return an ownership mask in the selected box's local coordinates."""
    width, height = max(1, int(box.width)), max(1, int(box.height))
    local = np.zeros((height, width), dtype=np.uint8)
    page = owned_page_mask(box, boxes, image_size, gap=gap)
    page_height, page_width = page.shape
    x1, y1 = int(box.x), int(box.y)
    x2, y2 = x1 + width, y1 + height
    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(page_width, x2), min(page_height, y2)
    if sx2 <= sx1 or sy2 <= sy1:
        return local
    dx1, dy1 = sx1 - x1, sy1 - y1
    dx2, dy2 = dx1 + (sx2 - sx1), dy1 + (sy2 - sy1)
    local[dy1:dy2, dx1:dx2] = page[sy1:sy2, sx1:sx2]
    return local

def shape_area(points: Iterable[Sequence[int]]) -> int:
    clean = _clean_points(points)
    bounds = shape_bbox(clean)
    if not clean or not bounds:
        return 0
    return int(np.count_nonzero(_mask_for_shape(clean, bounds)))


def intersection_pixels(
    left: Iterable[Sequence[int]],
    right: Iterable[Sequence[int]],
    *,
    gap: int = 0,
) -> int:
    a = _clean_points(left)
    b = _clean_points(right)
    a_bounds = shape_bbox(a)
    b_bounds = shape_bbox(b)
    if not a or not b or not a_bounds or not b_bounds:
        return 0
    pad = max(0, int(gap))
    ix1 = max(a_bounds[0], b_bounds[0] - pad)
    iy1 = max(a_bounds[1], b_bounds[1] - pad)
    ix2 = min(a_bounds[2], b_bounds[2] + pad)
    iy2 = min(a_bounds[3], b_bounds[3] + pad)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    bounds = (ix1, iy1, ix2, iy2)
    a_mask = _mask_for_shape(a, bounds)
    b_mask = _mask_for_shape(b, bounds)
    if pad:
        kernel = np.ones((pad * 2 + 1, pad * 2 + 1), dtype=np.uint8)
        b_mask = cv2.dilate(b_mask, kernel, iterations=1)
    return int(np.count_nonzero((a_mask > 0) & (b_mask > 0)))


def overlap_ratio_smaller(
    left: Iterable[Sequence[int]],
    right: Iterable[Sequence[int]],
    *,
    gap: int = 0,
) -> float:
    overlap = intersection_pixels(left, right, gap=gap)
    if overlap <= 0:
        return 0.0
    denominator = max(1, min(shape_area(left), shape_area(right)))
    return overlap / denominator


def overlapping_box_ids(
    boxes: Iterable[TextBox],
    *,
    threshold: float = 0.01,
    gap: int = 0,
) -> set[str]:
    values = list(boxes)
    result: set[str] = set()
    for left in range(len(values)):
        left_shape = box_shape(values[left])
        for right in range(left + 1, len(values)):
            right_shape = box_shape(values[right])
            if overlap_ratio_smaller(left_shape, right_shape, gap=gap) > threshold:
                result.add(values[left].id)
                result.add(values[right].id)
    return result


def _target_rectangle(box: TextBox) -> tuple[int, int, int, int]:
    if box.detected_box and len(box.detected_box) == 4:
        try:
            x1, y1, x2, y2 = [int(value) for value in box.detected_box]
            if x2 > x1 and y2 > y1:
                return x1, y1, x2, y2
        except (TypeError, ValueError):
            pass
    return box.x, box.y, box.x + box.width, box.y + box.height


def subtract_neighbour_shapes(
    box: TextBox,
    neighbours: Iterable[TextBox],
    image_size: tuple[int, int],
    *,
    gap: int = 2,
    minimum_remaining_ratio: float = 0.16,
) -> SeparatedShape | None:
    """Remove neighbouring text-box geometry from one selected boundary.

    The connected piece that best covers the selected box's original OCR rectangle
    is retained. This lets a bad combined auto-boundary be split back into its own
    caption without guessing from page colour again.
    """
    width, height = max(1, int(image_size[0])), max(1, int(image_size[1]))
    active = box_shape(box)
    active_bounds = shape_bbox(active)
    if not active or not active_bounds:
        return None
    x1 = max(0, active_bounds[0])
    y1 = max(0, active_bounds[1])
    x2 = min(width, active_bounds[2])
    y2 = min(height, active_bounds[3])
    if x2 <= x1 or y2 <= y1:
        return None
    bounds = (x1, y1, x2, y2)
    active_mask = _mask_for_shape(active, bounds)
    active_pixels = int(np.count_nonzero(active_mask))
    if active_pixels <= 0:
        return None

    forbidden = np.zeros_like(active_mask)
    for neighbour in neighbours:
        if neighbour.id == box.id:
            continue
        shape = box_shape(neighbour)
        neighbour_bounds = shape_bbox(shape)
        if not shape or not neighbour_bounds:
            continue
        if neighbour_bounds[2] <= x1 or neighbour_bounds[0] >= x2 or neighbour_bounds[3] <= y1 or neighbour_bounds[1] >= y2:
            continue
        cv2.fillPoly(
            forbidden,
            [np.asarray([(px - x1, py - y1) for px, py in shape], dtype=np.int32)],
            255,
        )
    pad = max(0, int(gap))
    if pad and np.any(forbidden):
        forbidden = cv2.dilate(
            forbidden,
            np.ones((pad * 2 + 1, pad * 2 + 1), dtype=np.uint8),
            iterations=1,
        )
    overlap_pixels = int(np.count_nonzero((active_mask > 0) & (forbidden > 0)))
    if overlap_pixels <= 0:
        points = [[int(px), int(py)] for px, py in active]
        return SeparatedShape(points, bounds, 0, 0)

    remaining = cv2.bitwise_and(active_mask, cv2.bitwise_not(forbidden))
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(remaining, connectivity=8)
    if labels_count <= 1:
        return None

    target = _target_rectangle(box)
    tx1 = max(x1, min(x2, target[0])) - x1
    ty1 = max(y1, min(y2, target[1])) - y1
    tx2 = max(x1, min(x2, target[2])) - x1
    ty2 = max(y1, min(y2, target[3])) - y1
    target_cx = max(0, min(remaining.shape[1] - 1, int(round((target[0] + target[2]) / 2)) - x1))
    target_cy = max(0, min(remaining.shape[0] - 1, int(round((target[1] + target[3]) / 2)) - y1))

    best_label = -1
    best_score = -1.0
    for label in range(1, labels_count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area <= 0:
            continue
        contains_target = 1 if labels[target_cy, target_cx] == label else 0
        target_overlap = 0
        if tx2 > tx1 and ty2 > ty1:
            target_overlap = int(np.count_nonzero(labels[ty1:ty2, tx1:tx2] == label))
        score = contains_target * 1_000_000_000 + target_overlap * 1000 + area
        if score > best_score:
            best_score = float(score)
            best_label = label
    if best_label < 0:
        return None

    chosen = np.where(labels == best_label, 255, 0).astype(np.uint8)
    chosen_pixels = int(np.count_nonzero(chosen))
    if chosen_pixels < max(36, int(active_pixels * max(0.02, minimum_remaining_ratio))):
        return None

    chosen = cv2.morphologyEx(chosen, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(chosen, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    epsilon = max(1.0, perimeter * 0.008)
    approximation = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    while len(approximation) > 28 and epsilon < perimeter * 0.04:
        epsilon *= 1.25
        approximation = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(approximation) < 3:
        bx, by, bw, bh = cv2.boundingRect(contour)
        approximation = np.asarray(
            [[bx, by], [bx + bw - 1, by], [bx + bw - 1, by + bh - 1], [bx, by + bh - 1]],
            dtype=np.int32,
        )

    points = [[int(px + x1), int(py + y1)] for px, py in approximation]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    bbox = (min(xs), min(ys), max(xs) + 1, max(ys) + 1)
    return SeparatedShape(
        points=points,
        bbox=bbox,
        removed_pixels=max(0, active_pixels - chosen_pixels),
        overlap_pixels=overlap_pixels,
    )
