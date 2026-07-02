from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
from PIL import Image


@dataclass(slots=True)
class BoundaryDetection:
    points: list[list[int]]
    bbox: tuple[int, int, int, int]
    angle: float
    confidence: float
    irregular: bool


@dataclass(slots=True)
class _Candidate:
    mask: np.ndarray
    score: float
    seed_coverage: float
    inner_coverage: float
    texture: float
    touches_border: int


def _normalise_rect(rectangle: Sequence[int], width: int, height: int) -> tuple[int, int, int, int] | None:
    if len(rectangle) != 4:
        return None
    try:
        x1, y1, x2, y2 = [int(round(float(value))) for value in rectangle]
    except (TypeError, ValueError):
        return None
    x1, x2 = sorted((max(0, x1), min(width, x2)))
    y1, y2 = sorted((max(0, y1), min(height, y2)))
    if x2 - x1 < 6 or y2 - y1 < 6:
        return None
    return x1, y1, x2, y2


def _points_bbox(points: np.ndarray) -> tuple[int, int, int, int]:
    xs = points[:, 0]
    ys = points[:, 1]
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _local_standard_deviation(gray: np.ndarray, window: int = 7) -> np.ndarray:
    size = max(3, int(window) | 1)
    values = gray.astype(np.float32)
    mean = cv2.blur(values, (size, size))
    mean_square = cv2.blur(values * values, (size, size))
    return np.sqrt(np.maximum(mean_square - mean * mean, 0.0))


def _dominant_seed_colour(
    lab: np.ndarray,
    gray: np.ndarray,
    local_std: np.ndarray,
    seed_rect: tuple[int, int, int, int],
) -> np.ndarray:
    """Estimate the flat paper/caption colour inside the selected text box.

    The previous detector relied mostly on a broad brightness threshold. Manga
    halftones contain many isolated white pixels, so that threshold could join a
    caption to nearby artwork. Here we favour bright, low-texture seed pixels and
    compare the surrounding crop in Lab colour space instead.
    """
    x1, y1, x2, y2 = seed_rect
    seed_gray = gray[y1:y2, x1:x2]
    seed_std = local_std[y1:y2, x1:x2]
    seed_lab = lab[y1:y2, x1:x2]
    if seed_gray.size == 0:
        return np.array([255.0, 128.0, 128.0], dtype=np.float32)

    brightness_cut = float(np.percentile(seed_gray, 58))
    texture_cut = float(np.percentile(seed_std, 68))
    selected = (seed_gray >= brightness_cut) & (seed_std <= max(8.0, texture_cut))
    samples = seed_lab[selected]
    if len(samples) < 24:
        selected = seed_gray >= float(np.percentile(seed_gray, 70))
        samples = seed_lab[selected]
    if len(samples) == 0:
        samples = seed_lab.reshape(-1, 3)

    # Ignore the darker half of the remaining samples. This keeps black lettering
    # and outlines from pulling the estimate away from the bubble background.
    if len(samples) >= 12:
        luminance = samples[:, 0]
        samples = samples[luminance >= np.percentile(luminance, 52)]
    return np.median(samples, axis=0).astype(np.float32)


def _candidate_masks(
    crop: np.ndarray,
    seed_rect: tuple[int, int, int, int],
) -> tuple[list[np.ndarray], np.ndarray]:
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    local_std = _local_standard_deviation(gray, 7)
    x1, y1, x2, y2 = seed_rect
    seed_gray = gray[y1:y2, x1:x2]
    centre = _dominant_seed_colour(lab, gray, local_std, seed_rect)
    colour_distance = np.linalg.norm(lab - centre, axis=2)

    masks: list[np.ndarray] = []

    # Strict paper masks. The old implementation capped this threshold at 225,
    # which admitted large areas of manga screentone. Using strict alternatives
    # keeps the flat white caption connected while excluding most halftone dots.
    if seed_gray.size:
        adaptive_values = (
            int(np.clip(np.percentile(seed_gray, 75) - 10, 205, 248)),
            int(np.clip(np.percentile(seed_gray, 90) - 18, 210, 248)),
            235,
            245,
        )
    else:
        adaptive_values = (235, 245)
    for threshold in sorted(set(adaptive_values), reverse=True):
        very_bright = gray >= min(252, threshold + 8)
        flat_enough = local_std <= 35.0
        mask = ((gray >= threshold) & (flat_enough | very_bright)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        masks.append(mask)

    # Colour-similarity masks also handle cream, grey and lightly coloured boxes.
    # The texture gate prevents a same-coloured patch of detailed background from
    # being treated as part of the caption.
    for tolerance in (10.0, 16.0, 24.0, 32.0):
        close_colour = colour_distance <= tolerance
        very_close = colour_distance <= tolerance * 0.55
        mask = (close_colour & ((local_std <= 35.0) | very_close)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        masks.append(mask)

    return masks, local_std


def _score_component(
    labels: np.ndarray,
    stats: np.ndarray,
    label: int,
    seed_rect: tuple[int, int, int, int],
    local_std: np.ndarray,
) -> _Candidate | None:
    x1, y1, x2, y2 = seed_rect
    seed_width = max(1, x2 - x1)
    seed_height = max(1, y2 - y1)
    seed_area = max(1, seed_width * seed_height)
    x, y, width, height, area = [int(value) for value in stats[label]]
    if area < max(70, int(seed_area * 0.045)):
        return None
    if area > labels.size * 0.78:
        return None

    component = labels == label
    seed_pixels = component[y1:y2, x1:x2]
    seed_coverage = float(seed_pixels.mean()) if seed_pixels.size else 0.0

    inset_x = min(max(2, int(seed_width * 0.15)), max(2, seed_width // 3))
    inset_y = min(max(2, int(seed_height * 0.15)), max(2, seed_height // 3))
    inner_x1, inner_y1 = x1 + inset_x, y1 + inset_y
    inner_x2, inner_y2 = max(inner_x1 + 1, x2 - inset_x), max(inner_y1 + 1, y2 - inset_y)
    inner_pixels = component[inner_y1:inner_y2, inner_x1:inner_x2]
    inner_coverage = float(inner_pixels.mean()) if inner_pixels.size else seed_coverage
    if max(seed_coverage, inner_coverage) < 0.075:
        return None

    intersection_width = max(0, min(x + width, x2) - max(x, x1))
    intersection_height = max(0, min(y + height, y2) - max(y, y1))
    intersection = intersection_width * intersection_height
    union = max(1, width * height + seed_area - intersection)
    bbox_iou = intersection / union

    centre_x, centre_y = (x1 + x2) // 2, (y1 + y2) // 2
    centre_bonus = 1.0 if labels[centre_y, centre_x] == label else 0.0
    touches_border = int(x <= 1) + int(y <= 1) + int(x + width >= labels.shape[1] - 1) + int(y + height >= labels.shape[0] - 1)

    area_ratio = area / seed_area
    # Penalise extreme growth, but retain enough freedom for stepped/L-shaped
    # captions whose rectangular OCR box contains a deliberately empty corner.
    size_penalty = abs(math.log(max(0.15, min(8.0, area_ratio))))
    horizontal_growth = max(0, x1 - x) + max(0, x + width - x2)
    vertical_growth = max(0, y1 - y) + max(0, y + height - y2)
    growth_penalty = max(0.0, horizontal_growth / (seed_width * 1.2) - 0.30)
    growth_penalty += max(0.0, vertical_growth / (seed_height * 1.2) - 0.30)

    texture = float(np.median(local_std[component])) if area else 99.0
    texture_penalty = max(0.0, (texture - 28.0) / 25.0)

    score = (
        inner_coverage * 2.30
        + seed_coverage * 1.30
        + bbox_iou * 1.20
        + centre_bonus * 0.70
        + min(area_ratio, 2.0) * 0.25
        - size_penalty * 1.10
        - touches_border * 0.70
        - growth_penalty * 1.20
        - texture_penalty * 0.80
    )

    # Hard safety gates stop the detector from swallowing an entire light panel or
    # page margin. A large candidate is still allowed when it strongly covers the
    # selected text area, as can happen with an L-shaped narration box.
    bbox_ratio = (width * height) / seed_area
    if bbox_ratio > 6.5 and inner_coverage < 0.45:
        return None
    if touches_border >= 2 and inner_coverage < 0.55:
        return None

    return _Candidate(
        mask=np.where(component, 255, 0).astype(np.uint8),
        score=float(score),
        seed_coverage=seed_coverage,
        inner_coverage=inner_coverage,
        texture=texture,
        touches_border=touches_border,
    )


def _best_component(
    masks: Iterable[np.ndarray],
    seed_rect: tuple[int, int, int, int],
    local_std: np.ndarray,
) -> _Candidate | None:
    best: _Candidate | None = None
    for mask in masks:
        labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for label in range(1, labels_count):
            candidate = _score_component(labels, stats, label, seed_rect, local_std)
            if candidate and (best is None or candidate.score > best.score):
                best = candidate
    return best


def _largest_polygon(component: np.ndarray, offset_x: int, offset_y: int) -> list[list[int]]:
    # Smooth one-pixel compression speckles after the correct component has been
    # selected. This is intentionally done after selection so morphology cannot
    # bridge a caption to nearby artwork.
    component = cv2.morphologyEx(component, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    component = cv2.morphologyEx(component, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    perimeter = cv2.arcLength(contour, True)
    epsilon = max(1.5, perimeter * 0.009)
    approximation = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    while len(approximation) > 24 and epsilon < perimeter * 0.040:
        epsilon *= 1.30
        approximation = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(approximation) < 3:
        x, y, width, height = cv2.boundingRect(contour)
        approximation = np.array(
            [[x, y], [x + width - 1, y], [x + width - 1, y + height - 1], [x, y + height - 1]]
        )
    return [[int(x + offset_x), int(y + offset_y)] for x, y in approximation]


def _rotation_angle(component: np.ndarray) -> float:
    points = cv2.findNonZero(component)
    if points is None or len(points) < 8:
        return 0.0
    (_, _), (width, height), raw_angle = cv2.minAreaRect(points)
    if width <= 0 or height <= 0:
        return 0.0
    angle = float(raw_angle)
    if width < height:
        angle += 90.0
    # Text/page boxes are equivalent every 90 degrees. Normalising to the nearest
    # horizontal orientation prevents an ordinary upright rectangle reporting -90°.
    while angle > 45.0:
        angle -= 90.0
    while angle < -45.0:
        angle += 90.0
    return 0.0 if abs(angle) < 1.5 else round(angle, 1)



def _shape_points(raw_shape: Any) -> list[tuple[int, int]]:
    if not isinstance(raw_shape, (list, tuple)):
        return []
    if len(raw_shape) == 4 and all(isinstance(value, (int, float)) for value in raw_shape):
        x1, y1, x2, y2 = [int(round(float(value))) for value in raw_shape]
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if x2 <= x1 or y2 <= y1:
            return []
        return [(x1, y1), (x2 - 1, y1), (x2 - 1, y2 - 1), (x1, y2 - 1)]
    points: list[tuple[int, int]] = []
    for raw in raw_shape:
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            continue
        try:
            points.append((int(round(float(raw[0]))), int(round(float(raw[1])))))
        except (TypeError, ValueError):
            continue
    return points if len(points) >= 3 else []


def _remove_exclusion_shapes(
    component: np.ndarray,
    exclusion_shapes: Iterable[Any] | None,
    *,
    crop_origin: tuple[int, int],
    gap: int,
    seed_rect: tuple[int, int, int, int],
    local_std: np.ndarray,
) -> np.ndarray | None:
    if not exclusion_shapes:
        return component
    offset_x, offset_y = crop_origin
    forbidden = np.zeros_like(component)
    for raw_shape in exclusion_shapes:
        points = _shape_points(raw_shape)
        if len(points) < 3:
            continue
        local = np.asarray([(x - offset_x, y - offset_y) for x, y in points], dtype=np.int32)
        cv2.fillPoly(forbidden, [local], 255)
    pad = max(0, int(gap))
    if pad and np.any(forbidden):
        forbidden = cv2.dilate(
            forbidden,
            np.ones((pad * 2 + 1, pad * 2 + 1), dtype=np.uint8),
            iterations=1,
        )
    if not np.any(forbidden):
        return component
    clipped = cv2.bitwise_and(component, cv2.bitwise_not(forbidden))
    if not np.any(clipped):
        return None
    # Excluding a neighbouring box can split a previously connected pale region.
    # Keep only the remaining component that best covers this box's seed/OCR area.
    best = _best_component([clipped], seed_rect, local_std)
    return best.mask if best else None

def detect_boundary(
    image_bytes: bytes,
    rectangle: Sequence[int],
    *,
    padding: int = 0,
    exclusion_shapes: Iterable[Any] | None = None,
    exclusion_gap: int = 2,
) -> BoundaryDetection | None:
    """Detect the flat physical bubble/caption surrounding a selected OCR box.

    Detection is local, colour-aware and texture-aware. It supports concave shapes
    such as stepped or L-shaped narration panels while rejecting nearby halftone
    artwork that merely contains many bright pixels.
    """
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        return None
    rgb = np.asarray(image)
    height, width = rgb.shape[:2]
    selected = _normalise_rect(rectangle, width, height)
    if not selected:
        return None
    x1, y1, x2, y2 = selected

    margin_x = max(28, int((x2 - x1) * 0.85))
    margin_y = max(28, int((y2 - y1) * 0.85))
    sx1, sy1 = max(0, x1 - margin_x), max(0, y1 - margin_y)
    sx2, sy2 = min(width, x2 + margin_x), min(height, y2 + margin_y)
    crop = rgb[sy1:sy2, sx1:sx2]
    if crop.size == 0:
        return None
    local_rect = (x1 - sx1, y1 - sy1, x2 - sx1, y2 - sy1)

    masks, local_std = _candidate_masks(crop, local_rect)
    candidate = _best_component(masks, local_rect, local_std)
    if not candidate or candidate.score < -0.35:
        return None

    component = candidate.mask
    pad = int(padding)
    if pad > 0:
        size = max(3, min(61, pad * 2 + 1))
        component = cv2.dilate(component, np.ones((size, size), np.uint8), iterations=1)
    elif pad < 0:
        size = max(3, min(61, abs(pad) * 2 + 1))
        component = cv2.erode(component, np.ones((size, size), np.uint8), iterations=1)

    component = _remove_exclusion_shapes(
        component,
        exclusion_shapes,
        crop_origin=(sx1, sy1),
        gap=exclusion_gap,
        seed_rect=local_rect,
        local_std=local_std,
    )
    if component is None or not np.any(component):
        return None

    points = _largest_polygon(component, sx1, sy1)
    if len(points) < 3:
        return None
    points_np = np.asarray(points, dtype=np.int32)
    bx1, by1, bx2, by2 = _points_bbox(points_np)
    bx1, by1 = max(0, bx1), max(0, by1)
    bx2, by2 = min(width, bx2), min(height, by2)
    if bx2 - bx1 < 8 or by2 - by1 < 8:
        return None

    contour_area = abs(float(cv2.contourArea(points_np.reshape(-1, 1, 2))))
    bbox_area = max(1.0, float((bx2 - bx1) * (by2 - by1)))
    fill_ratio = contour_area / bbox_area
    irregular = fill_ratio < 0.91 or len(points) > 6

    # A score around 1.5 is already a useful conservative match. Scores above 4
    # are typically exact flat caption interiors. Keep confidence honest so the UI
    # can refuse a weak result instead of replacing a serviceable manual box.
    confidence = max(0.0, min(1.0, (candidate.score + 0.60) / 4.80))
    return BoundaryDetection(
        points=points,
        bbox=(bx1, by1, bx2, by2),
        angle=_rotation_angle(component),
        confidence=round(confidence, 3),
        irregular=irregular,
    )


def scale_polygon(
    points: Iterable[Sequence[int]],
    old_rect: Sequence[int],
    new_rect: Sequence[int],
) -> list[list[int]]:
    old_x1, old_y1, old_x2, old_y2 = [float(value) for value in old_rect]
    new_x1, new_y1, new_x2, new_y2 = [float(value) for value in new_rect]
    old_width, old_height = max(1.0, old_x2 - old_x1), max(1.0, old_y2 - old_y1)
    new_width, new_height = max(1.0, new_x2 - new_x1), max(1.0, new_y2 - new_y1)
    result: list[list[int]] = []
    for raw in points:
        if len(raw) != 2:
            continue
        px, py = float(raw[0]), float(raw[1])
        result.append(
            [
                int(round(new_x1 + (px - old_x1) * new_width / old_width)),
                int(round(new_y1 + (py - old_y1) * new_height / old_height)),
            ]
        )
    return result


def polygon_bbox(points: Iterable[Sequence[int]]) -> tuple[int, int, int, int] | None:
    clean = [(int(point[0]), int(point[1])) for point in points if len(point) == 2]
    if len(clean) < 3:
        return None
    xs = [point[0] for point in clean]
    ys = [point[1] for point in clean]
    return min(xs), min(ys), max(xs) + 1, max(ys) + 1
