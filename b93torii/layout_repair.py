from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .imaging import draw_text_with_fallback
from .localisation_engine import localise_text
from .page_localisation import PageGroup, localise_page_groups
from .source_style import analyse_source_style, font_for_style
from .translation_quality import (
    CJK_RE as _CJK_RE,
    PROMPT_LEAK_RE as _PROMPT_LEAK_RE,
    clean_model_text,
    quality_issues,
    target_allows_cjk,
)


@dataclass(slots=True)
class Region:
    xyxy: tuple[int, int, int, int]
    source: str
    translation: str
    angle: float = 0.0
    font_size: int = 24

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.xyxy
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def vertical(self) -> bool:
        x1, y1, x2, y2 = self.xyxy
        return (y2 - y1) > (x2 - x1) * 1.15


@dataclass(slots=True)
class WhiteRegion:
    contour: np.ndarray
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    area: float


@dataclass(slots=True)
class LocalBox:
    bbox: tuple[int, int, int, int]
    mask: np.ndarray

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(1, (x2 - x1) * (y2 - y1))


@dataclass(slots=True)
class RepairResult:
    path: Path
    repaired_groups: int
    skipped_groups: int
    warnings: list[str]
    min_font_size: int | None
    max_overflow: int
    groups: list[dict] = field(default_factory=list)


def _first_existing_font(candidates: Iterable[Path]) -> str:
    for candidate in candidates:
        try:
            if candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    return ""


def _source_style_font(configured: str, *, style: str) -> str:
    return font_for_style(configured, style) or discover_comic_font(configured)


def _mask_boundary_points(mask: np.ndarray, bbox: tuple[int, int, int, int]) -> list[list[int]]:
    """Return a stable simplified absolute polygon for a physical bubble mask."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    perimeter = max(1.0, cv2.arcLength(contour, True))
    approx = cv2.approxPolyDP(contour, max(1.0, perimeter * 0.006), True)
    x1, y1, _, _ = bbox
    points = [[int(point[0][0]) + x1, int(point[0][1]) + y1] for point in approx]
    return points if len(points) >= 3 else []


def _region_style(local_box: LocalBox, regions: list[Region], *, unboxed: bool = False) -> str:
    if unboxed or any(abs(region.angle) >= 3.0 for region in regions):
        return "sign"
    x1, y1, x2, y2 = local_box.bbox
    bbox_area = max(1, (x2 - x1) * (y2 - y1))
    fill = float(np.count_nonzero(local_box.mask)) / float(bbox_area)
    # Rectangular narration panels have very high mask fill and hard corners.
    return "narration" if fill >= 0.86 else "dialogue"


def discover_comic_font(configured: str = "") -> str:
    candidates: list[Path] = []
    if configured:
        candidates.append(Path(configured))
    windir = Path(__import__("os").environ.get("WINDIR", r"C:\Windows"))
    candidates.extend(
        [
            windir / "Fonts" / "animeace2_reg.ttf",
            windir / "Fonts" / "animeace2bb_reg.ttf",
            windir / "Fonts" / "ccwildwordsroman.ttf",
            windir / "Fonts" / "comic.ttf",
            windir / "Fonts" / "comicbd.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        ]
    )
    for candidate in candidates:
        try:
            if candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    return ""


def load_metadata(path: Path) -> list[Region]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    regions: list[Region] = []
    for raw in payload.get("regions", []):
        coords = raw.get("xyxy") or []
        if len(coords) != 4:
            continue
        x1, y1, x2, y2 = [int(round(float(value))) for value in coords]
        if x2 <= x1 or y2 <= y1:
            continue
        regions.append(
            Region(
                xyxy=(x1, y1, x2, y2),
                source=str(raw.get("text", "")).strip(),
                translation=str(raw.get("translation", "")).strip(),
                angle=float(raw.get("angle", 0.0) or 0.0),
                font_size=max(8, int(raw.get("font_size", 24) or 24)),
            )
        )
    return regions


def _contour_mask(shape: tuple[int, int], contour: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    return mask


def detect_white_regions(image_rgb: np.ndarray) -> list[WhiteRegion]:
    """Find enclosed white speech bubbles and narration boxes.

    The detector deliberately excludes components touching an image edge, large page
    backgrounds, thin artwork highlights, and highly sparse components. It is used
    only as a conservative post-render repair; unboxed text remains untouched.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    page_area = float(height * width)
    # A fixed high threshold works well for monochrome pages while still accepting
    # lightly compressed JPEG whites. Closing only small gaps reconnects letters'
    # holes without joining neighbouring boxes.
    binary = np.where(gray >= 218, 255, 0).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[WhiteRegion] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        contour_area = float(cv2.contourArea(contour))
        bbox_area = float(max(1, w * h))
        if min(w, h) < 38 or contour_area < max(1500.0, page_area * 0.00065):
            continue
        if bbox_area > page_area * 0.16:
            continue
        if x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1:
            continue
        fill_ratio = contour_area / bbox_area
        if fill_ratio < 0.48:
            continue
        mask = _contour_mask(gray.shape, contour)
        pixels = gray[mask > 0]
        if pixels.size == 0 or float(np.mean(pixels)) < 198 or float(np.percentile(pixels, 60)) < 225:
            continue
        candidates.append(WhiteRegion(contour=contour, mask=mask, bbox=(x, y, x + w, y + h), area=contour_area))

    # Remove nested/duplicate contours. Keep the smaller, more specific enclosing
    # region when both contain the same centre, unless it is implausibly tiny.
    candidates.sort(key=lambda item: item.area)
    result: list[WhiteRegion] = []
    for candidate in candidates:
        x1, y1, x2, y2 = candidate.bbox
        duplicate = False
        for kept in result:
            kx1, ky1, kx2, ky2 = kept.bbox
            ix1, iy1 = max(x1, kx1), max(y1, ky1)
            ix2, iy2 = min(x2, kx2), min(y2, ky2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter / max(1, min((x2 - x1) * (y2 - y1), (kx2 - kx1) * (ky2 - ky1))) > 0.92:
                duplicate = True
                break
        if not duplicate:
            result.append(candidate)
    return result


def _strip_ratio(mask: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    height, width = mask.shape
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    strip = mask[y1:y2, x1:x2]
    return float(np.count_nonzero(strip)) / float(strip.size)


def expand_region_box(image_rgb: np.ndarray, region: Region) -> LocalBox | None:
    """Expand one OCR region to its local white bubble/caption rectangle.

    Expanding from each OCR region rather than from a connected component keeps
    touching L-shaped narration boxes separate. The strips immediately outside the
    current rectangle must remain mostly light; a black border or artwork stops the
    expansion. This is deliberately conservative and is only used for post-render
    repair of enclosed light boxes.
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    # JPEG-safe light mask. Closing text-sized holes lets black glyphs inside a
    # white box coexist with the expansion test without joining distant boxes.
    light = np.where(gray >= 190, 255, 0).astype(np.uint8)
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    x1, y1, x2, y2 = region.xyxy
    pad_x = max(3, int((x2 - x1) * 0.18))
    pad_y = max(3, int((y2 - y1) * 0.08))
    x1, y1 = max(1, x1 - pad_x), max(1, y1 - pad_y)
    x2, y2 = min(width - 1, x2 + pad_x), min(height - 1, y2 + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None

    # Alternate directions in small steps. The central 80% of the orthogonal
    # span is used so corners, tails and neighbouring touching boxes do not pull
    # the rectangle across a junction.
    step = 3
    max_rounds = max(width, height) // step
    for _ in range(max_rounds):
        changed = False
        inner_y1 = y1 + max(1, int((y2 - y1) * 0.10))
        inner_y2 = y2 - max(1, int((y2 - y1) * 0.10))
        inner_x1 = x1 + max(1, int((x2 - x1) * 0.10))
        inner_x2 = x2 - max(1, int((x2 - x1) * 0.10))
        if x1 > 2 and _strip_ratio(light, x1 - step, inner_y1, x1, inner_y2) >= 0.88:
            x1 -= step
            changed = True
        if x2 < width - 2 and _strip_ratio(light, x2, inner_y1, x2 + step, inner_y2) >= 0.88:
            x2 += step
            changed = True
        if y1 > 2 and _strip_ratio(light, inner_x1, y1 - step, inner_x2, y1) >= 0.88:
            y1 -= step
            changed = True
        if y2 < height - 2 and _strip_ratio(light, inner_x1, y2, inner_x2, y2 + step) >= 0.88:
            y2 += step
            changed = True
        if not changed:
            break

    # Snap inward from the black border and reject implausible page/background
    # regions. Boxes must remain mostly light even after the OCR text is included.
    x1, y1, x2, y2 = x1 + 1, y1 + 1, x2 - 1, y2 - 1
    if x2 - x1 < 34 or y2 - y1 < 34:
        return None
    if (x2 - x1) * (y2 - y1) > width * height * 0.18:
        return None
    ratio = _strip_ratio(light, x1, y1, x2, y2)
    if ratio < 0.62:
        return None
    mask = np.zeros_like(gray, dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return LocalBox((x1, y1, x2, y2), mask)


def _bbox_overlap_smaller(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    smaller = max(1, min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)))
    return inter / smaller


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = max(1, (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return inter / union


def _longest_true_run(values: list[bool]) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    run_start: int | None = None
    for index, value in enumerate(values + [False]):
        if value and run_start is None:
            run_start = index
        elif not value and run_start is not None:
            if best is None or index - run_start > best[1] - best[0]:
                best = (run_start, index)
            run_start = None
    return best


def _normalise_light_rectangle(image_rgb: np.ndarray, bbox: tuple[int, int, int, int]) -> LocalBox | None:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    light = np.where(gray >= 190, 1, 0).astype(np.uint8)
    x1, y1, x2, y2 = bbox
    x1, y1 = max(1, x1), max(1, y1)
    x2, y2 = min(gray.shape[1] - 1, x2), min(gray.shape[0] - 1, y2)
    if x2 - x1 < 30 or y2 - y1 < 30:
        return None
    # Only trim stepped/overlapping geometry vertically. Horizontal trimming is
    # unsafe because vertical Japanese glyph columns can make a valid white box
    # appear dark and artificially narrow it.
    crop = light[y1:y2, x1:x2]
    row_ratios = crop.mean(axis=1)
    row_run = _longest_true_run([value >= 0.40 for value in row_ratios.tolist()])
    if row_run is not None and row_run[1] - row_run[0] >= max(30, int((y2 - y1) * 0.55)):
        y1, y2 = y1 + row_run[0], y1 + row_run[1]
    if x2 - x1 < 30 or y2 - y1 < 30:
        return None
    mask = np.zeros_like(gray, dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return LocalBox((x1, y1, x2, y2), mask)


def _axis_overlap(a1: int, a2: int, b1: int, b2: int) -> float:
    overlap = max(0, min(a2, b2) - max(a1, b1))
    return overlap / max(1, min(a2 - a1, b2 - b1))


def _regions_belong_together(a: Region, b: Region, box_a: LocalBox, box_b: LocalBox) -> bool:
    if max(_bbox_iou(box_a.bbox, box_b.bbox), _bbox_overlap_smaller(box_a.bbox, box_b.bbox)) >= 0.58:
        return True
    ax1, ay1, ax2, ay2 = a.xyxy
    bx1, by1, bx2, by2 = b.xyxy
    acx, acy = a.center
    bcx, bcy = b.center
    vertical_overlap = _axis_overlap(ay1, ay2, by1, by2)
    horizontal_overlap = _axis_overlap(ax1, ax2, bx1, bx2)
    # Adjacent Japanese columns inside one box share almost the same vertical
    # span. A 78 px centre limit separates the touching narration boxes on the
    # regression page while still grouping normal 48 px OCR columns.
    if vertical_overlap >= 0.62 and abs(acx - bcx) <= 78:
        return True
    # Horizontal dialogue lines in a bubble are stacked and share their x span.
    if horizontal_overlap >= 0.62 and abs(acy - bcy) <= 72:
        return True
    return False


def _snap_horizontal_edges_to_border(
    image_rgb: np.ndarray,
    bbox: tuple[int, int, int, int],
    raw_bbox: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    x1, y1, x2, y2 = bbox
    rx1, _, rx2, _ = raw_bbox
    sy1, sy2 = max(0, y1), min(gray.shape[0], y2)
    if sy2 - sy1 < 20:
        return bbox

    def best_border(start: int, end: int) -> tuple[int | None, float]:
        best_x, best_score = None, 0.0
        for x in range(max(1, start), min(gray.shape[1] - 1, end) + 1):
            column = gray[sy1:sy2, max(0, x - 1):min(gray.shape[1], x + 2)]
            score = float(np.mean(column < 85))
            if score > best_score:
                best_x, best_score = x, score
        return best_x, best_score

    left, left_score = best_border(x1, min(rx1 - 2, x2 - 1))
    right, right_score = best_border(max(rx2 + 2, x1 + 1), x2)
    if left is not None and left_score >= 0.34:
        x1 = left + 2
    if right is not None and right_score >= 0.34:
        x2 = right - 2
    return x1, y1, x2, y2


def local_box_groups(image_rgb: np.ndarray, regions: list[Region]) -> list[tuple[LocalBox, list[Region]]]:
    candidates: list[tuple[LocalBox, Region]] = []
    for region in regions:
        box = expand_region_box(image_rgb, region)
        if box is not None:
            candidates.append((box, region))
    count = len(candidates)
    parents = list(range(count))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parents[root_right] = root_left

    for i in range(count):
        for j in range(i + 1, count):
            if _regions_belong_together(candidates[i][1], candidates[j][1], candidates[i][0], candidates[j][0]):
                union(i, j)

    buckets: dict[int, tuple[list[LocalBox], list[Region]]] = {}
    for index, (box, region) in enumerate(candidates):
        root = find(index)
        boxes, grouped_regions = buckets.setdefault(root, ([], []))
        boxes.append(box)
        grouped_regions.append(region)

    result: list[tuple[LocalBox, list[Region]]] = []
    for boxes, grouped_regions in buckets.values():
        x1 = min(box.bbox[0] for box in boxes)
        y1 = min(box.bbox[1] for box in boxes)
        x2 = max(box.bbox[2] for box in boxes)
        y2 = max(box.bbox[3] for box in boxes)
        raw_x1 = min(region.xyxy[0] for region in grouped_regions)
        raw_y1 = min(region.xyxy[1] for region in grouped_regions)
        raw_x2 = max(region.xyxy[2] for region in grouped_regions)
        raw_y2 = max(region.xyxy[3] for region in grouped_regions)
        widths = sorted(region.xyxy[2] - region.xyxy[0] for region in grouped_regions)
        heights = sorted(region.xyxy[3] - region.xyxy[1] for region in grouped_regions)
        median_w = widths[len(widths) // 2]
        median_h = heights[len(heights) // 2]
        pad_x = max(20, int(median_w * 0.55))
        pad_y = max(16, int(median_h * 0.12))
        # Clamp local flood expansion when a touching neighbouring box pulled one
        # edge far beyond the actual OCR columns. Ordinary borders remain intact.
        x1 = max(x1, raw_x1 - int(pad_x * 1.4))
        x2 = min(x2, raw_x2 + int(pad_x * 1.4))
        y1 = max(y1, raw_y1 - int(pad_y * 1.6))
        y2 = min(y2, raw_y2 + int(pad_y * 1.6))
        raw_bbox = (raw_x1, raw_y1, raw_x2, raw_y2)
        snapped = _snap_horizontal_edges_to_border(image_rgb, (x1, y1, x2, y2), raw_bbox)
        normalised = _normalise_light_rectangle(image_rgb, snapped)
        if normalised is not None:
            result.append((normalised, grouped_regions))
    return result


def _region_overlap(region: Region, white: WhiteRegion) -> float:
    x1, y1, x2, y2 = region.xyxy
    bx1, by1, bx2, by2 = white.bbox
    ix1, iy1 = max(x1, bx1), max(y1, by1)
    ix2, iy2 = min(x2, bx2), min(y2, by2)
    return max(0, ix2 - ix1) * max(0, iy2 - iy1) / max(1, (x2 - x1) * (y2 - y1))


def group_regions(regions: list[Region], whites: list[WhiteRegion]) -> dict[int, list[Region]]:
    groups: dict[int, list[Region]] = {}
    for region in regions:
        cx, cy = region.center
        matches: list[tuple[float, int]] = []
        for index, white in enumerate(whites):
            bx1, by1, bx2, by2 = white.bbox
            if not (bx1 <= cx < bx2 and by1 <= cy < by2):
                continue
            inside = 0 <= cy < white.mask.shape[0] and 0 <= cx < white.mask.shape[1] and white.mask[cy, cx] > 0
            overlap = _region_overlap(region, white)
            if inside or overlap >= 0.55:
                matches.append((white.area, index))
        if matches:
            _, chosen = min(matches)
            groups.setdefault(chosen, []).append(region)
    return groups


def _group_raw_bbox(regions: list[Region]) -> tuple[int, int, int, int]:
    return (
        min(region.xyxy[0] for region in regions),
        min(region.xyxy[1] for region in regions),
        max(region.xyxy[2] for region in regions),
        max(region.xyxy[3] for region in regions),
    )


def _white_contains_region(white: WhiteRegion, region: Region) -> bool:
    cx, cy = region.center
    if not (0 <= cy < white.mask.shape[0] and 0 <= cx < white.mask.shape[1]):
        return False
    return bool(white.mask[cy, cx] > 0) or _region_overlap(region, white) >= 0.30


def hybrid_box_groups(image_rgb: np.ndarray, regions: list[Region]) -> list[tuple[LocalBox, list[Region]]]:
    """Build physical text groups and prefer the actual bubble interior mask.

    v2.1 sometimes retained the rectangular OCR expansion when its area differed
    from an oval speech bubble. The renderer then considered the surrounding panel
    background part of the text region and allowed lettering across the outline.
    Matching by the OCR centres first is much more reliable than comparing only
    bounding-box area, while the local rectangle still keeps touching narration
    panels separate.
    """
    local = local_box_groups(image_rgb, regions)
    whites = detect_white_regions(image_rgb)
    result: list[tuple[LocalBox, list[Region]]] = []
    for box, grouped in local:
        chosen = box
        raw_bbox = _group_raw_bbox(grouped)
        candidates: list[tuple[float, WhiteRegion]] = []
        for white in whites:
            overlap = _bbox_overlap_smaller(box.bbox, white.bbox)
            raw_overlap = _bbox_overlap_smaller(raw_bbox, white.bbox)
            centre_hits = sum(_white_contains_region(white, region) for region in grouped)
            if centre_hits == 0 and raw_overlap < 0.38:
                continue
            area_ratio = white.area / max(1.0, float(box.area))
            if area_ratio > 3.2 or area_ratio < 0.20:
                continue
            # OCR-centre ownership dominates. Overlap and similar area are only
            # tie-breakers, so a large oval bubble can beat a narrow OCR rectangle.
            score = centre_hits * 12.0 + raw_overlap * 6.0 + overlap * 3.0 - abs(math.log(max(0.05, area_ratio)))
            candidates.append((score, white))
        if candidates:
            white = max(candidates, key=lambda item: item[0])[1]
            chosen = LocalBox(white.bbox, white.mask.copy())
        else:
            # No trustworthy contour was found. Keep the fallback close to the
            # original OCR ink rather than allowing a flood expansion to claim the
            # surrounding panel background.
            rx1, ry1, rx2, ry2 = raw_bbox
            pad_x = max(12, int((rx2 - rx1) * 0.42))
            pad_y = max(10, int((ry2 - ry1) * 0.24))
            bx1, by1, bx2, by2 = box.bbox
            x1, y1 = max(bx1, rx1 - pad_x), max(by1, ry1 - pad_y)
            x2, y2 = min(bx2, rx2 + pad_x), min(by2, ry2 + pad_y)
            if x2 - x1 >= 30 and y2 - y1 >= 30:
                mask = np.zeros_like(box.mask, dtype=np.uint8)
                mask[y1:y2, x1:x2] = 255
                chosen = LocalBox((x1, y1, x2, y2), mask)
        if any(_bbox_overlap_smaller(chosen.bbox, existing.bbox) > 0.82 for existing, _ in result):
            continue
        result.append((chosen, grouped))
    result.sort(key=lambda item: (item[0].bbox[1], -item[0].bbox[0]))
    return result


def ordered_regions(regions: Iterable[Region]) -> list[Region]:
    items = list(regions)
    if not items:
        return items
    vertical_votes = sum(item.vertical for item in items)
    if vertical_votes >= max(1, math.ceil(len(items) / 2)):
        return sorted(items, key=lambda item: (-(item.xyxy[0] + item.xyxy[2]) / 2, (item.xyxy[1] + item.xyxy[3]) / 2))
    return sorted(items, key=lambda item: ((item.xyxy[1] + item.xyxy[3]) / 2, (item.xyxy[0] + item.xyxy[2]) / 2))


def _clean_translation(text: str) -> str:
    return clean_model_text(text)


def _translation_quality_issues(text: str, source: str, max_words: int, allow_cjk: bool = False) -> list[str]:
    return quality_issues(
        text,
        source,
        max_words,
        allow_cjk=allow_cjk,
        target_language="English",
    )


def _needs_repair(text: str, source: str, max_words: int, allow_cjk: bool = False) -> bool:
    return bool(_translation_quality_issues(text, source, max_words, allow_cjk=allow_cjk))


def _fallback_join(regions: list[Region]) -> str:
    values = [_clean_translation(region.translation) for region in ordered_regions(regions)]
    values = [value for value in values if value]
    return " ".join(values)


def _call_translator(translator: Callable, source: str, max_words: int, draft: str, context: str) -> str:
    """Support both new and older regression-test translator callbacks."""
    try:
        return translator(source, max_words, draft, context)
    except TypeError:
        try:
            return translator(source, max_words, draft)
        except TypeError:
            return translator(source, max_words)


def _request_ollama_translation(
    source: str,
    *,
    url: str,
    model: str,
    max_words: int,
    context: str = "",
    draft: str = "",
    timeout: float = 120.0,
    target_language: str = "English",
    target_code: str = "ENG",
    hardware_mode: str = "auto",
    extra_models: str | list[str] | None = None,
    reviewer_model: str = "",
    consensus: bool = False,
    attempts: int = 3,
) -> str:
    outcome = localise_text(
        source,
        base_url=url,
        primary_model=model,
        max_words=max_words,
        target_language=target_language,
        target_code=target_code,
        context=context,
        draft=draft,
        extra_models=extra_models,
        reviewer_model=reviewer_model,
        consensus=consensus,
        attempts=attempts,
        timeout=timeout,
        hardware_mode=hardware_mode,
    )
    return outcome.text


@lru_cache(maxsize=512)
def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    discovered = discover_comic_font(path)
    if discovered:
        try:
            return ImageFont.truetype(discovered, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _split_long_word(draw: ImageDraw.ImageDraw, word: str, font: ImageFont.ImageFont, max_width: int, stroke: int) -> list[str]:
    if draw.textbbox((0, 0), word, font=font, stroke_width=stroke)[2] <= max_width:
        return [word]
    parts: list[str] = []
    current = ""
    for character in word:
        candidate = current + character
        if current and draw.textbbox((0, 0), candidate, font=font, stroke_width=stroke)[2] > max_width:
            parts.append(current)
            current = character
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts or [word]


def _wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int, stroke: int, *, split_long_words: bool = False) -> list[str]:
    paragraphs = text.replace("…", "… ").splitlines() or [text]
    lines: list[str] = []
    for paragraph in paragraphs:
        raw_words = paragraph.split()
        words: list[str] = []
        for word in raw_words:
            if split_long_words:
                words.extend(_split_long_word(draw, word, font, max_width, stroke))
            else:
                words.append(word)
        if not words:
            continue
        current = words[0]
        for word in words[1:]:
            candidate = current + " " + word
            box = draw.textbbox((0, 0), candidate, font=font, stroke_width=stroke)
            if box[2] - box[0] <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return lines or [""]


def _measure(draw: ImageDraw.ImageDraw, lines: list[str], font: ImageFont.ImageFont, stroke: int, spacing: int) -> tuple[int, int, int]:
    sample = draw.textbbox((0, 0), "Ag", font=font, stroke_width=stroke)
    line_height = max(1, sample[3] - sample[1])
    width = 0
    for line in lines:
        box = draw.textbbox((0, 0), line, font=font, stroke_width=stroke)
        width = max(width, box[2] - box[0])
    height = line_height * len(lines) + spacing * max(0, len(lines) - 1)
    return width, height, line_height


def fit_text(
    text: str,
    box: tuple[int, int, int, int],
    font_path: str,
    *,
    min_size: int = 11,
    max_size: int | None = None,
) -> tuple[ImageFont.ImageFont, list[str], int, int, int]:
    x1, y1, x2, y2 = box
    width, height = max(1, x2 - x1), max(1, y2 - y1)
    scratch = Image.new("L", (max(2, width), max(2, height)), 0)
    draw = ImageDraw.Draw(scratch)

    # Comic lettering should be readable without turning a short caption into a
    # giant headline. The cap scales with the physical box and is intentionally
    # lower than the upstream OCR-estimated maximum.
    geometric_cap = min(54, int(math.sqrt(width * height) * 0.16), int(height * 0.24), int(width * 0.24))
    if height < width * 0.58:
        geometric_cap = min(geometric_cap, max(min_size, int(height * 0.30)))
    elif height > width * 1.55:
        geometric_cap = min(geometric_cap, max(min_size, int(width * 0.25)))
    if max_size is not None:
        geometric_cap = min(geometric_cap, int(max_size))
    maximum = max(min_size, geometric_cap)

    best = None
    for size in range(maximum, min_size - 1, -1):
        font = _load_font(font_path, size)
        stroke = max(1, int(round(size / 24)))
        spacing = max(1, int(round(size * 0.12)))
        lines = _wrap(draw, text, font, width, stroke, split_long_words=False)
        measured_w, measured_h, line_height = _measure(draw, lines, font, stroke, spacing)
        if measured_w <= width and measured_h <= height:
            best = (font, lines, stroke, spacing, size, measured_w, measured_h, line_height)
            break
    if best is None:
        size = min_size
        font = _load_font(font_path, size)
        stroke = 1
        spacing = 1
        lines = _wrap(draw, text, font, width, stroke, split_long_words=True)
        measured_w, measured_h, line_height = _measure(draw, lines, font, stroke, spacing)
        best = (font, lines, stroke, spacing, size, measured_w, measured_h, line_height)
    font, lines, stroke, spacing, size, _, _, _ = best
    return font, lines, stroke, spacing, size


def _text_capacity(box: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = box
    area = max(1, (x2 - x1) * (y2 - y1))
    return max(2, min(48, int(area / 4800) + 3))


def _render_text_layer(
    text: str,
    box: tuple[int, int, int, int],
    font_path: str,
    *,
    min_size: int,
    max_size: int,
    stroke_width: int,
    angle: float = 0.0,
    fill: str | tuple[int, int, int] | tuple[int, int, int, int] = "#000000",
    stroke_fill: str | tuple[int, int, int] | tuple[int, int, int, int] = "#ffffff",
) -> tuple[Image.Image, tuple[int, int], int, int]:
    """Render fitted centred text on a transparent layer for safe compositing."""
    x1, y1, x2, y2 = box
    width, height = max(2, x2 - x1), max(2, y2 - y1)
    font, lines, _, spacing, used_size = fit_text(text, (0, 0, width, height), font_path, min_size=min_size, max_size=max_size)
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    measured_w, measured_h, line_height = _measure(draw, lines, font, stroke_width, spacing)
    y = max(0, (height - measured_h) // 2)
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font, stroke_width=stroke_width)
        line_w = bbox[2] - bbox[0]
        x = max(0, (width - line_w) // 2)
        draw_text_with_fallback(
            draw,
            (x, y),
            line,
            font=font,
            fill=fill,
            stroke_fill=stroke_fill,
            stroke_width=stroke_width,
        )
        y += line_height + spacing
    if abs(angle) >= 1.0:
        layer = layer.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=False, center=(width // 2, height // 2))
    return layer, (x1, y1), used_size, max(measured_w - width, measured_h - height, 0)


def _hex_colour(rgb: Sequence[int], fallback: str) -> str:
    try:
        r, g, b = [max(0, min(255, int(round(float(value))))) for value in list(rgb)[:3]]
    except (TypeError, ValueError):
        return fallback
    return f"#{r:02x}{g:02x}{b:02x}"


def _rendered_difference_mask(
    rendered_rgb: np.ndarray,
    clean_rgb: np.ndarray,
    allowed_mask: np.ndarray,
    *,
    threshold: int = 18,
    dilation: int = 1,
) -> np.ndarray:
    """Identify only pixels painted by the backend renderer.

    Replacing a complete speech-bubble rectangle erased coloured symbols, emoji and
    artwork that the backend had deliberately preserved.  The clean page differs
    from the raw render mainly where translated glyphs were drawn, so a constrained
    difference mask removes the old lettering without flattening the rest of the
    bubble.
    """
    delta = np.max(np.abs(rendered_rgb.astype(np.int16) - clean_rgb.astype(np.int16)), axis=2)
    mask = ((delta >= max(4, int(threshold))) & (allowed_mask > 0)).astype(np.uint8) * 255
    if dilation > 0 and np.any(mask):
        kernel = np.ones((dilation * 2 + 1, dilation * 2 + 1), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)
        mask[allowed_mask <= 0] = 0
    return mask


def _sample_backend_text_style(
    rendered_rgb: np.ndarray,
    clean_rgb: np.ndarray,
    allowed_mask: np.ndarray,
) -> tuple[str, str, int]:
    """Estimate the visible backend lettering colours for a manual FIX render."""
    mask = _rendered_difference_mask(rendered_rgb, clean_rgb, allowed_mask, threshold=14, dilation=0)
    pixels = rendered_rgb[mask > 0]
    if pixels.shape[0] < 12:
        return "#000000", "#ffffff", 0
    # Quantise antialiasing shades before ranking the visible paint colours.
    quantised = np.clip((pixels.astype(np.int16) // 24) * 24 + 12, 0, 255).astype(np.uint8)
    colours, counts = np.unique(quantised.reshape(-1, 3), axis=0, return_counts=True)
    order = np.argsort(counts)[::-1]
    primary = colours[order[0]]
    fill = _hex_colour(primary, "#000000")
    stroke = "#ffffff"
    stroke_width = 0
    for index in order[1:6]:
        candidate = colours[index]
        distance = float(np.linalg.norm(candidate.astype(np.float32) - primary.astype(np.float32)))
        if counts[index] >= max(4, int(counts[order[0]] * 0.08)) and distance >= 70:
            stroke = _hex_colour(candidate, "#ffffff")
            stroke_width = 1
            break
    return fill, stroke, stroke_width


def repair_boxed_layout(
    *,
    original_path: Path,
    backend_output_path: Path,
    inpainted_path: Path,
    metadata_path: Path,
    destination: Path,
    settings: dict,
    context: str = "",
    translator: Callable | None = None,
) -> RepairResult:
    warnings: list[str] = []
    target_code = str(settings.get("target_language_code", "ENG")).upper()
    target_language = str(settings.get("target_language_name", "English") or "English")
    allow_cjk = target_code in {"JPN", "KOR", "CHS", "CHT"}
    if not all(path.exists() for path in (original_path, backend_output_path, inpainted_path, metadata_path)):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(backend_output_path.read_bytes())
        return RepairResult(destination, 0, 0, ["Box-aware repair metadata was unavailable; kept backend output."], None, 0)

    original = np.array(Image.open(original_path).convert("RGB"))
    output = np.array(Image.open(backend_output_path).convert("RGB"))
    inpainted = np.array(Image.open(inpainted_path).convert("RGB"))
    if output.shape != original.shape:
        output = cv2.resize(output, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    if inpainted.shape != original.shape:
        inpainted = cv2.resize(inpainted, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_LANCZOS4)

    regions = load_metadata(metadata_path)
    iterable = hybrid_box_groups(original, regions)
    if not iterable:
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(output).save(destination, "PNG")
        return RepairResult(destination, 0, 0, ["No enclosed white text boxes required repair."], None, 0)

    canvas = Image.fromarray(output).convert("RGBA")
    font_path = discover_comic_font(str(settings.get("font_path", "")))
    image_scale = max(0.65, min(2.0, original.shape[0] / 1920.0))
    min_font = max(10, int(round(int(settings.get("box_repair_min_font", 14)) * image_scale)))
    repaired = 0
    skipped = 0
    min_used: int | None = None
    max_overflow = 0
    report_groups: list[dict] = []
    occupied: list[tuple[int, int, int, int]] = []

    # Localise the whole page in one model request before rendering. This keeps
    # the complete scene context and avoids the very slow v2.1 behaviour of one
    # LLM request (sometimes several) for every individual speech bubble.
    reading_iterable = list(iterable)
    group_id_by_box: dict[int, str] = {}
    batch_specs: list[PageGroup] = []
    for group_index, (candidate_box, candidate_regions) in enumerate(reading_iterable, 1):
        ordered_candidate = ordered_regions(candidate_regions)
        candidate_source = "".join(region.source for region in ordered_candidate).strip()
        if len(re.sub(r"\s+", "", candidate_source)) < 2:
            continue
        cx1, cy1, cx2, cy2 = candidate_box.bbox
        candidate_padding = max(8, int(min(cx2 - cx1, cy2 - cy1) * 0.09))
        candidate_text_box = (
            cx1 + candidate_padding,
            cy1 + candidate_padding,
            cx2 - candidate_padding,
            cy2 - candidate_padding,
        )
        if candidate_text_box[2] - candidate_text_box[0] < max(40, min_font * 3) or candidate_text_box[3] - candidate_text_box[1] < max(40, int(min_font * 2.8)):
            continue
        identifier = str(group_index)
        group_id_by_box[id(candidate_box)] = identifier
        physical_width = max(1, candidate_text_box[2] - candidate_text_box[0])
        # Approximate the longest word that can fit at the minimum readable font.
        # The page editor can then choose "remote hills" instead of breaking a
        # word such as "countryside" in a narrow vertical caption.
        max_word_chars = max(4, min(18, int(physical_width / max(5.5, min_font * 0.52))))
        batch_specs.append(PageGroup(
            id=identifier,
            source=candidate_source,
            draft=_fallback_join(ordered_candidate),
            max_words=_text_capacity(candidate_text_box),
            max_word_chars=max_word_chars,
            role=_region_style(candidate_box, ordered_candidate),
        ))

    batch_translations: dict[str, str] = {}
    batch_models: dict[str, str] = {}
    batch_elapsed_ms = 0
    if (
        translator is None
        and batch_specs
        and bool(settings.get("box_repair_retranslate", True))
        and bool(settings.get("page_batch_localisation", True))
    ):
        try:
            page_outcome = localise_page_groups(
                batch_specs,
                base_url=str(settings.get("ollama_url", "http://127.0.0.1:11434")),
                primary_model=str(settings.get("localisation_model") or settings.get("ollama_model", "qwen3:8b")),
                target_language=target_language,
                target_code=target_code,
                context=context,
                extra_models=settings.get("translation_candidate_models", ""),
                attempts=min(2, int(settings.get("localisation_attempts", 2) or 2)),
                consensus=bool(settings.get("translation_consensus", False)),
                timeout=float(settings.get("localisation_timeout", settings.get("page_review_timeout", 180)) or 180),
                hardware_mode=str(settings.get("hardware_mode", "auto")),
            )
            batch_translations = page_outcome.translations
            batch_models = page_outcome.model_by_group
            batch_elapsed_ms = page_outcome.elapsed_ms
            warnings.extend(page_outcome.warnings)
        except Exception as exc:
            warnings.append(f"Page-level localisation edit failed: {exc}")

    # Prefer larger boxes first when two conservative detectors produce an
    # accidental duplicate. The accepted box is then protected from overdraw.
    iterable = sorted(iterable, key=lambda item: item[0].area, reverse=True)
    for local_box, group in iterable:
        ordered = ordered_regions(group)
        source = "".join(region.source for region in ordered).strip()
        if len(re.sub(r"\s+", "", source)) < 2:
            skipped += 1
            continue
        x1, y1, x2, y2 = local_box.bbox
        if any(_bbox_overlap_smaller(local_box.bbox, previous) > 0.58 for previous in occupied):
            skipped += 1
            warnings.append(f"Skipped duplicate overlapping text area at {local_box.bbox}.")
            continue
        padding = max(8, int(min(x2 - x1, y2 - y1) * 0.09))
        text_box = (x1 + padding, y1 + padding, x2 - padding, y2 - padding)
        if text_box[2] - text_box[0] < max(40, min_font * 3) or text_box[3] - text_box[1] < max(40, int(min_font * 2.8)):
            skipped += 1
            continue

        max_words = _text_capacity(text_box)
        draft = _fallback_join(ordered)
        group_identifier = group_id_by_box.get(id(local_box), "")
        text = batch_translations.get(group_identifier, draft)
        should_group_translate = (
            bool(settings.get("box_repair_force_retranslate", False))
            or len(ordered) > 1
            or _needs_repair(text, source, max_words, allow_cjk=allow_cjk)
        )
        # Tests and the manual FIX path may supply an explicit translator callback.
        # Normal automatic translation no longer performs a hidden network/model
        # request for every box; a per-box fallback is opt-in and reserved for a
        # failed page batch.
        if should_group_translate and group_identifier not in batch_translations:
            try:
                if translator is not None:
                    candidate = _clean_translation(_call_translator(translator, source, max_words, draft, context))
                elif bool(settings.get("box_repair_per_box_fallback", False)) and bool(settings.get("box_repair_retranslate", True)):
                    candidate = _request_ollama_translation(
                        source,
                        url=str(settings.get("ollama_url", "http://127.0.0.1:11434")),
                        model=str(settings.get("localisation_model") or settings.get("ollama_model", "qwen3:8b")),
                        max_words=max_words,
                        context=context,
                        draft=draft,
                        target_language=target_language,
                        target_code=target_code,
                        hardware_mode=str(settings.get("hardware_mode", "auto")),
                        extra_models=settings.get("translation_candidate_models", ""),
                        reviewer_model=str(settings.get("localisation_reviewer_model", "") or ""),
                        consensus=False,
                        attempts=1,
                        timeout=float(settings.get("localisation_timeout", settings.get("page_review_timeout", 180)) or 180),
                    )
                else:
                    candidate = ""
                if candidate:
                    text = candidate
            except Exception as exc:
                warnings.append(f"Box localisation edit failed at {local_box.bbox}: {exc}")
        if not text:
            skipped += 1
            continue

        source_fonts = sorted(max(8, region.font_size) for region in ordered)
        median_source_font = source_fonts[len(source_fonts) // 2] if source_fonts else 28
        bbox_area = max(1, (x2 - x1) * (y2 - y1))
        mask_fill = float(np.count_nonzero(local_box.mask)) / float(bbox_area)
        if bool(settings.get("source_style_matching", True)):
            source_style = analyse_source_style(
                original,
                bbox=local_box.bbox,
                mask_fill=mask_fill,
                source_font_sizes=source_fonts,
                angles=[region.angle for region in ordered],
                configured_font=str(settings.get("font_path", "")),
                ink_boxes=[region.xyxy for region in ordered],
            )
        else:
            from .source_style import SourceStyle
            legacy_kind = _region_style(local_box, ordered)
            source_style = SourceStyle(
                kind=legacy_kind,
                font_path=_source_style_font(str(settings.get("font_path", "")), style=legacy_kind),
                source_font_size=median_source_font,
            )
        font_cap = max(min_font + 2, min(int(52 * image_scale), int(median_source_font * (1.24 if source_style.kind == "emphasis" else 1.18))))
        font, lines, stroke, spacing, used_size = fit_text(text, text_box, source_style.font_path or font_path, min_size=min_font, max_size=font_cap)
        probe = ImageDraw.Draw(canvas)
        measured_w, measured_h, line_height = _measure(probe, lines, font, 0, spacing)

        # If the wording only fits at the readability floor, ask the editor for a
        # shorter natural line rather than silently producing microscopic text.
        if (
            used_size <= min_font + 1
            and len(text.split()) > 5
            and bool(settings.get("box_repair_retranslate", True))
            and (translator is not None or bool(settings.get("box_repair_per_box_fallback", False)))
        ):
            tighter_budget = max(3, min(max_words - 1, int(max_words * 0.72)))
            try:
                if translator is not None:
                    shorter = _clean_translation(_call_translator(translator, source, tighter_budget, text, context))
                else:
                    shorter = _request_ollama_translation(
                        source,
                        url=str(settings.get("ollama_url", "http://127.0.0.1:11434")),
                        model=str(settings.get("localisation_model") or settings.get("ollama_model", "qwen3:8b")),
                        max_words=tighter_budget,
                        context=context,
                        draft=text,
                        target_language=target_language,
                        target_code=target_code,
                        hardware_mode=str(settings.get("hardware_mode", "auto")),
                        extra_models=settings.get("translation_candidate_models", ""),
                        reviewer_model=str(settings.get("localisation_reviewer_model", "") or ""),
                        consensus=False,
                        attempts=1,
                        timeout=float(settings.get("localisation_timeout", settings.get("page_review_timeout", 180)) or 180),
                    )
                if shorter and len(shorter) <= len(text) * 1.15:
                    short_fit = fit_text(shorter, text_box, font_path, min_size=min_font, max_size=font_cap)
                    short_font, short_lines, _, short_spacing, short_size = short_fit
                    if short_size > used_size or len(shorter) < len(text):
                        text = shorter
                        font, lines, spacing, used_size = short_font, short_lines, short_spacing, short_size
                        measured_w, measured_h, line_height = _measure(probe, lines, font, 0, spacing)
            except Exception as exc:
                warnings.append(f"Could not shorten crowded text at {local_box.bbox}: {exc}")

        # Restore only the physical bubble interior, then letter through the same
        # polygon-aware renderer used by the correction editor.  This removes the
        # old mismatch where normalisation fitted to a rectangle but FIX/editor
        # later interpreted a different irregular boundary.
        restore_mask = _rendered_difference_mask(output, inpainted, local_box.mask, threshold=16, dilation=1)
        restored = np.array(canvas.convert("RGB"))
        restored[restore_mask > 0] = inpainted[restore_mask > 0]
        canvas = Image.fromarray(restored).convert("RGBA")
        style_kind = source_style.kind
        preserve_backend_style = bool(settings.get("fix_preserve_backend_style", True))
        style_font = (font_path if preserve_backend_style and font_path else source_style.font_path) or _source_style_font(
            str(settings.get("font_path", "")), style=style_kind
        )
        backend_fill, backend_stroke, sampled_stroke = _sample_backend_text_style(output, inpainted, local_box.mask)
        stroke_width = max(source_style.stroke_width, sampled_stroke) if preserve_backend_style else source_style.stroke_width
        boundary_points = _mask_boundary_points(local_box.mask[y1:y2, x1:x2], local_box.bbox)
        from .models import TextBox
        from .imaging import render_text_boxes_with_metrics
        render_box = TextBox(
            x=x1, y=y1, width=max(1, x2 - x1), height=max(1, y2 - y1),
            text=text, font_size=font_cap, fill=backend_fill if preserve_backend_style else "#000000",
            stroke=backend_stroke if preserve_backend_style else "#ffffff",
            stroke_width=stroke_width, align="center", font_path=style_font, source_text=source,
            draft_text=draft, auto_fit=True, detected_box=_group_raw_bbox(ordered),
            boundary_points=boundary_points, boundary_mode="auto" if boundary_points else "rectangle",
            rotation=source_style.rotation, box_kind=style_kind,
        )
        stream = __import__("io").BytesIO()
        canvas.convert("RGB").save(stream, "PNG")
        rendered_bytes, render_metrics = render_text_boxes_with_metrics(stream.getvalue(), [render_box])
        canvas = Image.open(__import__("io").BytesIO(rendered_bytes)).convert("RGBA")
        metric = render_metrics[0] if render_metrics else None
        used_size = int(metric.used_font_size) if metric else used_size
        overflow = int(metric.overflow) if metric else 0
        actual_box = text_box
        max_overflow = max(max_overflow, overflow)
        min_used = used_size if min_used is None else min(min_used, used_size)
        occupied.append(local_box.bbox)
        report_groups.append({
            "bbox": list(local_box.bbox),
            "safe_bbox": list(text_box),
            "text_bbox": list(actual_box),
            "boundary_points": boundary_points,
            "source": source,
            "draft": draft,
            "translation": text,
            "localisation_model": batch_models.get(group_identifier, "callback" if translator is not None else "backend draft"),
            "page_batch_elapsed_ms": batch_elapsed_ms,
            "font_size": used_size,
            "font_path": style_font,
            "font_style": style_kind,
            "align": "center",
            "fill": render_box.fill,
            "stroke": render_box.stroke,
            "stroke_width": render_box.stroke_width,
            "overflow": overflow,
            "angle": source_style.rotation,
            "style_confidence": source_style.confidence,
            "source_ink_ratio": source_style.ink_ratio,
        })
        repaired += 1

    # Repair risky unboxed signs/captions that the upstream renderer commonly
    # leaves untranslated or scales beyond their painted area. Ordinary sound
    # effects and decorative lettering remain untouched.
    assigned_ids = {id(region) for _, group in iterable for region in group}
    sign_pattern = re.compile(r"(?:立ち入り禁止|立入禁止|私有地|進入禁止|関係者以外|警告|注意|禁止)")
    for region in regions:
        if id(region) in assigned_ids:
            continue
        source = region.source.strip()
        draft = _clean_translation(region.translation)
        is_sign = bool(sign_pattern.search(source))
        risky = is_sign or (_needs_repair(draft, source, _text_capacity(region.xyxy), allow_cjk=allow_cjk) and abs(region.angle) >= 3.0)
        if not risky or len(re.sub(r"\s+", "", source)) < 2:
            continue
        x1, y1, x2, y2 = region.xyxy
        pad_x = max(8, int((x2 - x1) * 0.14))
        pad_y = max(8, int((y2 - y1) * 0.16))
        box = (
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(original.shape[1], x2 + pad_x),
            min(original.shape[0], y2 + pad_y),
        )
        # Trim the expanded sign rectangle away from already repaired white
        # boxes rather than painting over their borders or lettering.
        bx1, by1, bx2, by2 = box
        for px1, py1, px2, py2 in occupied:
            ix1, iy1 = max(bx1, px1), max(by1, py1)
            ix2, iy2 = min(bx2, px2), min(by2, py2)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            if (by1 + by2) / 2 >= (py1 + py2) / 2:
                by1 = max(by1, py2 + 3)
            else:
                by2 = min(by2, py1 - 3)
        box = (bx1, by1, bx2, by2)
        if box[2] - box[0] < 60 or box[3] - box[1] < 40:
            continue
        if any(_bbox_overlap_smaller(box, previous) > 0.55 for previous in occupied):
            continue
        max_words = max(3, _text_capacity(box))
        text = draft
        fixed_english_sign = False
        if target_code == "ENG" and "私有地" in source and ("立ち入り禁止" in source or "立入禁止" in source):
            text = "PRIVATE PROPERTY\nNO TRESPASSING"
            fixed_english_sign = True
        try:
            if not fixed_english_sign and translator is not None:
                text = _clean_translation(_call_translator(translator, source, max_words, draft, context))
            elif not fixed_english_sign and bool(settings.get("box_repair_retranslate", True)):
                text = _request_ollama_translation(
                    source,
                    url=str(settings.get("ollama_url", "http://127.0.0.1:11434")),
                    model=str(settings.get("localisation_model") or settings.get("ollama_model", "qwen3:8b")),
                    max_words=max_words,
                    context=context,
                    draft=draft,
                    target_language=target_language,
                    target_code=target_code,
                    hardware_mode=str(settings.get("hardware_mode", "auto")),
                    extra_models=settings.get("translation_candidate_models", ""),
                    reviewer_model=str(settings.get("localisation_reviewer_model", "") or ""),
                    consensus=bool(settings.get("translation_consensus", False)),
                    attempts=int(settings.get("localisation_attempts", 3) or 3),
                    timeout=float(settings.get("localisation_timeout", settings.get("page_review_timeout", 180)) or 180),
                )
        except Exception as exc:
            warnings.append(f"Unboxed sign localisation failed at {box}: {exc}")
        if not text or (_CJK_RE.search(text) and not allow_cjk):
            continue
        if bool(settings.get("source_style_matching", True)):
            sign_style = analyse_source_style(
                original,
                bbox=box,
                mask_fill=0.0,
                source_font_sizes=[region.font_size],
                angles=[region.angle],
                configured_font=str(settings.get("font_path", "")),
                unboxed=True,
                ink_boxes=[region.xyxy],
            )
        else:
            from .source_style import SourceStyle
            sign_style = SourceStyle(
                kind="sign",
                font_path=_source_style_font(str(settings.get("font_path", "")), style="sign"),
                stroke_width=1,
                rotation=region.angle,
                source_font_size=region.font_size,
            )
        if sign_style.uppercase and target_code == "ENG" and len(text) <= 72:
            text = text.upper()
        restored = np.array(canvas.convert("RGB"))
        bx1, by1, bx2, by2 = box
        sign_allowed = np.zeros(output.shape[:2], dtype=np.uint8)
        sign_allowed[by1:by2, bx1:bx2] = 255
        sign_restore = _rendered_difference_mask(output, inpainted, sign_allowed, threshold=16, dilation=1)
        restored[sign_restore > 0] = inpainted[sign_restore > 0]
        canvas = Image.fromarray(restored).convert("RGBA")
        sign_fill, sign_stroke, sign_sampled_stroke = _sample_backend_text_style(output, inpainted, sign_allowed)
        sign_font = (font_path if bool(settings.get("fix_preserve_backend_style", True)) and font_path else sign_style.font_path) or font_path
        sign_stroke_width = max(sign_style.stroke_width, sign_sampled_stroke)
        layer, position, used_size, overflow = _render_text_layer(
            text,
            box,
            sign_font,
            min_size=max(10, min_font - 2),
            max_size=max(min_font + 2, min(int(30 * image_scale), max(int(region.font_size * 0.78), min_font + 4))),
            stroke_width=sign_stroke_width,
            angle=sign_style.rotation,
            fill=sign_fill,
            stroke_fill=sign_stroke,
        )
        canvas.alpha_composite(layer, position)
        alpha_bbox = layer.getchannel("A").getbbox()
        if alpha_bbox:
            text_actual_box = [
                position[0] + alpha_bbox[0],
                position[1] + alpha_bbox[1],
                position[0] + alpha_bbox[2],
                position[1] + alpha_bbox[3],
            ]
        else:
            text_actual_box = list(box)
        min_used = used_size if min_used is None else min(min_used, used_size)
        max_overflow = max(max_overflow, overflow)
        occupied.append(box)
        report_groups.append({
            "bbox": list(box),
            "text_bbox": text_actual_box,
            "source": source,
            "draft": draft,
            "translation": text,
            "localisation_model": batch_models.get(group_identifier, "callback" if translator is not None else "backend draft"),
            "page_batch_elapsed_ms": batch_elapsed_ms,
            "font_size": used_size,
            "font_path": sign_font,
            "font_style": sign_style.kind,
            "align": "center",
            "fill": sign_fill,
            "stroke": sign_stroke,
            "stroke_width": sign_stroke_width,
            "overflow": overflow,
            "angle": sign_style.rotation,
            "style_confidence": sign_style.confidence,
            "source_ink_ratio": sign_style.ink_ratio,
            "unboxed": True,
        })
        repaired += 1

    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(destination, "PNG", quality=100)
    return RepairResult(destination, repaired, skipped, warnings, min_used, max_overflow, report_groups)

