from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


@dataclass(slots=True)
class SourceStyle:
    kind: str = "dialogue"
    font_path: str = ""
    stroke_width: int = 0
    rotation: float = 0.0
    uppercase: bool = False
    confidence: float = 0.5
    ink_ratio: float = 0.0
    source_font_size: int = 24


def _existing(candidates: Iterable[Path]) -> str:
    for candidate in candidates:
        try:
            if candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    return ""


def _font_siblings(configured: str, style: str) -> list[Path]:
    if not configured:
        return []
    source = Path(configured)
    candidates = [source]
    parent = source.parent
    stem = source.stem
    suffix = source.suffix or ".ttf"
    if style in {"emphasis", "sign"}:
        variants = [
            stem + " Bold", stem + "-Bold", stem + "_Bold", stem + "bd", stem + "-bd",
            re.sub(r"(?i)(regular|roman)$", "Bold", stem),
        ]
    elif style == "whisper":
        variants = [stem + " Italic", stem + "-Italic", stem + "_Italic", stem + "i"]
    else:
        variants = []
    for variant in variants:
        candidates.extend(parent / (variant + ext) for ext in {suffix, ".ttf", ".otf"})
    return candidates


def font_for_style(configured: str, style: str) -> str:
    windir = Path(os.environ.get("WINDIR", r"C:\Windows"))
    fonts = windir / "Fonts"
    candidates: list[Path] = []
    candidates.extend(_font_siblings(configured, style))
    if style == "narration":
        candidates.extend([
            fonts / "arialn.ttf", fonts / "arial.ttf", fonts / "segoeui.ttf",
            Path("/usr/share/fonts/truetype/liberation2/LiberationSansNarrow-Regular.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf"),
        ])
    elif style in {"emphasis", "sign"}:
        candidates.extend([
            fonts / "impact.ttf", fonts / "ariblk.ttf", fonts / "arialbd.ttf",
            fonts / "comicbd.ttf", fonts / "animeace2_bld.ttf", fonts / "animeace2bb_bld.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf"),
            Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"),
        ])
    elif style == "whisper":
        candidates.extend([
            fonts / "segoepr.ttf", fonts / "comic.ttf", fonts / "animeace2_reg.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
        ])
    else:
        if configured:
            candidates.append(Path(configured))
        candidates.extend([
            fonts / "animeace2_reg.ttf", fonts / "animeace2bb_reg.ttf",
            fonts / "ccwildwordsroman.ttf", fonts / "comic.ttf", fonts / "comicbd.ttf",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        ])
    return _existing(candidates)


def _crop_metrics(image_rgb: np.ndarray, bbox: Sequence[int]) -> tuple[float, float]:
    if image_rgb.ndim != 3 or len(bbox) != 4:
        return 0.0, 0.0
    height, width = image_rgb.shape[:2]
    x1, y1, x2, y2 = [int(value) for value in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.0, 0.0
    gray = cv2.cvtColor(image_rgb[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY)
    dark = (gray < 128).astype(np.uint8)
    ink_ratio = float(np.count_nonzero(dark)) / float(max(1, dark.size))
    if not np.any(dark):
        return ink_ratio, 0.0
    distance = cv2.distanceTransform(dark, cv2.DIST_L2, 3)
    stroke_samples = distance[distance > 0]
    stroke = float(np.percentile(stroke_samples, 75) * 2.0) if stroke_samples.size else 0.0
    return ink_ratio, stroke


def analyse_source_style(
    image_rgb: np.ndarray,
    *,
    bbox: Sequence[int],
    mask_fill: float,
    source_font_sizes: Sequence[int] | None = None,
    angles: Sequence[float] | None = None,
    configured_font: str = "",
    unboxed: bool = False,
    ink_boxes: Sequence[Sequence[int]] | None = None,
) -> SourceStyle:
    sizes = sorted(max(1, int(value)) for value in (source_font_sizes or [24]))
    median_size = sizes[len(sizes) // 2]
    angle_values = [float(value) for value in (angles or [0.0])]
    rotation = float(np.median(angle_values)) if angle_values else 0.0
    metric_boxes = [item for item in (ink_boxes or []) if len(item) == 4]
    if metric_boxes:
        metrics = [_crop_metrics(image_rgb, item) for item in metric_boxes]
        weights = [max(1, (int(item[2]) - int(item[0])) * (int(item[3]) - int(item[1]))) for item in metric_boxes]
        total_weight = float(sum(weights))
        ink_ratio = sum(metric[0] * weight for metric, weight in zip(metrics, weights)) / total_weight
        nonzero_strokes = [metric[1] for metric in metrics if metric[1] > 0]
        stroke = float(np.median(nonzero_strokes)) if nonzero_strokes else 0.0
    else:
        ink_ratio, stroke = _crop_metrics(image_rgb, bbox)
    x1, y1, x2, y2 = [int(value) for value in bbox]
    width, height = max(1, x2 - x1), max(1, y2 - y1)
    relative_size = median_size / float(max(1, min(width, height)))

    if unboxed or abs(rotation) >= 3.0:
        kind = "sign"
        confidence = 0.90
    elif mask_fill >= 0.86:
        kind = "narration"
        confidence = min(0.96, 0.62 + (mask_fill - 0.86) * 2.0)
    elif (
        median_size >= 40
        or relative_size >= 0.32
        or stroke >= 7.2
        or (median_size >= 30 and ink_ratio >= 0.30 and stroke >= 4.6)
    ):
        # Dense Japanese glyphs are normal, so ink density alone must never turn
        # ordinary dialogue into bold/emphasis lettering. Size and stroke weight
        # need to agree before selecting a heavy face.
        kind = "emphasis"
        confidence = 0.78
    elif median_size <= 19 and ink_ratio <= 0.105 and stroke <= 3.2:
        kind = "whisper"
        confidence = 0.68
    else:
        kind = "dialogue"
        confidence = 0.72

    selected = font_for_style(configured_font, kind)
    stroke_width = 1 if kind in {"emphasis", "sign"} else 0
    uppercase = kind == "sign"
    return SourceStyle(
        kind=kind,
        font_path=selected,
        stroke_width=stroke_width,
        rotation=rotation if abs(rotation) <= 25 else 0.0,
        uppercase=uppercase,
        confidence=confidence,
        ink_ratio=ink_ratio,
        source_font_size=median_size,
    )
