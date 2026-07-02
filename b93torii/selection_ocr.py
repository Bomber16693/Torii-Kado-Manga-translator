from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from PIL import Image

from .layout_repair import load_metadata, ordered_regions
from .settings import find_backend
from .translator import TranslationError, TranslationProcess
from .windows_process import console_python_executable, hidden_subprocess_kwargs

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


@dataclass(slots=True)
class SelectionRecognition:
    source_text: str
    cleaned_page_bytes: bytes
    method: str
    region_count: int = 0


class SelectionOCRError(RuntimeError):
    pass


def _decode(data: bytes, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), flags)
    if image is None:
        raise SelectionOCRError("The selected page image could not be read.")
    return image


def _encode_png(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise SelectionOCRError("The selected page image could not be encoded.")
    return encoded.tobytes()


def _clamp_rectangle(rectangle: Sequence[int], width: int, height: int) -> tuple[int, int, int, int]:
    if len(rectangle) != 4:
        raise SelectionOCRError("The selected text boundary is invalid.")
    try:
        x1, y1, x2, y2 = [int(round(float(value))) for value in rectangle]
    except (TypeError, ValueError) as exc:
        raise SelectionOCRError("The selected text boundary is invalid.") from exc
    x1, x2 = sorted((max(0, min(width, x1)), max(0, min(width, x2))))
    y1, y2 = sorted((max(0, min(height, y1)), max(0, min(height, y2))))
    if x2 - x1 < 5 or y2 - y1 < 5:
        raise SelectionOCRError("Draw a slightly larger rectangle around the source lettering.")
    return x1, y1, x2, y2


def _padded_rectangle(
    rectangle: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = rectangle
    box_width, box_height = x2 - x1, y2 - y1
    pad_x = max(18, min(96, int(round(box_width * 0.28))))
    pad_y = max(18, min(96, int(round(box_height * 0.12))))
    return max(0, x1 - pad_x), max(0, y1 - pad_y), min(width, x2 + pad_x), min(height, y2 + pad_y)


def _source_from_metadata(path: Path) -> tuple[str, int]:
    if not path.exists():
        return "", 0
    try:
        regions = [region for region in load_metadata(path) if region.source.strip()]
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return "", 0
    source = "".join(region.source.strip() for region in ordered_regions(regions)).strip()
    return source, len(regions)


def _selection_settings(settings: dict[str, Any], crop_size: tuple[int, int]) -> dict[str, Any]:
    """Create a sensitive one-off OCR profile for a user-drawn source region."""

    values = dict(settings)
    width, height = crop_size
    values.update(
        {
            "bubbles_only": False,
            "ocr_min_text_length": 0,
            "ocr_ignore_bubble": 0,
            "ocr_probability_threshold": 0.0,
            "det_auto_rotate": True,
            "det_gamma_correct": True,
            "text_threshold": min(0.35, float(settings.get("text_threshold", 0.35))),
            "box_threshold": min(0.48, float(settings.get("box_threshold", 0.48))),
            "unclip_ratio": max(2.0, float(settings.get("unclip_ratio", 2.0))),
            "detection_size": max(768, min(1536, int(settings.get("detection_size", 1536)))),
            "inpainting_size": max(768, min(1536, int(settings.get("inpainting_size", 1536)))),
            "colorizer": "none",
            "revert_upscaling": True,
        }
    )
    # Small lettering benefits from a temporary 2x recognition pass. The backend
    # returns the clean crop to its original dimensions before it is composited.
    values["upscale_ratio"] = 2 if min(width, height) < 360 else 1
    return values


def _run_backend_crop(
    crop_bytes: bytes,
    settings: dict[str, Any],
    work_root: Path,
    *,
    process_factory: Callable[[], TranslationProcess] = TranslationProcess,
) -> tuple[str, bytes, int]:
    input_dir = work_root / "input"
    output_dir = work_root / "output"
    work_dir = work_root / "work"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    (input_dir / "page-00001.png").write_bytes(crop_bytes)
    with Image.open(io.BytesIO(crop_bytes)) as image:
        crop_size = image.size
    process = process_factory()
    process.run(
        input_dir=input_dir,
        output_dir=output_dir,
        work_dir=work_dir,
        settings=_selection_settings(settings, crop_size),
        target_lang="ENG",
        clean_only=True,
        prompt="",
        context="",
    )
    source, region_count = _source_from_metadata(work_dir / "regions.json")
    clean_path: Path | None = work_dir / "inpainted.png"
    if not clean_path.exists():
        candidate = output_dir / "page-00001.png"
        clean_path = candidate if candidate.exists() else None
    cleaned = clean_path.read_bytes() if clean_path is not None and clean_path.exists() else b""
    return source, cleaned, region_count


def _run_manga_ocr(crop_path: Path, settings: dict[str, Any]) -> str:
    """Read a user-selected crop as one Japanese passage without a detector.

    This is a fallback for lettering missed by page-level detection. It runs in a
    child process so model imports and CUDA allocations cannot destabilise Qt.
    """

    backend = find_backend(settings)
    if not backend:
        return ""
    code = (
        "import json,sys; "
        f"sys.path.insert(0, {str(backend)!r}); "
        "from PIL import Image; "
        "from manga_ocr import MangaOcr; "
        "m=MangaOcr(); "
        "text=m(Image.open(sys.argv[1]).convert('RGB')); "
        "print(json.dumps({'text': text}, ensure_ascii=False))"
    )
    env = os.environ.copy()
    mode = str(settings.get("hardware_mode", "auto") or "auto").casefold()
    if mode == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    try:
        result = subprocess.run(
            [console_python_executable(), "-c", code, str(crop_path)],
            cwd=backend,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(90, min(420, int(settings.get("localisation_timeout", 240)))),
            **hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""
    if result.returncode != 0:
        return ""
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    for line in reversed(lines):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        text = str(payload.get("text", "")).strip() if isinstance(payload, dict) else ""
        if text:
            return text
    return ""


def _text_like_mask(crop: np.ndarray) -> np.ndarray:
    """Build a conservative mask for lettering inside a user-drawn crop.

    The selection itself supplies the semantic constraint. Border-touching and
    very large components are discarded so nearby character artwork is less likely
    to be removed when the page-level backend did not produce a clean crop.
    """

    if crop.ndim == 2:
        gray = crop
    else:
        bgr = crop[:, :, :3]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    minimum = min(height, width)
    kernel = max(7, min(31, (minimum // 5) | 1))
    background = cv2.medianBlur(gray, kernel)
    difference = cv2.absdiff(gray, background)
    threshold = max(16, int(np.percentile(difference, 68)))
    mask = np.where(difference >= threshold, 255, 0).astype(np.uint8)

    # Reinforce very dark/bright strokes relative to their neighbourhood. This
    # captures both black Japanese glyphs and white outlines on dark panels.
    local_delta = gray.astype(np.int16) - background.astype(np.int16)
    mask[(local_delta <= -24) | (local_delta >= 24)] = 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    kept = np.zeros_like(mask)
    crop_area = max(1, height * width)
    margin = max(1, min(5, minimum // 30))
    for label in range(1, count):
        x, y, component_width, component_height, area = [int(value) for value in stats[label]]
        if area < 3 or area > crop_area * 0.12:
            continue
        touches_edge = (
            x <= margin
            or y <= margin
            or x + component_width >= width - margin
            or y + component_height >= height - margin
        )
        if touches_edge and area > crop_area * 0.0025:
            continue
        if component_width > width * 0.88 or component_height > height * 0.72:
            continue
        kept[labels == label] = 255

    if np.count_nonzero(kept) < max(12, crop_area * 0.001):
        # A tightly drawn box may cut into the first/last glyph. Keep the original
        # high-frequency mask but still clear a narrow border to protect artwork.
        kept = mask
        border = max(1, min(4, minimum // 40))
        kept[:border, :] = 0
        kept[-border:, :] = 0
        kept[:, :border] = 0
        kept[:, -border:] = 0

    dilation = max(1, min(4, int(round(minimum / 80))))
    kept = cv2.dilate(kept, np.ones((dilation * 2 + 1, dilation * 2 + 1), np.uint8), iterations=1)
    return kept



def _meaningfully_changed(original_bytes: bytes, candidate_bytes: bytes) -> bool:
    if not candidate_bytes:
        return False
    try:
        original = _decode(original_bytes)
        candidate = _decode(candidate_bytes)
    except SelectionOCRError:
        return False
    if candidate.shape[:2] != original.shape[:2]:
        candidate = cv2.resize(candidate, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    if original.ndim == 2:
        original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    if candidate.ndim == 2:
        candidate = cv2.cvtColor(candidate, cv2.COLOR_GRAY2BGR)
    original_rgb = original[:, :, :3].astype(np.int16)
    candidate_rgb = candidate[:, :, :3].astype(np.int16)
    difference = np.abs(original_rgb - candidate_rgb)
    changed_ratio = float(np.count_nonzero(np.max(difference, axis=2) >= 4)) / float(max(1, difference.shape[0] * difference.shape[1]))
    mean_difference = float(np.mean(difference))
    return changed_ratio >= 0.0015 or mean_difference >= 0.35

def _local_clean_crop(crop_bytes: bytes) -> bytes:
    crop = _decode(crop_bytes)
    mask = _text_like_mask(crop)
    if not np.any(mask):
        return crop_bytes
    if crop.ndim == 2:
        working = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        alpha = None
    else:
        alpha = crop[:, :, 3] if crop.shape[2] == 4 else None
        working = crop[:, :, :3]
    cleaned = cv2.inpaint(working, mask, 5, cv2.INPAINT_TELEA)
    if alpha is not None:
        cleaned = np.dstack([cleaned, alpha])
    return _encode_png(cleaned)


def _composite_clean_crop(
    current_page_bytes: bytes,
    clean_crop_bytes: bytes,
    crop_rectangle: tuple[int, int, int, int],
    selected_rectangle: tuple[int, int, int, int],
) -> bytes:
    current = _decode(current_page_bytes)
    clean = _decode(clean_crop_bytes)
    cx1, cy1, cx2, cy2 = crop_rectangle
    expected_width, expected_height = cx2 - cx1, cy2 - cy1
    if clean.shape[1] != expected_width or clean.shape[0] != expected_height:
        clean = cv2.resize(clean, (expected_width, expected_height), interpolation=cv2.INTER_LANCZOS4)
    if current.ndim == 2:
        current = cv2.cvtColor(current, cv2.COLOR_GRAY2BGRA)
    if clean.ndim == 2:
        clean = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGRA)
    if current.shape[2] != clean.shape[2]:
        if current.shape[2] == 4:
            clean = cv2.cvtColor(clean[:, :, :3], cv2.COLOR_BGR2BGRA)
        else:
            clean = clean[:, :, :3]

    x1, y1, x2, y2 = selected_rectangle
    local_x1, local_y1 = x1 - cx1, y1 - cy1
    local_x2, local_y2 = x2 - cx1, y2 - cy1
    replacement = clean[local_y1:local_y2, local_x1:local_x2]
    target = current[y1:y2, x1:x2]
    if replacement.shape[:2] != target.shape[:2]:
        replacement = cv2.resize(replacement, (target.shape[1], target.shape[0]), interpolation=cv2.INTER_LANCZOS4)

    height, width = target.shape[:2]
    mask = np.full((height, width), 255, dtype=np.uint8)
    feather = max(1, min(4, min(height, width) // 24))
    if feather:
        mask = cv2.GaussianBlur(mask, (feather * 2 + 1, feather * 2 + 1), 0)
        # Keep outermost pixels from the current page to avoid a visible seam.
        ramp = np.linspace(0.0, 1.0, feather + 1, dtype=np.float32)
        alpha = mask.astype(np.float32) / 255.0
        for offset in range(feather):
            value = ramp[offset]
            alpha[offset, :] *= value
            alpha[-offset - 1, :] *= value
            alpha[:, offset] *= value
            alpha[:, -offset - 1] *= value
    else:
        alpha = mask.astype(np.float32) / 255.0
    alpha = alpha[:, :, None]
    blended = np.clip(target.astype(np.float32) * (1.0 - alpha) + replacement.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    current[y1:y2, x1:x2] = blended
    return _encode_png(current)


def recognise_selection(
    original_page_bytes: bytes,
    current_page_bytes: bytes,
    rectangle: Sequence[int],
    settings: dict[str, Any],
    *,
    process_factory: Callable[[], TranslationProcess] = TranslationProcess,
    manga_ocr_runner: Callable[[Path, dict[str, Any]], str] = _run_manga_ocr,
) -> SelectionRecognition:
    """OCR, clean and return a user-selected source region.

    Page-level OCR metadata is deliberately not required. The selected source crop
    is processed independently, then only the selected rectangle is composited into
    the correction editor's base page. No existing editable boxes are disturbed.
    """

    original = _decode(original_page_bytes)
    current = _decode(current_page_bytes)
    height, width = original.shape[:2]
    if current.shape[:2] != original.shape[:2]:
        raise SelectionOCRError("The original and correction-editor page sizes do not match.")
    selected = _clamp_rectangle(rectangle, width, height)
    padded = _padded_rectangle(selected, width, height)
    px1, py1, px2, py2 = padded
    crop = original[py1:py2, px1:px2]
    crop_bytes = _encode_png(crop)

    source = ""
    clean_crop = b""
    region_count = 0
    method = "selected-area backend OCR"
    backend_error = ""

    temp_parent = Path(tempfile.mkdtemp(prefix="torii-selection-ocr-"))
    try:
        try:
            source, clean_crop, region_count = _run_backend_crop(
                crop_bytes,
                settings,
                temp_parent / "backend",
                process_factory=process_factory,
            )
        except (TranslationError, SelectionOCRError, OSError, ValueError) as exc:
            backend_error = str(exc)

        if not source or not _CJK_RE.search(source):
            crop_path = temp_parent / "selection.png"
            crop_path.write_bytes(crop_bytes)
            fallback = manga_ocr_runner(crop_path, settings).strip()
            if fallback:
                source = fallback
                method = "selected-area Manga OCR fallback"
                region_count = max(region_count, 1)

        if not source:
            detail = f" Backend detail: {backend_error}" if backend_error else ""
            raise SelectionOCRError(
                "Torii Kado could not recognise source text inside the selected area. "
                "Draw the box tightly around the lettering and try again, or switch the OCR model to Manga OCR in Settings."
                + detail
            )

        if not _meaningfully_changed(crop_bytes, clean_crop):
            clean_crop = _local_clean_crop(crop_bytes)
            method += " with local text cleanup"
        cleaned_page = _composite_clean_crop(current_page_bytes, clean_crop, padded, selected)
        return SelectionRecognition(
            source_text=source.strip(),
            cleaned_page_bytes=cleaned_page,
            method=method,
            region_count=region_count,
        )
    finally:
        shutil.rmtree(temp_parent, ignore_errors=True)
