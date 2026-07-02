from __future__ import annotations

import io
import math
import re
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .box_geometry import owned_local_mask
from .models import TextBox


@dataclass(slots=True)
class TextRenderMetric:
    box_id: str
    used_font_size: int
    line_count: int
    measured_width: int
    measured_height: int
    overflow: int


def inpaint_bytes(image_bytes: bytes, mask_bytes: bytes, radius: int = 5) -> bytes:
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    mask = cv2.imdecode(np.frombuffer(mask_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None:
        raise ValueError("The image or erase mask is invalid.")
    if mask.shape[:2] != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    alpha = image[:, :, 3] if image.shape[2] == 4 else None
    rgb = image[:, :, :3]
    result = cv2.inpaint(rgb, mask, max(1, int(radius)), cv2.INPAINT_TELEA)
    if alpha is not None:
        result = np.dstack([result, alpha])
    ok, encoded = cv2.imencode(".png", result)
    if not ok:
        raise ValueError("The corrected image could not be encoded.")
    return encoded.tobytes()


def restore_regions_from_clean(
    image_bytes: bytes,
    clean_image_bytes: bytes,
    rectangles: Iterable[Sequence[int]],
    *,
    feather: int = 3,
) -> bytes:
    """Restore selected rectangles from a clean/inpainted copy.

    A softly feathered mask keeps the replacement visually joined to the untouched
    page while preserving the original bubble border and nearby artwork carried by
    the backend's clean page.
    """
    current = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    clean = cv2.imdecode(np.frombuffer(clean_image_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if current is None or clean is None:
        raise ValueError("The translated page or clean background is invalid.")
    if current.shape[:2] != clean.shape[:2]:
        clean = cv2.resize(clean, (current.shape[1], current.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    if current.ndim == 2:
        current = cv2.cvtColor(current, cv2.COLOR_GRAY2BGRA)
    if clean.ndim == 2:
        clean = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGRA)
    if current.shape[2] != clean.shape[2]:
        if current.shape[2] == 4:
            clean = cv2.cvtColor(clean[:, :, :3], cv2.COLOR_BGR2BGRA)
        else:
            clean = clean[:, :, :3]

    height, width = current.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    for raw in rectangles:
        if not isinstance(raw, (list, tuple)):
            continue
        # Rectangles remain backward compatible. A nested list of points is an
        # irregular bubble/caption polygon and avoids restoring neighbouring art
        # inside the empty corner of an L-shaped boundary.
        if len(raw) == 4 and all(not isinstance(value, (list, tuple)) for value in raw):
            try:
                x1, y1, x2, y2 = (int(round(float(value))) for value in raw)
            except (TypeError, ValueError):
                continue
            x1, x2 = sorted((max(0, x1), min(width, x2)))
            y1, y2 = sorted((max(0, y1), min(height, y2)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            cv2.rectangle(mask, (x1, y1), (x2 - 1, y2 - 1), 255, thickness=cv2.FILLED)
            continue
        points = []
        for point in raw:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                continue
            try:
                px = max(0, min(width - 1, int(round(float(point[0])))))
                py = max(0, min(height - 1, int(round(float(point[1])))))
            except (TypeError, ValueError):
                continue
            points.append([px, py])
        if len(points) >= 3:
            cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 255)

    if not np.any(mask):
        return image_bytes
    blur = max(0, int(feather))
    if blur:
        kernel = blur * 2 + 1
        mask = cv2.GaussianBlur(mask, (kernel, kernel), sigmaX=max(0.8, blur / 2))
    alpha = mask.astype(np.float32) / 255.0
    if current.ndim == 3:
        alpha = alpha[:, :, None]
    result = np.clip(current.astype(np.float32) * (1.0 - alpha) + clean.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", result)
    if not ok:
        raise ValueError("The restored background could not be encoded.")
    return encoded.tobytes()



def restore_mask_from_clean(
    image_bytes: bytes,
    clean_image_bytes: bytes,
    mask: np.ndarray,
    *,
    feather: int = 0,
    inside_only: bool = True,
) -> bytes:
    """Restore exactly the pixels selected by a binary ownership mask.

    Unlike rectangle/polygon restoration, this supports a connected printed panel
    that has been partitioned between several OCR text boxes.  ``inside_only`` keeps
    any feathering inside the owned region so neighbouring lettering is never
    softened or erased.
    """
    current = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    clean = cv2.imdecode(np.frombuffer(clean_image_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
    if current is None or clean is None:
        raise ValueError("The translated page or clean background is invalid.")
    if current.shape[:2] != clean.shape[:2]:
        clean = cv2.resize(clean, (current.shape[1], current.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    if current.ndim == 2:
        current = cv2.cvtColor(current, cv2.COLOR_GRAY2BGRA)
    if clean.ndim == 2:
        clean = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGRA)
    if current.shape[2] != clean.shape[2]:
        if current.shape[2] == 4:
            clean = cv2.cvtColor(clean[:, :, :3], cv2.COLOR_BGR2BGRA)
        else:
            clean = clean[:, :, :3]

    binary = np.asarray(mask, dtype=np.uint8)
    if binary.shape != current.shape[:2]:
        binary = cv2.resize(binary, (current.shape[1], current.shape[0]), interpolation=cv2.INTER_NEAREST)
    binary = np.where(binary > 0, 255, 0).astype(np.uint8)
    if not np.any(binary):
        return image_bytes
    alpha_mask = binary
    blur = max(0, int(feather))
    if blur:
        kernel = blur * 2 + 1
        alpha_mask = cv2.GaussianBlur(binary, (kernel, kernel), sigmaX=max(0.8, blur / 2))
        if inside_only:
            alpha_mask[binary == 0] = 0
    alpha = alpha_mask.astype(np.float32) / 255.0
    alpha = alpha[:, :, None]
    result = np.clip(
        current.astype(np.float32) * (1.0 - alpha) + clean.astype(np.float32) * alpha,
        0,
        255,
    ).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", result)
    if not ok:
        raise ValueError("The ownership-masked background could not be encoded.")
    return encoded.tobytes()

def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [path] if path else []
    candidates.extend(
        [
            "animeace2_reg.ttf",
            "animeace2bb_reg.ttf",
            "ccwildwordsroman.ttf",
            "comic.ttf",
            "comicbd.ttf",
            "arial.ttf",
            "Arial.ttf",
            "DejaVuSans.ttf",
        ]
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _is_symbol_character(character: str) -> bool:
    if not character:
        return False
    value = ord(character)
    return (
        0x1F000 <= value <= 0x1FAFF
        or 0x2600 <= value <= 0x27BF
        or 0x2300 <= value <= 0x23FF
        or value in {0x2764, 0xFE0F, 0x200D}
    )


def _font_pixel_size(font: ImageFont.ImageFont) -> int:
    try:
        return max(8, int(getattr(font, "size")))
    except (TypeError, ValueError):
        return 16


@lru_cache(maxsize=96)
def _symbol_font(size: int) -> ImageFont.ImageFont:
    windir = Path(__import__("os").environ.get("WINDIR", r"C:\Windows"))
    candidates = [
        windir / "Fonts" / "seguiemj.ttf",
        windir / "Fonts" / "seguisym.ttf",
        Path("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for candidate in candidates:
        try:
            return ImageFont.truetype(str(candidate), size=max(8, int(size)))
        except OSError:
            continue
    return ImageFont.load_default()


def _text_runs(text: str) -> list[tuple[str, bool]]:
    runs: list[tuple[str, bool]] = []
    current = ""
    current_symbol = False
    for character in text:
        symbol = _is_symbol_character(character)
        # Variation selectors and joiners belong to the preceding symbol run.
        if ord(character) in {0xFE0F, 0x200D}:
            symbol = current_symbol or symbol
        if current and symbol != current_symbol:
            runs.append((current, current_symbol))
            current = character
            current_symbol = symbol
        else:
            current += character
            current_symbol = symbol if len(current) == 1 else current_symbol
    if current:
        runs.append((current, current_symbol))
    return runs


def _run_bbox(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, stroke_width: int) -> tuple[int, int, int, int]:
    return draw.textbbox((0, 0), text or "Ag", font=font, stroke_width=stroke_width)


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, stroke_width: int) -> tuple[int, int]:
    width = 0
    height = 1
    for run, symbol in _text_runs(text or "Ag"):
        run_font = _symbol_font(_font_pixel_size(font)) if symbol else font
        bounds = _run_bbox(draw, run, run_font, stroke_width)
        width += max(0, bounds[2] - bounds[0])
        height = max(height, max(1, bounds[3] - bounds[1]))
    return width, height


def draw_text_with_fallback(
    draw: ImageDraw.ImageDraw,
    position: tuple[int, int],
    text: str,
    *,
    font: ImageFont.ImageFont,
    fill: str,
    stroke_fill: str,
    stroke_width: int,
) -> None:
    """Draw ordinary lettering in its selected font and emoji/symbols in a fallback.

    Comic fonts commonly omit hearts, faces and other Unicode symbols.  Rendering
    each symbol run with the Windows emoji/symbol font keeps those characters visible
    without changing the surrounding dialogue font.
    """
    x, y = int(position[0]), int(position[1])
    for run, symbol in _text_runs(text):
        run_font = _symbol_font(_font_pixel_size(font)) if symbol else font
        kwargs = dict(font=run_font, fill=fill, stroke_fill=stroke_fill, stroke_width=stroke_width)
        try:
            if symbol:
                draw.text((x, y), run, embedded_color=True, **kwargs)
            else:
                draw.text((x, y), run, **kwargs)
        except (TypeError, ValueError, OSError):
            draw.text((x, y), run, **kwargs)
        bounds = _run_bbox(draw, run, run_font, stroke_width)
        x += max(0, bounds[2] - bounds[0])


def _split_long_word(
    draw: ImageDraw.ImageDraw,
    word: str,
    font: ImageFont.ImageFont,
    width: int,
    stroke_width: int,
) -> list[str]:
    if _text_size(draw, word, font, stroke_width)[0] <= width:
        return [word]
    # Never break a normal Latin word into ugly fragments such as
    # "countrysid" / "e". Auto-fit must reduce the font or the page editor must
    # choose a shorter synonym. Character splitting remains available for scripts
    # that do not use spaces and for genuinely unbroken symbols/URLs.
    if re.fullmatch(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*[.,!?;:]?", word):
        return [word]
    result: list[str] = []
    current = ""
    for character in word:
        candidate = current + character
        if current and _text_size(draw, candidate, font, stroke_width)[0] > width:
            result.append(current)
            current = character
        else:
            current = candidate
    if current:
        result.append(current)
    return result or [word]


def _wrap_lines(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    width: int,
    stroke_width: int,
) -> list[str]:
    lines: list[str] = []
    paragraphs = text.splitlines() or [""]
    for paragraph in paragraphs:
        words: list[str] = []
        for word in paragraph.split():
            words.extend(_split_long_word(draw, word, font, width, stroke_width))
        if not words:
            lines.append("")
            continue
        line = words[0]
        for word in words[1:]:
            candidate = f"{line} {word}"
            if _text_size(draw, candidate, font, stroke_width)[0] <= width:
                line = candidate
            else:
                lines.append(line)
                line = word
        lines.append(line)
    return lines or [""]



@dataclass(slots=True)
class _PlacedLine:
    text: str
    x: int
    y: int
    width: int
    height: int


@dataclass(slots=True)
class _BoxLayout:
    font: ImageFont.ImageFont
    font_size: int
    lines: list[_PlacedLine]
    measured_width: int
    measured_height: int
    line_height: int
    spacing: int
    layer: Image.Image
    overflow: int


def _normalised_boundary_points(box: TextBox) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    for raw in box.boundary_points or []:
        if not isinstance(raw, (list, tuple)) or len(raw) != 2:
            continue
        try:
            x = int(round(float(raw[0]))) - int(box.x)
            y = int(round(float(raw[1]))) - int(box.y)
        except (TypeError, ValueError):
            continue
        points.append((x, y))
    return points if len(points) >= 3 else []


def _boundary_mask(box: TextBox) -> np.ndarray:
    width, height = max(1, int(box.width)), max(1, int(box.height))
    mask = np.zeros((height, width), dtype=np.uint8)
    points = _normalised_boundary_points(box)
    if points:
        polygon = np.asarray(points, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(mask, [polygon], 255)
        # Dialogue bubbles need more breathing room than hard-edged narration
        # panels. v2.1 used only 2.5%, which let antialiased glyphs visually cross
        # an oval outline even when the numeric rectangle still reported no
        # overflow.
        kind = str(getattr(box, "box_kind", "dialogue") or "dialogue").casefold()
        ratio = {
            "dialogue": 0.060,
            "whisper": 0.060,
            "emphasis": 0.050,
            "narration": 0.040,
            "sign": 0.030,
        }.get(kind, 0.050)
        inset = max(2, min(22, int(round(min(width, height) * ratio))))
    else:
        mask[:, :] = 255
        inset = max(3, min(22, int(round(min(width, height) * 0.055))))
    if inset > 0 and width > inset * 2 + 4 and height > inset * 2 + 4:
        kernel = np.ones((inset * 2 + 1, inset * 2 + 1), np.uint8)
        eroded = cv2.erode(mask, kernel, iterations=1)
        if np.count_nonzero(eroded) >= max(32, np.count_nonzero(mask) * 0.30):
            mask = eroded
    return mask


def _runs(values: np.ndarray) -> list[tuple[int, int]]:
    padded = np.pad(values.astype(np.int16), (1, 1), constant_values=0)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return [(int(start), int(end)) for start, end in zip(starts, ends) if end > start]


def _line_slots(mask: np.ndarray, line_height: int, spacing: int) -> list[list[tuple[int, int, int]]]:
    height, width = mask.shape
    pitch = max(1, line_height + spacing)
    phase_step = max(1, pitch // 4)
    phases = list(range(0, min(pitch, max(1, height - line_height + 1)), phase_step)) or [0]
    all_slots: list[list[tuple[int, int, int]]] = []
    for phase in phases:
        slots: list[tuple[int, int, int]] = []
        y = phase
        while y + line_height <= height:
            band = mask[y:y + line_height]
            allowed = np.mean(band > 0, axis=0) >= 0.76
            candidates = _runs(allowed)
            if candidates:
                x1, x2 = max(candidates, key=lambda item: item[1] - item[0])
                if x2 - x1 >= 4:
                    slots.append((x1, x2, y))
            y += pitch
        if slots:
            all_slots.append(slots)
    return all_slots


def _tokenise_text(text: str) -> list[str | None]:
    tokens: list[str | None] = []
    paragraphs = text.splitlines() or [""]
    for paragraph_index, paragraph in enumerate(paragraphs):
        words = paragraph.split()
        tokens.extend(words)
        if paragraph_index < len(paragraphs) - 1:
            tokens.append(None)
    return tokens


def _wrap_tokens_into_slots(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    stroke_width: int,
    slots: list[tuple[int, int, int]],
) -> list[tuple[str, tuple[int, int, int]]] | None:
    queue = _tokenise_text(text)
    if not queue:
        queue = [""]
    result: list[tuple[str, tuple[int, int, int]]] = []
    token_index = 0
    pending_fragments: list[str] = []
    force_new_line = False
    for slot in slots:
        if token_index >= len(queue) and not pending_fragments:
            break
        x1, x2, _ = slot
        width = max(1, x2 - x1)
        line = ""
        while True:
            if pending_fragments:
                token: str | None = pending_fragments.pop(0)
            elif token_index < len(queue):
                token = queue[token_index]
                token_index += 1
            else:
                token = None
                force_new_line = False
                break
            if token is None:
                force_new_line = True
                break
            fragments = _split_long_word(draw, token, font, width, stroke_width)
            token = fragments[0]
            if len(fragments) > 1:
                pending_fragments = fragments[1:] + pending_fragments
            candidate = token if not line else f"{line} {token}"
            if _text_size(draw, candidate, font, stroke_width)[0] <= width:
                line = candidate
                if pending_fragments:
                    continue
                if token_index >= len(queue):
                    break
            else:
                if line:
                    pending_fragments.insert(0, token)
                    break
                # A normal English word that does not fit this row must trigger a
                # smaller font, not be split one character at a time.
                if re.fullmatch(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*[.,!?;:]?", token):
                    return None
                line = token[:1]
                if len(token) > 1:
                    pending_fragments.insert(0, token[1:])
                break
        if line or force_new_line:
            result.append((line, slot))
        force_new_line = False
    if token_index < len(queue) or pending_fragments:
        return None
    return result


def _place_lines(
    draw: ImageDraw.ImageDraw,
    wrapped: list[tuple[str, tuple[int, int, int]]],
    font: ImageFont.ImageFont,
    stroke_width: int,
    align: str,
) -> list[_PlacedLine]:
    placed: list[_PlacedLine] = []
    for line, (x1, x2, y) in wrapped:
        text_width, text_height = _text_size(draw, line, font, stroke_width)
        if align == "left":
            x = x1
        elif align == "right":
            x = x2 - text_width
        else:
            x = x1 + max(0, (x2 - x1 - text_width) // 2)
        placed.append(_PlacedLine(line, int(x), int(y), int(text_width), int(text_height)))
    return placed


def _draw_local_text_layer(box: TextBox, font: ImageFont.ImageFont, lines: list[_PlacedLine]) -> Image.Image:
    layer = Image.new("RGBA", (max(1, box.width), max(1, box.height)), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for line in lines:
        draw_text_with_fallback(
            draw,
            (line.x, line.y),
            line.text,
            font=font,
            fill=box.fill,
            stroke_fill=box.stroke,
            stroke_width=max(0, int(box.stroke_width)),
        )
    return layer


def _rotate_layer(layer: Image.Image, angle: float) -> tuple[Image.Image, int]:
    angle = float(angle or 0.0)
    if abs(angle) < 0.05:
        return layer, 0
    width, height = layer.size
    side = int(math.ceil(math.hypot(width, height))) + 8
    padded = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    origin = ((side - width) // 2, (side - height) // 2)
    padded.alpha_composite(layer, origin)
    before = int(np.count_nonzero(np.asarray(padded.getchannel("A")) > 4))
    rotated = padded.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=False, center=(side / 2, side / 2))
    crop_x = (side - width) // 2
    crop_y = (side - height) // 2
    cropped = rotated.crop((crop_x, crop_y, crop_x + width, crop_y + height))
    after = int(np.count_nonzero(np.asarray(cropped.getchannel("A")) > 4))
    return cropped, max(0, before - after)


def _layout_at_exact_size(
    draw: ImageDraw.ImageDraw,
    box: TextBox,
    mask: np.ndarray,
    size: int,
) -> _BoxLayout:
    """Render at the user's exact size, even when the conservative fitter disagrees.

    Manual sizing used to fall through to the 8 px emergency layout whenever every
    word did not fit one of the conservative polygon slots. That made the font-size
    control appear broken. Exact mode now keeps the requested size, uses the best
    available rows in the shape, and reports any real overflow so the user can
    enlarge the boundary or shorten the text themselves.
    """
    size = max(8, min(240, int(size)))
    font = _load_font(box.font_path, size)
    stroke = max(0, int(box.stroke_width))
    spacing = max(1, int(round(size * 0.10)))
    line_height = _text_size(draw, "Ag", font, stroke)[1]
    mask_pixels = mask > 0

    # Prefer the ordinary fully fitting placement when it exists.
    candidates: list[tuple[float, list[_PlacedLine]]] = []
    for slots in _line_slots(mask, line_height, spacing):
        for start in range(len(slots)):
            wrapped = _wrap_tokens_into_slots(draw, box.text, font, stroke, slots[start:])
            if wrapped is None:
                continue
            placed = _place_lines(draw, wrapped, font, stroke, box.align)
            if not placed:
                continue
            top = min(item.y for item in placed)
            bottom = max(item.y + item.height for item in placed)
            centre = (top + bottom) / 2
            candidates.append((abs(centre - box.height / 2) + len(placed) * 0.01, placed))

    if candidates:
        _, placed = min(candidates, key=lambda item: item[0])
    else:
        # The exact size may not satisfy the conservative slot solver. Use the
        # broadest real run in the selected boundary and keep every line visible
        # at the requested size. Any true clipping is exposed through the metric.
        broadest = (0, max(1, int(box.width)))
        broadest_width = broadest[1] - broadest[0]
        for row in mask_pixels:
            runs = _runs(row)
            if not runs:
                continue
            run = max(runs, key=lambda item: item[1] - item[0])
            width = run[1] - run[0]
            if width > broadest_width or broadest_width <= 1:
                broadest = run
                broadest_width = width
        usable_width = max(4, broadest_width)
        lines = _wrap_lines(draw, box.text, font, usable_width, stroke)
        total_height = max(1, len(lines) * line_height + max(0, len(lines) - 1) * spacing)
        start_y = int(round((box.height - total_height) / 2))
        placed = []
        for index, line in enumerate(lines):
            y = start_y + index * (line_height + spacing)
            band_y1 = max(0, min(mask.shape[0] - 1, y)) if mask.shape[0] else 0
            band_y2 = max(band_y1 + 1, min(mask.shape[0], y + line_height)) if mask.shape[0] else 1
            if mask.shape[0] and band_y1 < mask.shape[0]:
                band = mask_pixels[band_y1:band_y2]
                allowed = np.mean(band, axis=0) >= 0.45 if band.size else mask_pixels[band_y1]
                runs = _runs(allowed)
            else:
                runs = []
            x1, x2 = max(runs, key=lambda item: item[1] - item[0]) if runs else broadest
            text_width, text_height = _text_size(draw, line, font, stroke)
            if box.align == "left":
                x = x1
            elif box.align == "right":
                x = x2 - text_width
            else:
                x = x1 + (x2 - x1 - text_width) // 2
            placed.append(_PlacedLine(line, int(x), int(y), int(text_width), int(text_height)))

    layer = _draw_local_text_layer(box, font, placed)
    layer, clipped_pixels = _rotate_layer(layer, box.rotation)
    alpha = np.asarray(layer.getchannel("A")) > 4
    outside_pixels = int(np.count_nonzero(alpha & ~mask_pixels))
    ys, xs = np.where(alpha)
    measured_width = int(xs.max() - xs.min() + 1) if xs.size else 0
    measured_height = int(ys.max() - ys.min() + 1) if ys.size else 0

    geometry_overflow = 0
    if placed:
        min_x = min(item.x for item in placed)
        max_x = max(item.x + item.width for item in placed)
        min_y = min(item.y for item in placed)
        max_y = max(item.y + item.height for item in placed)
        geometry_overflow = max(
            0,
            -min_x,
            max_x - int(box.width),
            -min_y,
            max_y - int(box.height),
        )
    pixel_overflow = int(math.ceil(math.sqrt(outside_pixels + clipped_pixels))) if outside_pixels or clipped_pixels else 0
    return _BoxLayout(
        font=font,
        font_size=size,
        lines=placed,
        measured_width=measured_width,
        measured_height=measured_height,
        line_height=line_height,
        spacing=spacing,
        layer=layer,
        overflow=max(geometry_overflow, pixel_overflow),
    )


def _layout_for_box(
    draw: ImageDraw.ImageDraw,
    box: TextBox,
    mask_override: np.ndarray | None = None,
) -> _BoxLayout:
    mask = mask_override if mask_override is not None and mask_override.shape == (max(1, int(box.height)), max(1, int(box.width))) else _boundary_mask(box)
    if np.count_nonzero(mask) < 4:
        mask = _boundary_mask(box)
    requested = max(8, min(240, int(box.font_size)))
    if not box.auto_fit:
        return _layout_at_exact_size(draw, box, mask, requested)
    sizes = range(requested, 5, -1)
    best: _BoxLayout | None = None
    mask_pixels = mask > 0

    for size in sizes:
        font = _load_font(box.font_path, size)
        stroke = max(0, int(box.stroke_width))
        spacing = max(1, int(round(size * 0.10)))
        line_height = _text_size(draw, "Ag", font, stroke)[1]
        phase_sets = _line_slots(mask, line_height, spacing)
        candidates: list[tuple[float, list[_PlacedLine]]] = []
        for slots in phase_sets:
            for start in range(len(slots)):
                wrapped = _wrap_tokens_into_slots(draw, box.text, font, stroke, slots[start:])
                if wrapped is None:
                    continue
                placed = _place_lines(draw, wrapped, font, stroke, box.align)
                if not placed:
                    continue
                top = min(item.y for item in placed)
                bottom = max(item.y + item.height for item in placed)
                centre = (top + bottom) / 2
                score = abs(centre - box.height / 2) + len(placed) * 0.01
                candidates.append((score, placed))
        if not candidates:
            continue
        _, placed = min(candidates, key=lambda item: item[0])
        layer = _draw_local_text_layer(box, font, placed)
        layer, clipped_pixels = _rotate_layer(layer, box.rotation)
        alpha = np.asarray(layer.getchannel("A")) > 4
        outside_pixels = int(np.count_nonzero(alpha & ~mask_pixels))
        ys, xs = np.where(alpha)
        measured_width = int(xs.max() - xs.min() + 1) if xs.size else 0
        measured_height = int(ys.max() - ys.min() + 1) if ys.size else 0
        overflow = int(math.ceil(math.sqrt(outside_pixels + clipped_pixels))) if outside_pixels or clipped_pixels else 0
        layout = _BoxLayout(
            font=font,
            font_size=size,
            lines=placed,
            measured_width=measured_width,
            measured_height=measured_height,
            line_height=line_height,
            spacing=spacing,
            layer=layer,
            overflow=overflow,
        )
        best = layout
        if overflow == 0:
            break

    if best is None:
        # Preserve previous behaviour for pathological tiny boxes: draw at the
        # minimum readable size and report overflow rather than silently dropping it.
        font = _load_font(box.font_path, 8)
        stroke = max(0, int(box.stroke_width))
        line_height = _text_size(draw, "Ag", font, stroke)[1]
        lines = _wrap_lines(draw, box.text, font, max(4, box.width - 4), stroke)
        placed = []
        y = 2
        for line in lines:
            width, height = _text_size(draw, line, font, stroke)
            x = max(0, (box.width - width) // 2)
            placed.append(_PlacedLine(line, x, y, width, height))
            y += line_height + 1
        layer = _draw_local_text_layer(box, font, placed)
        layer, clipped = _rotate_layer(layer, box.rotation)
        best = _BoxLayout(font, 8, placed, box.width, y, line_height, 1, layer, max(1, clipped))
    return best


def render_text_boxes_with_metrics(
    image_bytes: bytes,
    boxes: Iterable[TextBox],
) -> tuple[bytes, list[TextRenderMetric]]:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    measuring_draw = ImageDraw.Draw(Image.new("RGBA", (8, 8), (0, 0, 0, 0)))
    metrics: list[TextRenderMetric] = []
    box_values = list(boxes)
    image_size = image.size
    for box in box_values:
        if not box.text.strip() or box.width <= 0 or box.height <= 0:
            continue
        ownership = owned_local_mask(box, box_values, image_size, gap=1)
        layout = _layout_for_box(measuring_draw, box, ownership)
        layer = layout.layer
        # Automatic lettering must never paint outside the physical speech-bubble
        # or caption boundary.  The fitter already tries to avoid the edge, but
        # antialiasing, rotation and unusual concave shapes can still leave a few
        # visible pixels outside.  Clip only auto-fit text; exact/manual sizing is
        # deliberately left measurable so the editor can report the user's chosen
        # overflow rather than silently altering it.
        if box.auto_fit and ownership.shape == (max(1, int(box.height)), max(1, int(box.width))):
            alpha = np.asarray(layer.getchannel("A"), dtype=np.uint8)
            clipped_alpha = np.minimum(alpha, ownership.astype(np.uint8))
            if not np.array_equal(alpha, clipped_alpha):
                layer = layer.copy()
                layer.putalpha(Image.fromarray(clipped_alpha, mode="L"))
        image.alpha_composite(layer, (int(box.x), int(box.y)))
        metrics.append(
            TextRenderMetric(
                box_id=box.id,
                used_font_size=layout.font_size,
                line_count=len(layout.lines),
                measured_width=layout.measured_width,
                measured_height=layout.measured_height,
                overflow=layout.overflow,
            )
        )
    output = io.BytesIO()
    image.save(output, "PNG")
    return output.getvalue(), metrics


def render_text_boxes(image_bytes: bytes, boxes: Iterable[TextBox]) -> bytes:
    rendered, _ = render_text_boxes_with_metrics(image_bytes, boxes)
    return rendered


def save_rendered_image(base_path: Path, destination: Path, boxes: Iterable[TextBox]) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(render_text_boxes(base_path.read_bytes(), boxes))
    return destination
