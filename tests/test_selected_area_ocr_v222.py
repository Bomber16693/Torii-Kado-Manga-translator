from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from b93torii.selection_ocr import SelectionRecognition, recognise_selection


def _page_bytes() -> bytes:
    image = Image.new("RGB", (240, 320), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((92, 42, 154, 278), fill=(70, 76, 80))
    # Synthetic high-contrast vertical marks standing in for missed lettering.
    for y in range(58, 252, 32):
        draw.rectangle((110, y, 124, y + 20), fill="black")
        draw.rectangle((127, y + 4, 142, y + 22), fill="white")
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


class _FakeSelectionProcess:
    def run(self, *, input_dir: Path, output_dir: Path, work_dir: Path, **_: object):
        crop_path = input_dir / "page-00001.png"
        crop = Image.open(crop_path).convert("RGB")
        width, height = crop.size
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "regions.json").write_text(
            json.dumps(
                {
                    "regions": [
                        {
                            "xyxy": [max(1, width // 3), 8, min(width - 1, width * 2 // 3), height - 8],
                            "text": "これは快楽責めの拷問だ…",
                            "translation": "",
                            "font_size": 28,
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        clean = np.asarray(crop).copy()
        clean[:, :, :] = (70, 76, 80)
        Image.fromarray(clean).save(work_dir / "inpainted.png")
        crop.save(output_dir / "page-00001.png")
        return [output_dir / "page-00001.png"]


def test_selected_area_ocr_does_not_require_page_metadata_and_returns_clean_page() -> None:
    original = _page_bytes()
    result = recognise_selection(
        original,
        original,
        (96, 48, 150, 270),
        {"text_threshold": 0.4, "box_threshold": 0.6},
        process_factory=_FakeSelectionProcess,
        manga_ocr_runner=lambda path, settings: "",
    )
    assert isinstance(result, SelectionRecognition)
    assert result.source_text == "これは快楽責めの拷問だ…"
    assert result.region_count == 1
    before = cv2.imdecode(np.frombuffer(original, np.uint8), cv2.IMREAD_COLOR)
    after = cv2.imdecode(np.frombuffer(result.cleaned_page_bytes, np.uint8), cv2.IMREAD_COLOR)
    assert before.shape == after.shape
    assert np.mean(cv2.absdiff(before[60:250, 105:145], after[60:250, 105:145])) > 1.0
    # Pixels well outside the user selection must stay byte-visually identical.
    assert np.max(cv2.absdiff(before[0:30, 0:80], after[0:30, 0:80])) == 0


class _NoMetadataProcess:
    def run(self, *, input_dir: Path, output_dir: Path, work_dir: Path, **_: object):
        crop = Image.open(input_dir / "page-00001.png").convert("RGB")
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        crop.save(output_dir / "page-00001.png")
        return [output_dir / "page-00001.png"]


def test_selected_area_ocr_falls_back_to_whole_crop_manga_ocr() -> None:
    original = _page_bytes()
    result = recognise_selection(
        original,
        original,
        (96, 48, 150, 270),
        {},
        process_factory=_NoMetadataProcess,
        manga_ocr_runner=lambda path, settings: "見落とされた縦書き",
    )
    assert result.source_text == "見落とされた縦書き"
    assert "Manga OCR fallback" in result.method
    assert "local text cleanup" in result.method
    assert result.cleaned_page_bytes != original


def test_editor_uses_selected_area_ocr_before_translation() -> None:
    source = Path("b93torii/ui/editor_panel.py").read_text(encoding="utf-8")
    assert "self._start_selected_area_ocr(rectangle, existing, row)" in source
    assert "recognise_selection" in source
    assert "_pending_new_clean_base_bytes = result.cleaned_page_bytes" in source
    assert "recognised, removed, infilled and replaced" in source
    assert "No OCR text overlaps this boundary" not in source
