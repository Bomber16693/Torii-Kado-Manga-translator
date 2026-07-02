from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from b93torii.quality_audit import audit_translation_artifacts
from b93torii.source_style import analyse_source_style


def test_source_style_distinguishes_narration_emphasis_whisper_and_sign() -> None:
    image = np.full((300, 300, 3), 255, dtype=np.uint8)
    narration = analyse_source_style(image, bbox=(20, 20, 180, 180), mask_fill=0.94, source_font_sizes=[25])
    emphasis = analyse_source_style(image, bbox=(20, 20, 180, 180), mask_fill=0.60, source_font_sizes=[48])
    whisper = analyse_source_style(image, bbox=(20, 20, 220, 220), mask_fill=0.60, source_font_sizes=[15])
    sign = analyse_source_style(image, bbox=(20, 20, 220, 120), mask_fill=0.20, source_font_sizes=[30], angles=[-8], unboxed=True)
    assert narration.kind == "narration"
    assert emphasis.kind == "emphasis"
    assert whisper.kind == "whisper"
    assert sign.kind == "sign"
    assert sign.rotation == -8
    assert sign.uppercase


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def test_artifact_audit_catches_prompt_leak_cjk_overflow_and_small_text(tmp_path: Path) -> None:
    metadata = tmp_path / "regions.json"
    report = tmp_path / "localisation-report.json"
    _write(metadata, {"regions": [{"xyxy": [10, 10, 110, 110], "text": "おはよう", "translation": "おはよう"}]})
    _write(report, {"groups": [{
        "bbox": [10, 10, 110, 110],
        "text_bbox": [5, 10, 120, 110],
        "source": "おはよう",
        "translation": "Japanese OCR in reading order: おはよう",
        "font_size": 9,
        "overflow": 4,
    }]})
    audit = audit_translation_artifacts(
        metadata_path=metadata,
        report_path=report,
        minimum_font=14,
        image_size=(200, 200),
    )
    assert audit.status == "needs_fix"
    assert audit.prompt_leak_count >= 1
    assert audit.untranslated_count >= 1
    assert audit.overflow_count >= 1
    assert audit.small_text_count >= 1
    assert audit.score == 0


def test_artifact_audit_passes_safe_contained_lettering(tmp_path: Path) -> None:
    metadata = tmp_path / "regions.json"
    report = tmp_path / "localisation-report.json"
    _write(metadata, {"regions": [{"xyxy": [10, 10, 110, 110], "text": "おはよう", "translation": "Good morning."}]})
    _write(report, {"groups": [{
        "bbox": [10, 10, 110, 110],
        "text_bbox": [25, 30, 95, 80],
        "source": "おはよう",
        "translation": "Good morning.",
        "font_size": 22,
        "overflow": 0,
    }]})
    audit = audit_translation_artifacts(
        metadata_path=metadata,
        report_path=report,
        minimum_font=14,
        image_size=(200, 200),
    )
    assert audit.status == "pass"
    assert audit.score == 100
    assert audit.issues == []
