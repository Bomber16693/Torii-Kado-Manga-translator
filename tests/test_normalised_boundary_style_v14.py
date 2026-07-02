from __future__ import annotations

import io

import numpy as np
from PIL import Image

from b93torii.imaging import render_text_boxes_with_metrics
from b93torii.models import TextBox
from b93torii.page_review import _basic_language_issues, _preserve_editor_box_choices


def test_auto_fit_pixels_are_clipped_to_irregular_boundary() -> None:
    base = Image.new("RGB", (260, 180), "white")
    stream = io.BytesIO()
    base.save(stream, "PNG")
    points = [[30, 30], [210, 30], [210, 75], [145, 75], [145, 150], [30, 150]]
    box = TextBox(
        x=30,
        y=30,
        width=181,
        height=121,
        text="This wording must remain inside the irregular physical bubble boundary.",
        font_size=42,
        auto_fit=True,
        boundary_points=points,
        boundary_mode="auto",
        stroke_width=0,
    )
    rendered, metrics = render_text_boxes_with_metrics(stream.getvalue(), [box])
    image = np.asarray(Image.open(io.BytesIO(rendered)).convert("RGB"))
    # The cut-out lower-right area is outside the L-shaped boundary and must stay white.
    assert np.all(image[82:145, 155:205] == 255)
    assert metrics and metrics[0].used_font_size <= 42


def test_fix_preserves_existing_font_geometry_and_rotation() -> None:
    existing = TextBox(
        id="same",
        x=18,
        y=24,
        width=190,
        height=92,
        text="old",
        source_text="原文",
        font_size=31,
        font_path="C:/Fonts/custom.ttf",
        align="left",
        rotation=4.5,
        boundary_points=[[18, 24], [208, 24], [200, 116], [25, 110]],
        boundary_mode="manual",
        detected_box=(10, 15, 220, 125),
        box_kind="dialogue",
    )
    generated = TextBox(
        x=30,
        y=35,
        width=160,
        height=70,
        text="new repaired wording",
        source_text="原文",
        font_size=18,
        font_path="fallback.ttf",
        align="center",
        detected_box=(12, 16, 218, 124),
    )
    result = _preserve_editor_box_choices([existing], [generated])[0]
    assert result.id == "same"
    assert (result.x, result.y, result.width, result.height) == (18, 24, 190, 92)
    assert result.boundary_points == existing.boundary_points
    assert result.font_path == "C:/Fonts/custom.ttf"
    assert result.font_size == 31
    assert result.align == "left"
    assert result.rotation == 4.5
    assert result.text == "new repaired wording"


def test_page_check_flags_prompt_leakage() -> None:
    issues = _basic_language_issues(
        "Japanese OCR in Reading Order: text Story Continuity Reference: private notes"
    )
    assert "contains leaked OCR/context prompt instructions" in issues
