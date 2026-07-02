from __future__ import annotations

from pathlib import Path

import numpy as np

from b93torii.layout_repair import _render_text_layer


def _font() -> str:
    for candidate in (
        Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),
        Path('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'),
    ):
        if candidate.is_file():
            return str(candidate)
    return ''


def test_render_text_layer_accepts_custom_fill_and_stroke() -> None:
    layer, position, used_size, overflow = _render_text_layer(
        'NO ENTRY',
        (10, 20, 250, 120),
        _font(),
        min_size=12,
        max_size=36,
        stroke_width=2,
        fill='#195fdc',
        stroke_fill='#ffeb50',
    )
    assert position == (10, 20)
    assert used_size >= 12
    assert overflow == 0
    pixels = np.asarray(layer)
    painted = pixels[pixels[..., 3] > 0]
    assert painted.size > 0
    assert bool(np.any(painted[:, 2] > painted[:, 0]))


def test_render_text_layer_has_safe_default_colours() -> None:
    layer, _position, _used_size, _overflow = _render_text_layer(
        'TEST',
        (0, 0, 160, 80),
        _font(),
        min_size=10,
        max_size=24,
        stroke_width=1,
    )
    assert layer.getchannel('A').getbbox() is not None
