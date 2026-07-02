from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from b93torii.layout_repair import repair_boxed_layout


def _font() -> str:
    for candidate in (
        Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),
        Path('/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'),
    ):
        if candidate.is_file():
            return str(candidate)
    return ''


def main() -> None:
    with tempfile.TemporaryDirectory(prefix='torii-fix-style-') as td:
        root = Path(td)
        size = (1000, 1200)
        original = Image.new('RGB', size, (170, 170, 170))
        draw = ImageDraw.Draw(original)
        draw.rounded_rectangle((220, 260, 700, 650), radius=70, fill='white', outline='black', width=6)
        # A decorative coloured symbol is part of the artwork and must survive FIX.
        draw.polygon([(275, 335), (290, 310), (305, 335), (330, 340), (310, 358), (315, 385), (290, 370), (265, 385), (270, 358), (250, 340)], fill=(235, 40, 145))
        draw.text((380, 445), '日本語', fill='black')
        original_path = root / 'original.png'
        original.save(original_path)

        clean = original.copy()
        clean_draw = ImageDraw.Draw(clean)
        clean_draw.rectangle((350, 410, 600, 520), fill='white')
        clean_path = root / 'clean.png'
        clean.save(clean_path)

        backend = clean.copy()
        backend_draw = ImageDraw.Draw(backend)
        test_font = ImageFont.truetype(_font(), 44) if _font() else ImageFont.load_default()
        backend_draw.text((365, 425), 'OLD LINE', font=test_font, fill=(25, 95, 220), stroke_fill=(255, 235, 80), stroke_width=2)
        backend_path = root / 'backend.png'
        backend.save(backend_path)

        metadata = root / 'regions.json'
        metadata.write_text(json.dumps({'regions': [{
            'xyxy': [350, 410, 600, 520],
            'text': 'これは直訳です',
            'translation': 'This is a literal translation.',
            'font_size': 44,
            'angle': 0,
        }]}), encoding='utf-8')

        destination = root / 'fixed.png'
        result = repair_boxed_layout(
            original_path=original_path,
            backend_output_path=backend_path,
            inpainted_path=clean_path,
            metadata_path=metadata,
            destination=destination,
            settings={
                'font_path': _font(),
                'box_repair_min_font': 14,
                'box_repair_force_retranslate': True,
                'box_repair_retranslate': True,
                'page_batch_localisation': False,
                'fix_preserve_backend_style': True,
                'source_style_matching': True,
                'target_language_code': 'ENG',
                'target_language_name': 'English',
            },
            context='The speaker is annoyed and speaks casually.',
            translator=lambda source, max_words, draft, context: "That's not what I meant.",
        )
        assert result.repaired_groups == 1, result
        assert result.groups and result.groups[0]['font_path'] == _font()
        assert result.groups[0]['fill'].lower() != '#000000', result.groups[0]
        assert result.groups[0]['stroke_width'] >= 1

        before = np.asarray(backend)
        after = np.asarray(Image.open(destination).convert('RGB'))
        # The magenta star existed in both clean and raw images, so targeted glyph
        # cleanup must leave it byte-identical rather than whitening its rectangle.
        assert np.array_equal(before[305:390, 245:335], after[305:390, 245:335])
    print('FIX PAGE backend font/colour and decorative-art preservation tests: PASS')


if __name__ == '__main__':
    main()
