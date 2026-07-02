from __future__ import annotations

import io
import json
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="b93-page-review-") as td:
        root = Path(td)
        os.environ["B93_TORII_DATA_ROOT"] = str(root / "data")

        from b93torii.models import PROJECTS, PageRecord, TextBox
        from b93torii.page_review import audit_page, clean_editor_box, clean_editor_rectangle, source_text_for_rectangle

        project = PROJECTS.create(
            "Review Test",
            str(root),
            target_language_code="ENG",
            target_language_name="English",
        )
        prepared = project.folder / "prepared" / "page-00001.png"
        translated = project.folder / "translated" / "page-00001.png"
        work = project.folder / "translation-work" / "page-00001"
        prepared.parent.mkdir(parents=True, exist_ok=True)
        translated.parent.mkdir(parents=True, exist_ok=True)
        work.mkdir(parents=True, exist_ok=True)

        original = Image.new("RGB", (800, 1000), "white")
        draw = ImageDraw.Draw(original)
        draw.ellipse((140, 180, 650, 460), outline="black", width=5)
        draw.text((300, 290), "JP", fill="black")
        original.save(prepared)
        original.save(translated)
        clean = original.copy()
        ImageDraw.Draw(clean).rectangle((250, 250, 520, 360), fill="white")
        clean.save(work / "inpainted.png")
        (work / "regions.json").write_text(
            json.dumps(
                {
                    "regions": [
                        {
                            "xyxy": [250, 250, 520, 360],
                            "text": "こんにちは",
                            "translation": "Hello there!",
                            "font_size": 30,
                            "angle": 0,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        (work / "localisation-report.json").write_text(
            json.dumps(
                {
                    "groups": [
                        {
                            "bbox": [140, 180, 650, 460],
                            "text_bbox": [250, 250, 520, 360],
                            "source": "こんにちは",
                            "translation": "Hello there!",
                            "font_size": 30,
                            "overflow": 0,
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        page = PageRecord(
            index=1,
            source_name="page.png",
            source_relative="page.png",
            prepared_file=str(prepared.relative_to(project.folder)),
            translated_file=str(translated.relative_to(project.folder)),
            status="translated",
        )
        project.pages = [page]
        project.save()

        source = source_text_for_rectangle(project, page, (220, 220, 560, 390))
        assert source == "こんにちは", source
        restored = clean_editor_rectangle(project, page, translated.read_bytes(), (220, 220, 560, 390))
        assert restored.startswith(b"\x89PNG")

        # Connected captions can share one detected white polygon. Cleaning only
        # the small caption must preserve the black lettering in its neighbour.
        connected_clean = Image.new("RGB", (800, 1000), (180, 80, 90))
        connected_draw = ImageDraw.Draw(connected_clean)
        connected_draw.rectangle((120, 300, 360, 620), fill=(245, 185, 185))
        connected_draw.rectangle((355, 390, 560, 540), fill=(245, 185, 185))
        connected_clean.save(work / "inpainted.png")
        connected_current = connected_clean.copy()
        current_draw = ImageDraw.Draw(connected_current)
        current_draw.rectangle((170, 380, 300, 550), fill="black")
        current_draw.rectangle((410, 425, 515, 500), fill="black")
        current_bytes_buffer = io.BytesIO()
        connected_current.save(current_bytes_buffer, "PNG")
        left_box = TextBox(
            x=120, y=300, width=241, height=321, text="Large left",
            detected_box=(170, 380, 300, 550),
            boundary_points=[[120, 300], [360, 300], [360, 620], [120, 620]],
            boundary_mode="auto",
        )
        small_box = TextBox(
            x=120, y=300, width=441, height=321, text="A sightseeing trail",
            detected_box=(410, 425, 515, 500),
            boundary_points=[
                [120, 300], [360, 300], [360, 390], [560, 390],
                [560, 540], [360, 540], [360, 620], [120, 620],
            ],
            boundary_mode="auto",
        )
        isolated = clean_editor_box(
            project, page, current_bytes_buffer.getvalue(), small_box, [left_box, small_box], gap=2
        )
        isolated_image = Image.open(io.BytesIO(isolated)).convert("RGB")
        current_pixels = connected_current.load()
        isolated_pixels = isolated_image.load()
        assert all(
            current_pixels[x, y] == isolated_pixels[x, y]
            for y in range(390, 540, 15)
            for x in range(180, 290, 15)
        ), "selected caption cleanup modified neighbouring lettering"
        assert isolated_pixels[450, 460] != current_pixels[450, 460], "selected caption was not cleaned"

        # Restore the ordinary clean page used by the remaining audit assertions.
        clean.save(work / "inpainted.png")

        audit = audit_page(project, page, {"box_repair_min_font": 14})
        assert audit.status == "pass", audit
        assert audit.box_count == 1

        from b93torii import page_review

        class GrammarResponse:
            def raise_for_status(self) -> None:
                return None

            def json(self):
                return {
                    "message": {
                        "content": json.dumps(
                            {
                                "issues": [
                                    {
                                        "index": 1,
                                        "issue": "the line is understandable but too formal for casual speech",
                                        "corrected": "Hey there!",
                                    }
                                ]
                            }
                        )
                    }
                }

        original_post = page_review.httpx.post
        page_review.httpx.post = lambda *args, **kwargs: GrammarResponse()
        try:
            grammar_audit = audit_page(
                project,
                page,
                {"box_repair_min_font": 14, "ollama_model": "fake"},
                deep_grammar=True,
            )
        finally:
            page_review.httpx.post = original_post
        assert grammar_audit.status == "warning"
        assert any("AI grammar/style review" in issue for issue in grammar_audit.issues)
        assert any("Hey there!" in issue for issue in grammar_audit.issues)

        page.text_boxes = [
            TextBox(
                x=180,
                y=220,
                width=400,
                height=160,
                text="This is is far too long for such a tiny lettering box and 日本語 remains",
                source_text="こんにちは",
                font_size=12,
            )
        ]
        base = project.folder / "edited" / "page-00001.base.png"
        base.parent.mkdir(parents=True, exist_ok=True)
        base.write_bytes(restored)
        page.edit_base_file = str(base.relative_to(project.folder))
        page.edited = True
        bad = audit_page(project, page, {"box_repair_min_font": 14})
        assert bad.status == "needs_fix", bad
        assert bad.untranslated_count == 1
        assert any("repeated word" in issue for issue in bad.issues)
        assert any("Japanese/CJK" in issue for issue in bad.issues)
        print("page self-check/editor background tests: PASS")


if __name__ == "__main__":
    main()
