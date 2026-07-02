from __future__ import annotations

import os
import tempfile
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw


def make_page(path: Path, label: str, size=(720, 1000)) -> None:
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((70, 80, 650, 920), outline="black", width=8)
    draw.ellipse((150, 160, 570, 390), outline="black", width=6)
    draw.text((270, 250), label, fill="black")
    image.save(path)


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        os.environ["B93_TORII_DATA_ROOT"] = str(root / "data")
        source = root / "source"
        (source / "Chapter 1").mkdir(parents=True)
        make_page(source / "Chapter 1" / "1.png", "ONE")
        make_page(source / "Chapter 1" / "2.jpg", "TWO")
        archive_source = root / "archive-pages"
        archive_source.mkdir()
        make_page(archive_source / "3.png", "THREE")
        with zipfile.ZipFile(source / "Chapter 1" / "bonus.cbz", "w") as archive:
            archive.write(archive_source / "3.png", "3.png")

        from b93torii.archive import prepare_sources
        from b93torii.imaging import inpaint_bytes, render_text_boxes
        from b93torii.models import PROJECTS, TextBox
        from b93torii.project_service import rebuild_exports, save_page_edit

        project = PROJECTS.create(
            "Smoke Manga",
            str(source),
            target_language_code="ENG",
            target_language_name="English",
        )
        prepared = prepare_sources(source, project.folder, dpi=120)
        assert len(prepared) == 3, prepared
        from b93torii.models import PageRecord

        project.pages = [
            PageRecord(
                index=index,
                source_name=Path(source_name).name,
                source_relative=source_name,
                prepared_file=str(path.relative_to(project.folder)),
                translated_file=str(path.relative_to(project.folder)),
                status="translated",
            )
            for index, (path, source_name) in enumerate(prepared, 1)
        ]
        project.status = "complete"
        project.save()

        base = project.final_path(project.pages[0])
        assert base
        mask = Image.new("L", Image.open(base).size, 0)
        ImageDraw.Draw(mask).rectangle((260, 230, 430, 310), fill=255)
        mask_path = root / "mask.png"
        mask.save(mask_path)
        erased = inpaint_bytes(base.read_bytes(), mask_path.read_bytes())
        boxes = [TextBox(x=190, y=220, width=340, height=120, text="Translated text", font_size=34)]
        final = render_text_boxes(erased, boxes)
        edited = save_page_edit(project, project.pages[0], erased, final, boxes)
        assert edited.exists()
        assert project.pages[0].edited
        exports = rebuild_exports(project)
        assert len(exports) == 2 and all(path.exists() for path in exports)
        reloaded = PROJECTS.get(project.id, refresh=True)
        assert reloaded and len(reloaded.pages) == 3 and reloaded.pages[0].text_boxes[0].text == "Translated text"
        print("CORE_SMOKE_PASS")
        print(f"pages={len(reloaded.pages)} exports={len(exports)}")


if __name__ == "__main__":
    main()
