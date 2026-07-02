from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

import fitz
from PIL import Image

import b93torii.models as models
from b93torii.models import PageRecord, ProjectManifest
from b93torii.project_service import exports_are_current, rebuild_exports, save_page_edit


def png_bytes(colour: tuple[int, int, int]) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (120, 160), colour).save(output, "PNG")
    return output.getvalue()


def centre_colour(image: Image.Image) -> tuple[int, int, int]:
    rgb = image.convert("RGB")
    return rgb.getpixel((rgb.width // 2, rgb.height // 2))


def main() -> None:
    original_root = models.PROJECTS_ROOT
    with tempfile.TemporaryDirectory(prefix="torii-export-test-") as temporary:
        models.PROJECTS_ROOT = Path(temporary)
        try:
            project = ProjectManifest(id="export-test", name="Export Test", source_folder=str(temporary))
            project.folder.mkdir(parents=True, exist_ok=True)
            translated = project.folder / "translated" / "page-00001.png"
            translated.parent.mkdir(parents=True, exist_ok=True)
            translated.write_bytes(png_bytes((220, 30, 30)))
            page = PageRecord(
                index=1,
                source_name="page.png",
                source_relative="page.png",
                prepared_file="translated/page-00001.png",
                translated_file="translated/page-00001.png",
                status="translated",
            )
            project.pages = [page]
            project.save()

            rebuild_exports(project)
            assert exports_are_current(project)

            corrected = png_bytes((25, 90, 230))
            save_page_edit(project, page, corrected, corrected, [])
            assert page.edited and page.edited_file
            assert project.exports_dirty is True
            assert not exports_are_current(project)

            rebuild_exports(project)
            assert exports_are_current(project)

            zip_path = project.path_for(project.exports[0])
            pdf_path = project.path_for(project.exports[1])
            assert zip_path and pdf_path

            with zipfile.ZipFile(zip_path) as archive:
                with archive.open("page-00001.png") as handle:
                    exported_zip = Image.open(io.BytesIO(handle.read()))
                    colour = centre_colour(exported_zip)
                    assert colour[2] > 180 and colour[0] < 80, colour

            document = fitz.open(pdf_path)
            try:
                pixmap = document[0].get_pixmap(alpha=False)
                exported_pdf = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                colour = centre_colour(exported_pdf)
                assert colour[2] > 150 and colour[0] < 110, colour
            finally:
                document.close()

            print("corrected page precedence and ZIP/PDF export freshness: PASS")
        finally:
            models.PROJECTS_ROOT = original_root


if __name__ == "__main__":
    main()
