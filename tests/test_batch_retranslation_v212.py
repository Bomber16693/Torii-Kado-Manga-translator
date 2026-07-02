from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image


def _make_image(path: Path, colour: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (180, 260), colour).save(path)


@pytest.fixture()
def isolated_projects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import b93torii.models as models

    root = tmp_path / "projects"
    root.mkdir()
    monkeypatch.setattr(models, "PROJECTS_ROOT", root)
    models.PROJECTS._cache.clear()
    yield root
    models.PROJECTS._cache.clear()


class ColourProcess:
    cancelled = False

    def __init__(self, colours: list[tuple[int, int, int]]) -> None:
        self.colours = list(colours)
        self.calls = 0
        self.contexts: list[str] = []

    def run(self, *, output_dir: Path, context: str, **_kwargs):
        colour = self.colours[min(self.calls, len(self.colours) - 1)]
        self.calls += 1
        self.contexts.append(context)
        output_dir.mkdir(parents=True, exist_ok=True)
        destination = output_dir / "page-00001.png"
        Image.new("RGB", (180, 260), colour).save(destination)
        return [destination]


def _create_project(tmp_path: Path):
    from b93torii.project_service import create_project_from_source

    source = tmp_path / "source"
    for index, colour in enumerate(((220, 20, 20), (20, 220, 20), (20, 20, 220)), 1):
        _make_image(source / f"{index:03d}.png", colour)
    return create_project_from_source(
        source,
        name="Batch retranslation",
        target_language_code="ENG",
        target_language_name="English",
        context="Dara is a mysterious local spirit.",
        glossary="ダラさん = Dara-san\n立入禁止 = Keep Out",
        prompt="Use natural conversational English.",
        bubbles_only=False,
        clean_only=False,
        pdf_dpi=120,
    )


def test_selected_retranslation_only_replaces_selected_page_and_archives_edits(
    tmp_path: Path,
    isolated_projects,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b93torii.project_service as service
    from b93torii.models import TextBox

    monkeypatch.setattr(service, "translation_preflight", lambda *_args, **_kwargs: ["ready"])
    project = _create_project(tmp_path)
    initial = ColourProcess([(100, 100, 100), (110, 110, 110), (120, 120, 120)])
    service.translate_project(project, {}, initial)

    before = {
        page.index: project.path_for(page.translated_file).read_bytes()  # type: ignore[union-attr]
        for page in project.pages
    }
    page_two = project.pages[1]
    old_automatic = project.path_for(page_two.translated_file)
    assert old_automatic
    edited_payload = old_automatic.read_bytes()
    service.save_page_edit(
        project,
        page_two,
        edited_payload,
        edited_payload,
        [TextBox(x=10, y=20, width=80, height=50, text="Manual wording")],
    )
    assert page_two.edited and page_two.reviewed

    selected = ColourProcess([(9, 8, 7)])
    result = service.translate_project(
        project,
        {},
        selected,
        page_indexes=[2],
        force_retranslate=True,
        scope_name="selected",
        rebuild_after=False,
    )

    assert selected.calls == 1
    assert result.path_for(result.pages[0].translated_file).read_bytes() == before[1]  # type: ignore[union-attr]
    assert result.path_for(result.pages[2].translated_file).read_bytes() == before[3]  # type: ignore[union-attr]
    with Image.open(result.path_for(result.pages[1].translated_file)) as image:  # type: ignore[arg-type]
        assert image.getpixel((0, 0)) == (9, 8, 7)

    page_two = result.pages[1]
    assert not page_two.edited
    assert not page_two.reviewed
    assert page_two.edited_file == ""
    assert page_two.edit_base_file == ""
    assert page_two.text_boxes == []
    assert result.exports_dirty
    assert "ZIP/PDF exports are marked for rebuild" in result.message

    histories = sorted((result.folder / "retranslation-history" / "page-00002").glob("*/page-state.json"))
    assert histories
    archived = json.loads(histories[-1].read_text(encoding="utf-8"))
    assert archived["page"]["edited"] is True
    assert archived["page"]["text_boxes"][0]["text"] == "Manual wording"
    assert (histories[-1].parent / "automatic.png").exists()
    assert (histories[-1].parent / "corrected.png").exists()


def test_retranslate_all_processes_every_included_page_and_uses_glossary(
    tmp_path: Path,
    isolated_projects,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b93torii.project_service as service

    monkeypatch.setattr(service, "translation_preflight", lambda *_args, **_kwargs: ["ready"])
    project = _create_project(tmp_path)
    service.translate_project(project, {}, ColourProcess([(1, 1, 1)] * 3))
    process = ColourProcess([(2, 2, 2)] * 3)
    result = service.translate_project(
        project,
        {},
        process,
        force_retranslate=True,
        scope_name="included",
        rebuild_after=True,
    )
    assert process.calls == 3
    assert all("Dara is a mysterious local spirit." in context for context in process.contexts)
    assert all("ダラさん = Dara-san" in context for context in process.contexts)
    assert result.status == "complete"
    assert result.exports and not result.exports_dirty


def test_old_manifest_without_glossary_still_loads(tmp_path: Path, isolated_projects) -> None:
    import b93torii.models as models

    folder = isolated_projects / "legacy"
    folder.mkdir()
    manifest = folder / "project.json"
    manifest.write_text(
        json.dumps(
            {
                "id": "legacy",
                "name": "Legacy",
                "source_folder": "",
                "context": "Old context",
                "prompt": "Old prompt",
                "pages": [],
            }
        ),
        encoding="utf-8",
    )
    project = models.ProjectManifest.load(manifest)
    assert project.glossary == ""
