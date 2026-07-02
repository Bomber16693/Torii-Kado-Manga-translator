from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from PIL import Image


def _make_image(path: Path, colour: tuple[int, int, int], size: tuple[int, int] = (180, 260)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, colour).save(path, quality=92)


@pytest.fixture()
def isolated_projects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import b93torii.models as models

    root = tmp_path / "projects"
    root.mkdir()
    monkeypatch.setattr(models, "PROJECTS_ROOT", root)
    models.PROJECTS._cache.clear()
    yield root
    models.PROJECTS._cache.clear()


def _create_project(source: Path):
    from b93torii.project_service import create_project_from_source

    return create_project_from_source(
        source,
        name="Lifecycle Manga",
        target_language_code="ENG",
        target_language_name="English",
        context="Two characters are investigating a shrine.",
        prompt="Keep dialogue natural.",
        bubbles_only=False,
        clean_only=False,
        pdf_dpi=120,
    )


def test_fast_jpeg_import_and_backend_png(tmp_path: Path, isolated_projects) -> None:
    from b93torii.archive import image_to_backend_png

    source = tmp_path / "source"
    _make_image(source / "001.jpg", (220, 210, 200), (1350, 1920))
    project = _create_project(source)

    assert len(project.pages) == 1
    prepared = project.path_for(project.pages[0].prepared_file)
    thumbnail = project.path_for(project.pages[0].thumbnail_file)
    assert prepared and prepared.suffix.lower() == ".jpg"
    assert thumbnail and thumbnail.exists()

    backend_png = image_to_backend_png(prepared, tmp_path / "backend.png")
    assert backend_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(backend_png) as image:
        assert image.size == (1350, 1920)


def test_direct_cbz_import_and_safe_zip_paths(tmp_path: Path, isolated_projects) -> None:
    from b93torii.archive import safe_extract_zip

    image_a = tmp_path / "a.jpg"
    image_b = tmp_path / "b.png"
    _make_image(image_a, (255, 0, 0))
    _make_image(image_b, (0, 255, 0))
    archive = tmp_path / "volume.cbz"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.write(image_b, "chapter/10.png")
        handle.write(image_a, "chapter/2.jpg")
        handle.writestr("../escape.txt", b"unsafe")

    extracted = safe_extract_zip(archive, tmp_path / "safe")
    assert not (tmp_path / "escape.txt").exists()
    assert len(extracted) == 2

    project = _create_project(archive)
    assert len(project.pages) == 2
    assert [page.source_name for page in project.pages] == ["2.jpg", "10.png"]
    assert all(project.path_for(page.thumbnail_file).exists() for page in project.pages)


def test_zip_export_contains_real_png_bytes(tmp_path: Path) -> None:
    from b93torii.archive import images_to_zip

    jpeg = tmp_path / "page.jpg"
    _make_image(jpeg, (25, 50, 75))
    output = images_to_zip([jpeg], tmp_path / "book.zip")
    with zipfile.ZipFile(output) as archive:
        payload = archive.read("page-00001.png")
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    with Image.open(io.BytesIO(payload)) as image:
        assert image.size == (180, 260)


class _FakeTranslationProcess:
    def __init__(self, fail_calls: set[int] | None = None) -> None:
        self.cancelled = False
        self.calls = 0
        self.fail_calls = set(fail_calls or set())

    def run(self, *, input_dir: Path, output_dir: Path, **_kwargs):
        self.calls += 1
        if self.calls in self.fail_calls:
            raise RuntimeError(f"simulated page failure {self.calls}")
        source = input_dir / "page-00001.png"
        output_dir.mkdir(parents=True, exist_ok=True)
        destination = output_dir / "page-00001.png"
        destination.write_bytes(source.read_bytes())
        return [destination]


def test_translation_failure_retry_and_exports(
    tmp_path: Path,
    isolated_projects,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b93torii.project_service as service

    source = tmp_path / "source"
    for index, colour in enumerate(((200, 10, 10), (10, 200, 10), (10, 10, 200)), 1):
        _make_image(source / f"{index:03d}.jpg", colour)
    project = _create_project(source)
    monkeypatch.setattr(service, "translation_preflight", lambda *_args, **_kwargs: ["ready"])

    first = _FakeTranslationProcess({2})
    progress: list[tuple[int, str]] = []
    result = service.translate_project(project, {}, first, lambda value, message: progress.append((value, message)))
    assert result.status == "partial"
    assert first.calls == 3
    assert [page.status for page in result.pages].count("failed") == 1
    assert sum(bool(page.translated_file) for page in result.pages) == 2
    assert len(result.exports) == 2
    assert all(result.path_for(path).exists() for path in result.exports)

    retry = _FakeTranslationProcess()
    result = service.translate_project(result, {}, retry)
    assert retry.calls == 1, "Only the previously failed page should be retried"
    assert result.status == "complete"
    assert all(page.status == "translated" for page in result.pages)
    assert all(result.path_for(page.translated_file).exists() for page in result.pages)
    assert not result.exports_dirty


def test_skip_remove_edit_restore_lifecycle(
    tmp_path: Path,
    isolated_projects,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b93torii.project_service as service
    from b93torii.models import TextBox

    source = tmp_path / "source"
    for index in range(1, 5):
        _make_image(source / f"{index:03d}.jpg", (index * 40, 30, 30))
    project = _create_project(source)
    monkeypatch.setattr(service, "translation_preflight", lambda *_args, **_kwargs: ["ready"])
    service.translate_project(project, {}, _FakeTranslationProcess())

    assert service.set_pages_skipped(project, [2], True) == 1
    assert project.pages[1].skipped
    exports = service.rebuild_exports(project)
    assert len(exports) == 2

    page = project.pages[0]
    base = project.final_path(page)
    assert base
    payload = base.read_bytes()
    box = TextBox(x=10, y=10, width=100, height=50, text="Edited")
    service.autosave_page_edit(project, page, payload, payload, [box])
    assert page.edited and not page.reviewed
    service.save_page_edit(project, page, payload, payload, [box])
    assert page.reviewed and page.revision == 1
    service.restore_automatic_page(project, page)
    assert not page.edited and not page.edited_file

    assert service.remove_pages(project, [4]) == 1
    assert len(project.pages) == 3
    assert all(page.index != 4 for page in project.pages)


def test_cancel_is_reported_before_page_processing(
    tmp_path: Path,
    isolated_projects,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b93torii.project_service as service

    source = tmp_path / "source"
    _make_image(source / "1.jpg", (30, 60, 90))
    project = _create_project(source)
    monkeypatch.setattr(service, "translation_preflight", lambda *_args, **_kwargs: ["ready"])
    process = _FakeTranslationProcess()
    process.cancelled = True
    with pytest.raises(service.ProjectError, match="cancelled"):
        service.translate_project(project, {}, process)


def _make_fake_backend(root: Path, *, slow: bool = False) -> Path:
    package = root / "manga_translator"
    detection = package / "detection"
    package.mkdir(parents=True)
    detection.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "config.py").write_text(
        "class Detector:\n    default = 'default'\n",
        encoding="utf-8",
    )
    (detection / "__init__.py").write_text(
        "def get_detector(value):\n    return {'detector': value}\n",
        encoding="utf-8",
    )
    sleep_line = "import time; time.sleep(1)\n" if slow else ""
    (package / "__main__.py").write_text(
        "from pathlib import Path\n"
        "import shutil, sys\n"
        + sleep_line
        + "args=sys.argv[1:]\n"
        "src=Path(args[args.index('-i')+1])\n"
        "dst=Path(args[args.index('-o')+1]); dst.mkdir(parents=True, exist_ok=True)\n"
        "print('Loading model', flush=True)\n"
        "print('Detecting text', flush=True)\n"
        "print('OCR complete', flush=True)\n"
        "print('Translating regions', flush=True)\n"
        "print('Inpainting', flush=True)\n"
        "print('Rendering', flush=True)\n"
        "for p in sorted(src.glob('page-*.png')): shutil.copy2(p, dst / p.name)\n"
        "print('Output written', flush=True)\n",
        encoding="utf-8",
    )
    return root


def test_translation_process_subprocess_config_and_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import b93torii.translator as translator

    backend = _make_fake_backend(tmp_path / "backend")
    monkeypatch.setattr(translator, "find_backend", lambda _settings: backend)
    monkeypatch.setattr(translator, "ensure_backend_compatibility", lambda _backend: [])
    monkeypatch.setattr(translator, "discover_comic_font", lambda _requested: "")
    monkeypatch.setattr(translator, "resolve_hardware_mode", lambda _settings: "cpu")

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    _make_image(input_dir / "page-00001.png", (120, 90, 60), (400, 600))
    progress: list[tuple[int, str]] = []
    process = translator.TranslationProcess()
    outputs = process.run(
        input_dir=input_dir,
        output_dir=tmp_path / "output",
        work_dir=tmp_path / "work",
        settings={"translation_quality": "stable", "ollama_model": "mock-model"},
        target_lang="ENG",
        clean_only=False,
        prompt="Keep the speaker informal.",
        context="The scene is at a shrine.",
        on_progress=lambda value, message: progress.append((value, message)),
    )
    assert len(outputs) == 1 and outputs[0].exists()
    assert outputs[0].read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    values = [value for value, _message in progress]
    assert max(values) >= 96
    assert values == sorted(values)
    config = (tmp_path / "work" / "backend-config.json").read_text(encoding="utf-8")
    guidance = (tmp_path / "work" / "local-llm-config.yml").read_text(encoding="utf-8")
    assert '"target_lang": "ENG"' in config
    assert "Keep the speaker informal" in guidance
    assert "The scene is at a shrine" in guidance
    engine = (tmp_path / "work" / "translation-engine.json").read_text(encoding="utf-8")
    assert '"external_runtime": false' in engine


def test_translation_preflight_accepts_complete_backend_and_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    import b93torii.translator as translator

    backend = _make_fake_backend(tmp_path / "backend")
    monkeypatch.setattr(translator, "find_backend", lambda _settings: backend)
    monkeypatch.setattr(translator, "ensure_backend_compatibility", lambda _backend: [])

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"models": [{"name": "model-a:latest"}]}

    monkeypatch.setattr(httpx, "get", lambda *_args, **_kwargs: Response())
    messages = translator.translation_preflight({"ollama_model": "model-a"})
    assert any("detector" in message.casefold() or "pytorch" in message.casefold() for message in messages)
    assert any("model-a" in message for message in messages)
