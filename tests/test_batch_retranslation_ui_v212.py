from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PIL import Image
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_batch_retranslation_controls_and_shortcuts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import b93torii.models as models
    from b93torii.models import PageRecord, ProjectManifest
    from b93torii.ui.main_window import ProjectPage

    root = tmp_path / "projects"
    root.mkdir()
    monkeypatch.setattr(models, "PROJECTS_ROOT", root)
    models.PROJECTS._cache.clear()

    project = ProjectManifest(id="batch-ui", name="Batch UI", source_folder="")
    prepared = project.folder / "prepared" / "page.png"
    translated = project.folder / "translated" / "page.png"
    thumbnail = project.folder / "thumbnails" / "page.jpg"
    for path in (prepared, translated, thumbnail):
        path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (160, 240), "white").save(prepared)
    Image.new("RGB", (160, 240), "gray").save(translated)
    Image.new("RGB", (80, 120), "gray").save(thumbnail)
    project.pages = [
        PageRecord(
            index=1,
            source_name="page.png",
            source_relative="page.png",
            prepared_file="prepared/page.png",
            translated_file="translated/page.png",
            thumbnail_file="thumbnails/page.jpg",
            status="translated",
        )
    ]
    project.status = "complete"
    project.progress = 100
    project.save()

    app = _app()
    page = ProjectPage(QThreadPool.globalInstance(), lambda: {})
    page.resize(1200, 800)
    page.show()
    page.set_project(project)
    app.processEvents()

    assert page.retranslate_selected_button.isEnabled()
    assert page.retranslate_all_button.isEnabled()
    assert not page.translate_button.isEnabled()
    assert page.retranslate_selected_shortcut.key().toString() == "Ctrl+R"
    assert page.retranslate_all_shortcut.key().toString() == "Ctrl+Shift+R"
    assert page.translation_guide_button.isEnabled()
    page.close()
    models.PROJECTS._cache.clear()


def test_project_translation_guide_dialog_round_trip() -> None:
    from b93torii.ui.dialogs import ProjectTranslationGuideDialog

    app = _app()
    dialog = ProjectTranslationGuideDialog("Context", "Name = Fixed", "Natural English")
    values = dialog.values()
    assert values == {
        "context": "Context",
        "glossary": "Name = Fixed",
        "prompt": "Natural English",
    }
    dialog.close()
    app.processEvents()
