from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("XDG_CONFIG_HOME", str(Path(os.environ.get("TMPDIR", "/tmp")) / "torii-audit-tree-tests"))

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from b93torii.models import PROJECTS, PageRecord, ProjectManifest, TextBox
from b93torii.page_review import describe_audit_issue
from b93torii.ui.editor_panel import EditorPanel


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_describe_audit_issue_adds_exact_region_context_and_suggestion() -> None:
    project_id = f"audit-detail-{uuid.uuid4().hex}"
    project = ProjectManifest(id=project_id, name="Audit detail", source_folder=str(Path.cwd()))
    try:
        page = PageRecord(
            index=1,
            source_name="page.png",
            source_relative="page.png",
            prepared_file="prepared/page.png",
            text_boxes=[
                TextBox(
                    x=120,
                    y=240,
                    width=180,
                    height=90,
                    source_text="気にしないで",
                    text="Please do not mind about it at all",
                    font_size=28,
                )
            ],
        )
        project.pages = [page]
        project.folder.mkdir(parents=True, exist_ok=True)
        detail = describe_audit_issue(project, page, "Box 1: too long (8 words for a 5-word space).")
        assert detail.related_indexes == [1]
        assert detail.rectangle == (120, 240, 300, 330)
        assert "8 words" in detail.finding
        assert "5 words" in detail.finding
        assert "Rewrite" in detail.suggestion
        assert detail.source_text == "気にしないで"
        assert detail.current_text == "Please do not mind about it at all"
        assert "180×90" in detail.location
    finally:
        PROJECTS._cache.pop(project_id, None)
        shutil.rmtree(project.folder, ignore_errors=True)


def test_audit_results_expand_and_focus_related_box() -> None:
    app = _app()
    project_id = f"audit-ui-{uuid.uuid4().hex}"
    project = ProjectManifest(id=project_id, name="Audit UI", source_folder=str(Path.cwd()))
    try:
        prepared = project.folder / "prepared" / "page.png"
        translated = project.folder / "translated" / "page.png"
        prepared.parent.mkdir(parents=True, exist_ok=True)
        translated.parent.mkdir(parents=True, exist_ok=True)
        image = QImage(1000, 1500, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.white)
        assert image.save(str(prepared))
        assert image.save(str(translated))

        page = PageRecord(
            index=1,
            source_name="page.png",
            source_relative="page.png",
            prepared_file="prepared/page.png",
            translated_file="translated/page.png",
            status="translated",
            audit_status="warning",
            audit_score=82,
            audit_issues=[
                "Box 1: too long (11 words for a 9-word space).",
                "Box 1: contains a dictionary-style explanation.",
            ],
            text_boxes=[
                TextBox(
                    x=250,
                    y=500,
                    width=220,
                    height=130,
                    source_text="原文",
                    text="This wording is unnecessarily long for this particular bubble",
                    font_size=30,
                )
            ],
        )
        project.pages = [page]
        project.save()

        editor = EditorPanel()
        editor.resize(1200, 760)
        editor.show()
        editor.load_page(project, page)
        app.processEvents()

        assert editor.audit_list.topLevelItemCount() == 2
        item = editor.audit_list.topLevelItem(0)
        assert item is not None
        assert item.childCount() >= 4
        assert not item.isExpanded()
        editor.audit_item_clicked(item, 0)
        app.processEvents()
        assert item.isExpanded()
        assert item.text(0).startswith("▾")
        child_text = "\n".join(item.child(i).text(0) for i in range(item.childCount()))
        assert "Finding:" in child_text
        assert "Suggested fix:" in child_text
        assert "Location:" in child_text
        assert "Source OCR: 原文" in child_text
        assert "Current English:" in child_text
        assert editor.box_list.currentRow() == 0
        assert editor.canvas.selection.x() == 250
        assert editor.canvas.selection.y() == 500
        assert editor.canvas.zoom_percent >= 100

        editor.audit_item_clicked(item, 0)
        assert not item.isExpanded()
        assert item.text(0).startswith("▸")
        editor.deleteLater()
        app.processEvents()
    finally:
        PROJECTS._cache.pop(project_id, None)
        shutil.rmtree(project.folder, ignore_errors=True)


def test_detected_box_detail_reads_saved_localisation_report() -> None:
    project_id = f"audit-report-{uuid.uuid4().hex}"
    project = ProjectManifest(id=project_id, name="Audit report", source_folder=str(Path.cwd()))
    try:
        page = PageRecord(
            index=3,
            source_name="page.png",
            source_relative="page.png",
            prepared_file="prepared/page.png",
        )
        project.pages = [page]
        work = project.folder / "translation-work" / "page-00003"
        work.mkdir(parents=True, exist_ok=True)
        (work / "localisation-report.json").write_text(
            json.dumps(
                {
                    "groups": [
                        {
                            "bbox": [50, 70, 280, 240],
                            "source": "おはよう",
                            "translation": "Good morning",
                            "font_size": 26,
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        detail = describe_audit_issue(project, page, "Detected box 1: text is too small at 10px.")
        assert detail.rectangle == (50, 70, 280, 240)
        assert detail.source_text == "おはよう"
        assert detail.current_text == "Good morning"
        assert "rendered font=26px" in detail.location
        assert "Shorten" in detail.suggestion
    finally:
        PROJECTS._cache.pop(project_id, None)
        shutil.rmtree(project.folder, ignore_errors=True)
