from __future__ import annotations

from pathlib import Path

from PIL import Image

from b93torii.quality_audit import ArtifactAudit
from b93torii.quality_profile import apply_quality_profile
from b93torii.translator import promote_raw_outputs


def test_legacy_repaired_settings_are_forced_to_raw() -> None:
    settings, _profile = apply_quality_profile(
        {
            "translation_quality": "advanced",
            "output_render_mode": "repaired",
            "box_aware_repair": True,
            "box_repair_retranslate": True,
            "quality_auto_fix_attempts": 2,
        },
        "cuda",
    )
    assert settings["output_render_mode"] == "raw"
    assert settings["box_aware_repair"] is False
    assert settings["box_repair_retranslate"] is False
    assert settings["quality_auto_fix_attempts"] == 0


def test_raw_png_is_promoted_byte_for_byte(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    final = tmp_path / "final"
    raw.mkdir()
    source = raw / "result.png"
    image = Image.new("RGB", (67, 89), (250, 250, 250))
    image.putpixel((12, 34), (7, 11, 13))
    image.save(source, compress_level=9)
    payload = source.read_bytes()
    outputs = promote_raw_outputs(raw, final, expected_count=1)
    assert len(outputs) == 1
    assert outputs[0].read_bytes() == payload


def test_project_translation_never_runs_automatic_fix(tmp_path: Path, monkeypatch) -> None:
    import b93torii.models as models
    import b93torii.project_service as service

    project_root = tmp_path / "projects"
    project_root.mkdir()
    monkeypatch.setattr(models, "PROJECTS_ROOT", project_root)
    models.PROJECTS._cache.clear()

    source_folder = tmp_path / "source"
    source_folder.mkdir()
    source = source_folder / "001.png"
    Image.new("RGB", (160, 240), "white").save(source)
    project = service.create_project_from_source(
        source_folder,
        name="Raw pipeline",
        target_language_code="ENG",
        target_language_name="English",
        context="",
        prompt="",
        bubbles_only=False,
        clean_only=False,
        pdf_dpi=120,
    )

    monkeypatch.setattr(service, "translation_preflight", lambda *_args, **_kwargs: ["ready"])
    monkeypatch.setattr(
        service,
        "audit_translation_artifacts",
        lambda **_kwargs: ArtifactAudit(status="needs_fix", score=20, issues=["Manual review required."]),
    )

    called = {"fix": False}
    import b93torii.page_review as page_review

    def forbidden_fix(*_args, **_kwargs):
        called["fix"] = True
        raise AssertionError("automatic FIX must not run")

    monkeypatch.setattr(page_review, "fix_page", forbidden_fix)

    class RawProcess:
        cancelled = False

        def run(self, *, input_dir: Path, output_dir: Path, **_kwargs):
            output_dir.mkdir(parents=True, exist_ok=True)
            output = output_dir / "page-00001.png"
            output.write_bytes((input_dir / "page-00001.png").read_bytes())
            return [output]

    result = service.translate_project(project, {}, RawProcess())
    page = result.pages[0]
    assert called["fix"] is False
    assert page.audit_status == "needs_fix"
    assert page.edited is False
    translated = result.path_for(page.translated_file)
    assert translated and translated.exists()
