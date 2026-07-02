from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Iterable

from PIL import Image

from .archive import image_to_backend_png, images_to_pdf, images_to_zip, is_supported_source, make_thumbnail, prepare_sources
from .context_memory import StoryMemory, memory_path
from .models import PROJECTS, PageRecord, ProjectManifest, TextBox, utc_now
from .quality_audit import audit_translation_artifacts
from .translator import TranslationProcess, translation_preflight


def export_signature(project: ProjectManifest) -> str:
    """Return a cheap but reliable signature for the pages currently exported.

    It includes page order, skip state, the chosen final file (corrected pages
    take precedence), file size and nanosecond modification time.  This catches
    autosaves as well as formal revisions without hashing hundreds of full-size
    manga images every time the user clicks an export link.
    """

    records: list[str] = []
    for page in sorted(project.pages, key=lambda item: item.index):
        if page.skipped:
            records.append(f"{page.index}|skipped")
            continue
        path = project.final_path(page)
        if not path:
            records.append(f"{page.index}|missing")
            continue
        try:
            stat = path.stat()
            relative = path.resolve().relative_to(project.folder.resolve())
            records.append(f"{page.index}|{relative.as_posix()}|{stat.st_size}|{stat.st_mtime_ns}")
        except (OSError, ValueError):
            records.append(f"{page.index}|{path.name}|unreadable")
    return hashlib.sha256("\n".join(records).encode("utf-8")).hexdigest()


def exports_are_current(project: ProjectManifest) -> bool:
    if project.exports_dirty or not project.exports or not project.exports_signature:
        return False
    for relative in project.exports:
        path = project.path_for(relative)
        if not path or not path.exists():
            return False
    return project.exports_signature == export_signature(project)


def mark_exports_dirty(project: ProjectManifest) -> None:
    project.exports_dirty = True


class ProjectError(RuntimeError):
    pass


def create_project_from_source(
    source_folder: Path,
    *,
    name: str,
    target_language_code: str,
    target_language_name: str,
    context: str,
    glossary: str = "",
    prompt: str = "",
    bubbles_only: bool,
    clean_only: bool,
    pdf_dpi: int,
    on_progress: Callable[[int, str], None] | None = None,
) -> ProjectManifest:
    source_folder = source_folder.expanduser().resolve()
    if not is_supported_source(source_folder):
        raise ProjectError(
            "The selected manga source no longer exists or is unsupported. "
            "Choose a folder, image, PDF, ZIP, CBZ, RAR or CBR file."
        )
    project = PROJECTS.create(
        name,
        str(source_folder),
        target_language_code=target_language_code,
        target_language_name=target_language_name,
        context=context,
        glossary=glossary,
        prompt=prompt,
        bubbles_only=bubbles_only,
        clean_only=clean_only,
    )
    try:
        project.status = "importing"
        project.progress = 1
        project.message = "Scanning the manga source…"
        project.save()
        if on_progress:
            on_progress(1, project.message)
        prepared = prepare_sources(source_folder, project.folder, dpi=pdf_dpi)

        if not prepared:
            raise ProjectError("No supported manga pages were found. Use PNG, JPG, WEBP, PDF, ZIP, CBZ, RAR or CBR files.")
        project.pages = []
        thumbnail_size = (260, 380)
        total_pages = len(prepared)
        for index, (path, source_name) in enumerate(prepared, 1):
            thumb = project.folder / "thumbnails" / f"page-{index:05d}.jpg"
            make_thumbnail(path, thumb, thumbnail_size)
            project.pages.append(
                PageRecord(
                    index=index,
                    source_name=Path(source_name).name,
                    source_relative=source_name,
                    prepared_file=str(path.relative_to(project.folder)),
                    thumbnail_file=str(thumb.relative_to(project.folder)),
                    status="ready",
                )
            )
            if index == total_pages or index % 12 == 0:
                project.progress = max(1, min(3, int((index / max(1, total_pages)) * 3)))
                project.message = f"Preparing page thumbnails… {index}/{total_pages}"
                project.save()
                if on_progress:
                    on_progress(project.progress, project.message)
        project.status = "ready"
        project.progress = 3
        project.message = f"Imported {len(project.pages)} page(s)."
        project.save()
        if on_progress:
            on_progress(3, project.message)
        return project
    except Exception:
        PROJECTS.delete(project.id)
        raise


def create_project_from_folder(
    source_folder: Path,
    **kwargs,
) -> ProjectManifest:
    """Backward-compatible alias for older callers and saved test scripts."""
    return create_project_from_source(source_folder, **kwargs)


def _project_translation_context(project: ProjectManifest) -> str:
    sections: list[str] = []
    if project.context.strip():
        sections.append(project.context.strip())
    if project.glossary.strip():
        sections.append(
            "Required names and terminology. Preserve these spellings and meanings exactly:\n"
            + project.glossary.strip()
        )
    return "\n\n".join(sections)


def _refresh_story_memory_from_project(project: ProjectManifest, memory: StoryMemory) -> None:
    """Recover page-indexed continuity from every existing translation sidecar.

    This makes continuity reliable for old projects and selected-page retranslations.
    The current page will later receive only entries from lower page numbers, so a
    later chapter can never leak backwards into an earlier scene.
    """
    for page in sorted(project.pages, key=lambda item: item.index):
        work = project.folder / "translation-work" / f"page-{page.index:05d}"
        report = work / "localisation-report.json"
        metadata = work / "regions.json"
        if report.exists() or metadata.exists():
            memory.record_page(page.index, report, metadata)


def _archive_page_before_retranslation(project: ProjectManifest, page: PageRecord) -> Path | None:
    """Keep the prior automatic render and manual correction state recoverable.

    Retranslation is intentionally destructive to the active corrected page so the
    newly translated raw render becomes visible immediately.  The previous files
    and page metadata are copied into a timestamped history folder first.
    """

    file_fields = {
        "automatic": page.translated_file,
        "corrected": page.edited_file,
        "edit-base": page.edit_base_file,
    }
    existing = {
        label: project.path_for(relative)
        for label, relative in file_fields.items()
        if relative
    }
    existing = {label: path for label, path in existing.items() if path and path.exists()}
    if not existing and not page.text_boxes and not page.reviewed:
        return None

    token = utc_now().replace(":", "-").replace("+", "_") + "-" + uuid.uuid4().hex[:8]
    history = project.folder / "retranslation-history" / f"page-{page.index:05d}" / token
    history.mkdir(parents=True, exist_ok=True)
    for label, source in existing.items():
        suffix = source.suffix or ".png"
        shutil.copy2(source, history / f"{label}{suffix}")
    (history / "page-state.json").write_text(
        json.dumps({"archived_at": utc_now(), "page": asdict(page)}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return history


def _clear_active_manual_correction(project: ProjectManifest, page: PageRecord) -> None:
    for relative in (page.edited_file, page.edit_base_file):
        path = project.path_for(relative)
        if path and path.exists():
            try:
                path.unlink()
            except OSError:
                pass
    page.edited_file = ""
    page.edit_base_file = ""
    page.edited = False
    page.reviewed = False
    page.text_boxes = []
    page.revision = 0


def translate_project(
    project: ProjectManifest,
    settings: dict,
    process: TranslationProcess,
    on_progress: Callable[[int, str], None] | None = None,
    *,
    page_indexes: Iterable[int] | None = None,
    force_retranslate: bool = False,
    scope_name: str = "included",
    rebuild_after: bool = True,
) -> ProjectManifest:
    selected = {int(index) for index in page_indexes} if page_indexes is not None else None
    scoped_pages = [
        page for page in project.pages
        if not page.skipped and (selected is None or page.index in selected)
    ]
    if not scoped_pages:
        if selected is not None:
            raise ProjectError("None of the selected pages are included. Include at least one selected page before translating.")
        raise ProjectError("Every page in this project is skipped. Include at least one page before translating.")

    queued_pages: list[PageRecord] = []
    for page in scoped_pages:
        existing = project.path_for(page.translated_file)
        needs_retry = page.status == "failed" or not existing or not existing.exists()
        if force_retranslate or needs_retry:
            queued_pages.append(page)

    queued_pages.sort(key=lambda item: item.index)

    if not queued_pages:
        project.message = "Every page in this translation scope already has an automatic translation."
        project.progress = 100
        project.save()
        return project

    try:
        preflight_messages = translation_preflight(settings, clean_only=project.clean_only)
    except Exception as exc:
        raise ProjectError(str(exc)) from exc
    if on_progress:
        on_progress(2, preflight_messages[-1] if preflight_messages else "Translation preflight passed.")

    project.status = "translating"
    project.progress = 4
    project.error = ""
    project.message = f"Starting {scope_name} page translation…"
    for page in project.pages:
        if page.skipped:
            page.status = "skipped"
    project.save()

    effective_settings = dict(settings)
    effective_settings["bubbles_only"] = project.bubbles_only
    effective_settings["target_language_code"] = project.target_language_code
    effective_settings["target_language_name"] = project.target_language_name
    translated_dir = project.folder / "translated"
    work_root = project.folder / "translation-work"
    page_input = work_root / "current-page-input"
    thumbnail_size = (int(settings.get("thumbnail_width", 260)), int(settings.get("thumbnail_height", 380)))
    translated_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    story_path = memory_path(project.folder)
    story_memory = StoryMemory.load(story_path)
    _refresh_story_memory_from_project(project, story_memory)
    try:
        story_memory.save(story_path)
    except OSError:
        pass
    project_context = _project_translation_context(project)

    total = len(queued_pages)
    completed = 0
    failed = 0
    for active_position, page in enumerate(queued_pages, 1):
        if process.cancelled:
            raise ProjectError("Translation was cancelled.")

        source = project.path_for(page.prepared_file)
        if not source or not source.exists():
            page.status = "failed"
            page.error = "The prepared source page is missing."
            failed += 1
            project.save()
            continue

        page.status = "translating"
        page.error = ""
        project.message = f"Translating {scope_name} page {active_position} of {total} (project page {page.index})…"
        project.save()
        if on_progress:
            on_progress(max(4, int(((active_position - 1) / total) * 100)), project.message)

        try:
            if page_input.exists():
                shutil.rmtree(page_input, ignore_errors=True)
            page_input.mkdir(parents=True, exist_ok=True)
            image_to_backend_png(source, page_input / "page-00001.png")
            page_work = work_root / f"page-{page.index:05d}"
            page_output = page_work / "backend-result"
            if page_output.exists():
                shutil.rmtree(page_output, ignore_errors=True)

            def page_progress(value: int, message: str) -> None:
                overall = int((((active_position - 1) + (max(0, min(100, value)) / 100.0)) / total) * 100)
                if on_progress:
                    on_progress(max(4, min(99, overall)), f"Page {active_position}/{total}: {message}")

            outputs = process.run(
                input_dir=page_input,
                output_dir=page_output,
                work_dir=page_work,
                settings=effective_settings,
                target_lang=project.target_language_code,
                clean_only=project.clean_only,
                prompt=project.prompt,
                context=story_memory.build_context(
                    project_context,
                    current_page=page.index,
                    max_chars=int(settings.get("story_context_max_chars", 7600) or 7600),
                    previous_page_limit=int(settings.get("story_context_previous_pages", 10) or 10),
                ),
                on_progress=page_progress,
            )
            if not outputs:
                raise ProjectError("The backend produced no image for this page.")

            destination = translated_dir / f"page-{page.index:05d}.png"
            if force_retranslate:
                _archive_page_before_retranslation(project, page)
            shutil.copy2(outputs[0], destination)
            page.translated_file = str(destination.relative_to(project.folder))
            if force_retranslate:
                _clear_active_manual_correction(project, page)
            mark_exports_dirty(project)
            page.status = "translated"

            try:
                with Image.open(destination) as audited_image:
                    audited_size = audited_image.size
                automatic_audit = audit_translation_artifacts(
                    metadata_path=page_work / "regions.json",
                    report_path=page_work / "localisation-report.json",
                    minimum_font=max(8, int(settings.get("page_review_min_font", settings.get("box_repair_min_font", 14)))),
                    target_language=project.target_language_name,
                    target_code=project.target_language_code,
                    image_size=audited_size,
                )
                page.audit_status = automatic_audit.status
                page.audit_score = automatic_audit.score
                page.audit_issues = list(automatic_audit.issues)
                page.audit_checked_at = utc_now()
            except Exception as audit_error:
                page.audit_status = "warning"
                page.audit_score = 70
                page.audit_issues = [f"Automatic page quality check could not run: {audit_error}"]
                page.audit_checked_at = utc_now()

            page.reviewed = bool(settings.get("auto_approve_successful_pages", False)) and page.audit_status == "pass"
            display_image = project.final_path(page) or destination
            thumb = project.folder / "thumbnails" / f"page-{page.index:05d}.jpg"
            make_thumbnail(display_image, thumb, thumbnail_size)
            page.thumbnail_file = str(thumb.relative_to(project.folder))
            story_memory.record_page(page.index, page_work / "localisation-report.json", page_work / "regions.json")
            try:
                story_memory.save(story_path)
            except OSError:
                pass
            completed += 1
            project.progress = min(99, int((active_position / total) * 100))
            if page.audit_status == "pass":
                project.message = f"Completed and checked {scope_name} page {active_position} of {total} (project page {page.index})."
            else:
                project.message = (
                    f"Completed {scope_name} page {active_position} of {total} (project page {page.index}); "
                    f"quality check marked it {page.audit_status.replace('_', ' ')}."
                )
            project.save()
            if on_progress:
                on_progress(project.progress, project.message)
        except Exception as exc:
            if process.cancelled:
                raise ProjectError("Translation was cancelled.") from exc
            page.status = "failed"
            page.error = str(exc)
            failed += 1
            project.status = "partial"
            project.message = f"Project page {page.index} failed; continuing with the next {scope_name} page."
            project.save()
            if on_progress:
                on_progress(min(99, int((active_position / total) * 100)), project.message)

    included_pages = [page for page in project.pages if not page.skipped]
    translated_count = sum(
        1 for page in included_pages
        if (project.path_for(page.translated_file) and project.path_for(page.translated_file).exists())
    )
    project.status = "complete" if translated_count == len(included_pages) else "partial"
    project.progress = 100
    skipped_count = sum(1 for page in project.pages if page.skipped)
    project.message = f"Translated {completed} {scope_name} page(s); {translated_count} of {len(included_pages)} included page(s) now have automatic translations."
    if skipped_count:
        project.message += f" {skipped_count} page(s) skipped."
    if failed:
        project.message += f" {failed} page(s) need review or retry."
    if not rebuild_after:
        project.message += " ZIP/PDF exports are marked for rebuild."
    project.save()
    if rebuild_after:
        rebuild_exports(project)
    return project



def final_pages(project: ProjectManifest) -> list[Path]:
    pages: list[Path] = []
    for page in sorted(project.pages, key=lambda item: item.index):
        if page.skipped:
            continue
        path = project.final_path(page)
        if path:
            pages.append(path)
    return pages



def rebuild_exports(project: ProjectManifest) -> list[Path]:
    """Atomically rebuild ZIP/PDF snapshots from each page's latest final image."""

    pages = final_pages(project)
    if not pages:
        raise ProjectError("This project has no pages to export.")
    exports = project.folder / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    zip_path = exports / f"{project.name}-translated.zip"
    pdf_path = exports / f"{project.name}-translated.pdf"
    token = uuid.uuid4().hex
    zip_temp = exports / f".{project.name}-{token}.zip"
    pdf_temp = exports / f".{project.name}-{token}.pdf"
    try:
        images_to_zip(pages, zip_temp)
        images_to_pdf(pages, pdf_temp)
        os.replace(zip_temp, zip_path)
        os.replace(pdf_temp, pdf_path)
    finally:
        for temporary in (zip_temp, pdf_temp):
            try:
                temporary.unlink()
            except OSError:
                pass
    project.exports = [str(zip_path.relative_to(project.folder)), str(pdf_path.relative_to(project.folder))]
    project.exports_signature = export_signature(project)
    project.exports_dirty = False
    project.exports_updated_at = utc_now()
    project.save()
    return [zip_path, pdf_path]


def set_pages_skipped(project: ProjectManifest, page_indexes: Iterable[int], skipped: bool) -> int:
    selected = {int(index) for index in page_indexes}
    changed = 0
    for page in project.pages:
        if page.index not in selected or page.skipped == skipped:
            continue
        page.skipped = skipped
        page.status = "skipped" if skipped else ("edited" if page.edited else "translated" if page.translated_file else "ready")
        page.error = ""
        changed += 1
    if changed:
        mark_exports_dirty(project)
        project.message = f"{'Skipped' if skipped else 'Included'} {changed} page(s)."
        project.status = "partial" if skipped else project.status
        project.save()
    return changed


def remove_pages(project: ProjectManifest, page_indexes: Iterable[int]) -> int:
    selected = {int(index) for index in page_indexes}
    removed = [page for page in project.pages if page.index in selected]
    if not removed:
        return 0
    for page in removed:
        for relative in (page.prepared_file, page.translated_file, page.edited_file, page.edit_base_file, page.thumbnail_file):
            path = project.path_for(relative)
            if path and path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass
        shutil.rmtree(project.folder / "translation-work" / f"page-{page.index:05d}", ignore_errors=True)
        shutil.rmtree(project.folder / "revisions" / f"page-{page.index:05d}", ignore_errors=True)
    project.pages = [page for page in project.pages if page.index not in selected]
    mark_exports_dirty(project)
    project.message = f"Removed {len(removed)} page(s) from this project. The original manga folder was not changed."
    project.status = "partial" if project.pages else "ready"
    project.save()
    if any(not page.skipped for page in project.pages):
        try:
            rebuild_exports(project)
        except (ProjectError, OSError, ValueError):
            project.exports = []
            project.save()
    else:
        project.exports = []
        project.save()
    return len(removed)


def save_page_edit(
    project: ProjectManifest,
    page: PageRecord,
    base_image_bytes: bytes,
    final_image_bytes: bytes,
    boxes: list[TextBox],
) -> Path:
    edits_dir = project.folder / "edited"
    revisions_dir = project.folder / "revisions" / f"page-{page.index:05d}"
    edits_dir.mkdir(parents=True, exist_ok=True)
    revisions_dir.mkdir(parents=True, exist_ok=True)
    destination = edits_dir / f"page-{page.index:05d}.png"
    base_destination = edits_dir / f"page-{page.index:05d}.base.png"
    if destination.exists():
        backup = revisions_dir / f"revision-{page.revision:04d}.png"
        shutil.copy2(destination, backup)
    base_destination.write_bytes(base_image_bytes)
    destination.write_bytes(final_image_bytes)
    page.edit_base_file = str(base_destination.relative_to(project.folder))
    page.edited_file = str(destination.relative_to(project.folder))
    page.text_boxes = boxes
    page.edited = True
    page.reviewed = True
    page.status = "edited"
    page.revision += 1
    mark_exports_dirty(project)
    thumb = project.folder / "thumbnails" / f"page-{page.index:05d}.jpg"
    make_thumbnail(destination, thumb)
    page.thumbnail_file = str(thumb.relative_to(project.folder))
    project.save()
    return destination


def autosave_page_edit(
    project: ProjectManifest,
    page: PageRecord,
    base_image_bytes: bytes,
    final_image_bytes: bytes,
    boxes: list[TextBox],
) -> Path:
    """Persist an in-progress correction without creating a formal revision.

    The correction editor calls this after the user pauses typing or changes box
    geometry.  It deliberately does not mark the page reviewed and does not bump
    the revision counter; the explicit ``Save corrected page`` action still owns
    those final-review semantics.
    """

    edits_dir = project.folder / "edited"
    edits_dir.mkdir(parents=True, exist_ok=True)
    destination = edits_dir / f"page-{page.index:05d}.png"
    base_destination = edits_dir / f"page-{page.index:05d}.base.png"

    base_temp = base_destination.with_suffix(base_destination.suffix + ".autosave.tmp")
    final_temp = destination.with_suffix(destination.suffix + ".autosave.tmp")
    base_temp.write_bytes(base_image_bytes)
    final_temp.write_bytes(final_image_bytes)
    base_temp.replace(base_destination)
    final_temp.replace(destination)

    page.edit_base_file = str(base_destination.relative_to(project.folder))
    page.edited_file = str(destination.relative_to(project.folder))
    page.text_boxes = boxes
    page.edited = True
    page.reviewed = False
    page.status = "edited"
    page.audit_status = "unchecked"
    page.audit_score = 0
    page.audit_issues = []
    page.audit_checked_at = ""
    mark_exports_dirty(project)

    thumb = project.folder / "thumbnails" / f"page-{page.index:05d}.jpg"
    make_thumbnail(destination, thumb)
    page.thumbnail_file = str(thumb.relative_to(project.folder))
    project.save()
    return destination


def restore_automatic_page(project: ProjectManifest, page: PageRecord) -> None:
    edited = project.path_for(page.edited_file)
    if edited and edited.exists():
        edited.unlink()
    base = project.path_for(page.edit_base_file)
    if base and base.exists():
        base.unlink()
    page.edited_file = ""
    page.edit_base_file = ""
    page.edited = False
    page.text_boxes = []
    page.status = "translated" if page.translated_file else "ready"
    mark_exports_dirty(project)
    automatic = project.automatic_path(page)
    if automatic:
        thumb = project.folder / "thumbnails" / f"page-{page.index:05d}.jpg"
        make_thumbnail(automatic, thumb)
        page.thumbnail_file = str(thumb.relative_to(project.folder))
    project.save()


def mark_reviewed(project: ProjectManifest, page: PageRecord, reviewed: bool = True) -> None:
    page.reviewed = reviewed
    project.save()
