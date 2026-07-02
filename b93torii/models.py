from __future__ import annotations

import json
import os
import stat
import threading
import time
import re
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import PROJECTS_ROOT

# B93_WINDOWS_SAFE_PROJECT_SAVE_V109
_PROJECT_SAVE_LOCKS: dict[str, threading.RLock] = {}
_PROJECT_SAVE_LOCKS_GUARD = threading.Lock()


def _project_save_lock(project_id: str) -> threading.RLock:
    with _PROJECT_SAVE_LOCKS_GUARD:
        lock = _PROJECT_SAVE_LOCKS.get(project_id)
        if lock is None:
            lock = threading.RLock()
            _PROJECT_SAVE_LOCKS[project_id] = lock
        return lock


def _write_durable(path: Path, payload: bytes) -> None:
    with path.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        try:
            os.fsync(handle.fileno())
        except OSError:
            pass


def _is_transient_windows_file_error(exc: OSError) -> bool:
    return isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in {5, 32, 33}



def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def natural_key(value: str) -> list[Any]:
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", value)]


def sanitise_name(value: str, fallback: str = "Untitled Manga") -> str:
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .")
    return value or fallback


@dataclass
class TextBox:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    x: int = 0
    y: int = 0
    width: int = 300
    height: int = 100
    text: str = ""
    font_size: int = 32
    fill: str = "#000000"
    stroke: str = "#ffffff"
    stroke_width: int = 2
    align: str = "center"
    font_path: str = ""
    source_text: str = ""
    draft_text: str = ""
    auto_fit: bool = True
    detected_box: tuple[int, int, int, int] | None = None
    # Optional absolute image-space polygon describing an irregular speech bubble,
    # caption panel or sign. Empty means the ordinary rectangular boundary.
    boundary_points: list[list[int]] = field(default_factory=list)
    # How this boundary is maintained in the correction editor. ``auto`` keeps
    # the detector available, while ``manual`` exposes editable anchor points.
    # Existing projects without this field are inferred during loading.
    boundary_mode: str = "rectangle"
    # Clockwise text rotation in degrees. The physical bubble boundary is not
    # rotated; this lets lettering follow a slanted sign or narration panel.
    rotation: float = 0.0
    box_kind: str = "manual"
    issue: str = ""


@dataclass
class PageRecord:
    index: int
    source_name: str
    source_relative: str
    prepared_file: str
    translated_file: str = ""
    edited_file: str = ""
    edit_base_file: str = ""
    thumbnail_file: str = ""
    status: str = "pending"
    reviewed: bool = False
    edited: bool = False
    skipped: bool = False
    error: str = ""
    text_boxes: list[TextBox] = field(default_factory=list)
    revision: int = 0
    audit_status: str = "unchecked"
    audit_score: int = 0
    audit_issues: list[str] = field(default_factory=list)
    audit_checked_at: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PageRecord":
        payload = dict(data)
        payload.setdefault("skipped", False)
        payload.setdefault("audit_status", "unchecked")
        payload.setdefault("audit_score", 0)
        payload.setdefault("audit_issues", [])
        payload.setdefault("audit_checked_at", "")
        text_box_fields = set(TextBox.__dataclass_fields__)
        text_boxes: list[TextBox] = []
        for item in payload.get("text_boxes", []):
            if not isinstance(item, dict):
                continue
            box_payload = {key: value for key, value in item.items() if key in text_box_fields}
            if "boundary_mode" not in box_payload:
                box_payload["boundary_mode"] = "auto" if len(box_payload.get("boundary_points", [])) >= 3 else "rectangle"
            text_boxes.append(TextBox(**box_payload))
        payload["text_boxes"] = text_boxes
        page_fields = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in payload.items() if key in page_fields})


@dataclass
class ProjectManifest:
    id: str
    name: str
    source_folder: str
    status: str = "ready"
    progress: int = 0
    message: str = "Ready"
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    target_language_code: str = "ENG"
    target_language_name: str = "English"
    context: str = ""
    glossary: str = ""
    prompt: str = ""
    bubbles_only: bool = False
    clean_only: bool = False
    pages: list[PageRecord] = field(default_factory=list)
    exports: list[str] = field(default_factory=list)
    # Export archives are snapshots. Editing a page marks them stale until they
    # are rebuilt from the current per-page final images.
    exports_signature: str = ""
    exports_dirty: bool = True
    exports_updated_at: str = ""
    error: str = ""

    @property
    def folder(self) -> Path:
        return PROJECTS_ROOT / self.id

    @property
    def manifest_path(self) -> Path:
        return self.folder / "project.json"

    def path_for(self, relative: str) -> Path | None:
        if not relative:
            return None
        root = self.folder.resolve()
        candidate = (self.folder / relative).resolve()
        if candidate == root or root not in candidate.parents:
            return None
        return candidate

    def final_path(self, page: PageRecord) -> Path | None:
        preferred = page.edited_file if page.edited and page.edited_file else page.translated_file
        preferred = preferred or page.prepared_file
        path = self.path_for(preferred)
        return path if path and path.exists() else None

    def automatic_path(self, page: PageRecord) -> Path | None:
        path = self.path_for(page.translated_file or page.prepared_file)
        return path if path and path.exists() else None

    def save(self) -> None:
        # B93_WINDOWS_SAFE_PROJECT_SAVE_V109
        lock = _project_save_lock(self.id)
        with lock:
            self.updated_at = utc_now()
            self.folder.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(asdict(self), indent=2, ensure_ascii=False).encode("utf-8")
            temp = self.folder / (
                f".project-{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex}.tmp"
            )
            _write_durable(temp, payload)
            replaced = False
            last_error: OSError | None = None
            try:
                for attempt in range(16):
                    try:
                        os.replace(temp, self.manifest_path)
                        replaced = True
                        break
                    except OSError as exc:
                        if not _is_transient_windows_file_error(exc):
                            raise
                        last_error = exc
                        if self.manifest_path.exists():
                            try:
                                os.chmod(self.manifest_path, stat.S_IREAD | stat.S_IWRITE)
                            except OSError:
                                pass
                        time.sleep(min(0.05 * (attempt + 1), 0.50))

                if replaced:
                    for recovery in self.folder.glob(".project-recovery-*.json"):
                        try:
                            recovery.unlink()
                        except OSError:
                            pass
                    return

                # A scanner, antivirus program, backup tool or another process can
                # briefly deny replacement on Windows. Preserve the newest complete
                # state and continue translating instead of crashing the whole job.
                recovery = self.folder / (
                    f".project-recovery-{time.time_ns()}-{uuid.uuid4().hex}.json"
                )
                _write_durable(recovery, payload)
                if last_error is not None:
                    self.message = self.message or "Project progress saved to a recovery manifest."
            finally:
                try:
                    temp.unlink()
                except OSError:
                    pass

    @classmethod
    def load(cls, manifest_path: Path) -> "ProjectManifest":
        candidates = [manifest_path]
        try:
            candidates.extend(manifest_path.parent.glob(".project-recovery-*.json"))
        except OSError:
            pass
        candidates = [path for path in candidates if path.exists()]
        candidates.sort(key=lambda path: path.stat().st_mtime_ns, reverse=True)
        last_error: Exception | None = None
        for candidate in candidates:
            try:
                raw = json.loads(candidate.read_text(encoding="utf-8-sig"))
                raw.setdefault("glossary", "")
                raw["pages"] = [PageRecord.from_dict(item) for item in raw.get("pages", [])]
                return cls(**raw)
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                last_error = exc
        if last_error is not None:
            raise last_error
        raise FileNotFoundError(manifest_path)


class ProjectRepository:
    def __init__(self) -> None:
        self._cache: dict[str, ProjectManifest] = {}

    def create(
        self,
        name: str,
        source_folder: str,
        *,
        target_language_code: str,
        target_language_name: str,
        context: str = "",
        glossary: str = "",
        prompt: str = "",
        bubbles_only: bool = False,
        clean_only: bool = False,
    ) -> ProjectManifest:
        project = ProjectManifest(
            id=uuid.uuid4().hex,
            name=sanitise_name(name),
            source_folder=source_folder,
            target_language_code=target_language_code.strip().upper() or "ENG",
            target_language_name=target_language_name.strip() or "English",
            context=context.strip(),
            glossary=glossary.strip(),
            prompt=prompt.strip(),
            bubbles_only=bubbles_only,
            clean_only=clean_only,
        )
        self._cache[project.id] = project
        project.save()
        return project

    def get(self, project_id: str, refresh: bool = False) -> ProjectManifest | None:
        if not refresh and project_id in self._cache:
            return self._cache[project_id]
        manifest = PROJECTS_ROOT / project_id / "project.json"
        if not manifest.exists():
            return None
        try:
            project = ProjectManifest.load(manifest)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return None
        self._cache[project.id] = project
        return project

    def list(self) -> list[ProjectManifest]:
        manifests = sorted(
            PROJECTS_ROOT.glob("*/project.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        projects: list[ProjectManifest] = []
        for manifest in manifests:
            project = self.get(manifest.parent.name, refresh=True)
            if project:
                projects.append(project)
        return projects

    def delete(self, project_id: str) -> bool:
        project = self.get(project_id)
        if not project:
            return False
        self._cache.pop(project_id, None)
        shutil.rmtree(project.folder, ignore_errors=True)
        return True


PROJECTS = ProjectRepository()
