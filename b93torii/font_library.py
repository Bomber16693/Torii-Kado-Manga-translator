from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

from .paths import FONTS_ROOT

_SUPPORTED = {".ttf", ".otf", ".ttc"}


@dataclass(frozen=True)
class FontEntry:
    name: str
    path: str


def _safe_name(value: str) -> str:
    cleaned = "".join(character if character.isalnum() or character in " ._-()" else "_" for character in value)
    return cleaned.strip(" .") or "Custom font"


def import_font(source: str | Path) -> FontEntry:
    source_path = Path(source).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Font file was not found: {source_path}")
    if source_path.suffix.lower() not in _SUPPORTED:
        raise ValueError("ToriiLocal supports TrueType and OpenType fonts (.ttf, .otf and .ttc).")
    digest = hashlib.sha256(source_path.read_bytes()).hexdigest()[:10]
    stem = _safe_name(source_path.stem)
    destination = FONTS_ROOT / f"{stem}-{digest}{source_path.suffix.lower()}"
    FONTS_ROOT.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        shutil.copy2(source_path, temporary)
        temporary.replace(destination)
    return FontEntry(stem, str(destination))


def available_fonts() -> list[FontEntry]:
    FONTS_ROOT.mkdir(parents=True, exist_ok=True)
    result: list[FontEntry] = []
    for path in sorted(FONTS_ROOT.iterdir(), key=lambda item: item.name.casefold()):
        if path.is_file() and path.suffix.lower() in _SUPPORTED:
            name = path.stem.rsplit("-", 1)[0].replace("_", " ").strip() or path.stem
            result.append(FontEntry(name, str(path)))
    return result
