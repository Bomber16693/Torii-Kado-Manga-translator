from __future__ import annotations

import os
from pathlib import Path

APP_DISPLAY_NAME = "Torii Kado Stable"
PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def user_data_root() -> Path:
    """Return the persistent data directory.

    Keep using the original ToriiLocal data root so existing settings, downloaded
    models and projects can be discovered by the rebuilt application.
    """
    override = os.environ.get("B93_TORII_DATA_ROOT", "").strip()
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "B93" / "ToriiLocal"
    base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return base / "B93" / "ToriiLocal"


DATA_ROOT = user_data_root()
PROJECTS_ROOT = DATA_ROOT / "projects-v1"
LEGACY_PROJECTS_ROOT = DATA_ROOT / "projects"
SETTINGS_PATH = DATA_ROOT / "settings-v1.json"
LEGACY_SETTINGS_PATH = DATA_ROOT / "settings.json"
LOGS_ROOT = DATA_ROOT / "logs"
CACHE_ROOT = DATA_ROOT / "cache-v1"
TEMP_ROOT = DATA_ROOT / "temp-v1"
EXPORT_ROOT = DATA_ROOT / "exports-v1"
FONTS_ROOT = DATA_ROOT / "fonts-v1"
DEFAULT_SETTINGS_PATH = PACKAGE_ROOT / "default_settings.json"

for directory in (DATA_ROOT, PROJECTS_ROOT, LOGS_ROOT, CACHE_ROOT, TEMP_ROOT, EXPORT_ROOT, FONTS_ROOT):
    directory.mkdir(parents=True, exist_ok=True)
