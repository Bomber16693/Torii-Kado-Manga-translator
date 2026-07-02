from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

from .paths import DEFAULT_SETTINGS_PATH, LEGACY_SETTINGS_PATH, PACKAGE_ROOT, SETTINGS_PATH


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_defaults() -> dict[str, Any]:
    return json.loads(DEFAULT_SETTINGS_PATH.read_text(encoding="utf-8"))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _normalise_settings(values: dict[str, Any]) -> dict[str, Any]:
    defaults = load_defaults()
    # Keep only settings understood by this release. This safely drops stale
    # experimental integration keys from earlier builds without naming or
    # retaining any external product inside Torii Kado.
    cleaned = {key: value for key, value in values.items() if key in defaults}
    quality = str(cleaned.get("translation_quality", "automatic") or "automatic").casefold()
    if quality not in {"automatic", "advanced", "balanced", "stable"}:
        cleaned["translation_quality"] = "automatic"

    legacy_default_prompts = {
        "Localise the manga into natural, publication-quality English. Read the whole page and recent story context before translating. Preserve each numbered region, but make neighbouring regions flow as one scene. Use idiomatic dialogue, contractions and character-appropriate voice rather than Japanese word order. Preserve names, relationships, humour, profanity, mature dialogue, sound effects and meaningful honorifics. Correct obvious OCR mistakes from context. Do not add Japanese, romaji, definitions, explanations, warnings or commentary, and do not invent story details.",
    }
    if str(cleaned.get("custom_prompt", "")).strip() in legacy_default_prompts:
        cleaned["custom_prompt"] = defaults["custom_prompt"]

    # Clamp values that directly control local inference and page repair.  This
    # prevents hand-edited or older settings files from creating runaway retry
    # loops, unusably small lettering, or multi-hour requests.
    try:
        cleaned["localisation_attempts"] = max(1, min(5, int(cleaned.get("localisation_attempts", defaults["localisation_attempts"]))))
    except (TypeError, ValueError):
        cleaned["localisation_attempts"] = int(defaults["localisation_attempts"])
    try:
        cleaned["localisation_timeout"] = max(30, min(900, int(cleaned.get("localisation_timeout", defaults["localisation_timeout"]))))
    except (TypeError, ValueError):
        cleaned["localisation_timeout"] = int(defaults["localisation_timeout"])
    try:
        cleaned["quality_auto_fix_attempts"] = max(0, min(3, int(cleaned.get("quality_auto_fix_attempts", defaults["quality_auto_fix_attempts"]))))
    except (TypeError, ValueError):
        cleaned["quality_auto_fix_attempts"] = int(defaults["quality_auto_fix_attempts"])
    for key, minimum, maximum in (
        ("story_context_previous_pages", 1, 24),
        ("story_context_max_chars", 1200, 16000),
    ):
        try:
            cleaned[key] = max(minimum, min(maximum, int(cleaned.get(key, defaults[key]))))
        except (TypeError, ValueError):
            cleaned[key] = int(defaults[key])
    for key in (
        "translation_consensus", "source_style_matching", "auto_quality_check", "fix_preserve_backend_style",
        "use_mocr_merge", "det_rotate", "det_auto_rotate", "det_invert", "det_gamma_correct",
        "revert_upscaling", "force_simple_sort",
    ):
        if key in cleaned:
            cleaned[key] = bool(cleaned[key])

    allowed_values = {
        "ocr_processing_preset": {"balanced", "manga_accuracy", "difficult_scan", "fast", "custom"},
        "detector": {"default", "dbconvnext", "ctd", "craft", "paddle", "none"},
        "ocr": {"32px", "48px", "48px_ctc", "mocr"},
        "inpainter": {"default", "lama_large", "lama_mpe", "sd", "none", "original"},
        "inpainting_precision": {"auto", "fp32", "fp16", "bf16"},
        "upscaler": {"esrgan", "waifu2x", "4xultrasharp"},
        "renderer": {"default", "manga2eng", "manga2eng_pillow"},
        "colorizer": {"none", "mc2"},
    }
    for key, allowed in allowed_values.items():
        value = str(cleaned.get(key, defaults[key]) or defaults[key]).strip().casefold()
        cleaned[key] = value if value in allowed else defaults[key]

    for key, minimum, maximum in (
        ("detection_size", 512, 4096),
        ("inpainting_size", 512, 4096),
        ("ocr_min_text_length", 0, 100),
        ("ocr_ignore_bubble", 0, 50),
        ("kernel_size", 1, 31),
        ("mask_dilation_offset", 0, 128),
        ("colorization_size", 256, 2048),
        ("colorization_denoise_sigma", -1, 255),
    ):
        try:
            cleaned[key] = max(minimum, min(maximum, int(cleaned.get(key, defaults[key]))))
        except (TypeError, ValueError):
            cleaned[key] = int(defaults[key])
    # Odd kernels are required by the backend's morphology operations.
    if cleaned["kernel_size"] % 2 == 0:
        cleaned["kernel_size"] = min(31, cleaned["kernel_size"] + 1)

    for key, minimum, maximum in (
        ("text_threshold", 0.05, 0.95),
        ("box_threshold", 0.05, 0.95),
        ("unclip_ratio", 1.0, 4.0),
        ("ocr_probability_threshold", 0.0, 1.0),
    ):
        try:
            cleaned[key] = max(minimum, min(maximum, float(cleaned.get(key, defaults[key]))))
        except (TypeError, ValueError):
            cleaned[key] = float(defaults[key])
    try:
        ratio = int(cleaned.get("upscale_ratio", defaults["upscale_ratio"]))
    except (TypeError, ValueError):
        ratio = int(defaults["upscale_ratio"])
    cleaned["upscale_ratio"] = ratio if ratio in {1, 2, 4} else int(defaults["upscale_ratio"])
    return cleaned


def load_settings() -> dict[str, Any]:
    defaults = load_defaults()
    current = _normalise_settings(_read_json(SETTINGS_PATH))
    if not current and LEGACY_SETTINGS_PATH.exists():
        legacy = _normalise_settings(_read_json(LEGACY_SETTINGS_PATH))
        # Only migrate settings with compatible names.
        current = {key: value for key, value in legacy.items() if key in defaults}
    merged = _deep_merge(defaults, current)
    save_settings(merged)
    return merged


def save_settings(settings: dict[str, Any]) -> dict[str, Any]:
    merged = _deep_merge(load_defaults(), _normalise_settings(settings))
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = SETTINGS_PATH.with_suffix(".tmp")
    temp.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(SETTINGS_PATH)
    return merged


def find_backend(settings: dict[str, Any] | None = None) -> Path | None:
    candidates: list[Path] = []
    settings = settings or {}
    configured = str(settings.get("backend_path", "")).strip()
    if configured:
        candidates.append(Path(configured))
    explicit = os.environ.get("B93_MANGA_TRANSLATOR_DIR", "").strip()
    if explicit:
        candidates.append(Path(explicit))
    if os.name == "nt":
        local = Path(os.environ.get("LOCALAPPDATA", ""))
        candidates.extend(
            [
                local / "B93" / "ToriiLocal" / "backend-v1.0.10.10-stable" / "manga-image-translator",
                local / "B93" / "MangaTranslatorBrowser" / "backend",
                local / "B93" / "MangaTranslatorBrowser" / "manga-image-translator",
                local / "B93" / "ToriiLocal" / "backend" / "manga-image-translator",
            ]
        )
        # Discover backend folders in earlier versioned application installs.
        installs_root = local / "B93" / "ToriiLocal"
        if installs_root.exists():
            for install in installs_root.glob("B93-ToriiLocal-*"):
                candidates.append(install / "backend" / "manga-image-translator")
    candidates.extend(
        [
            PACKAGE_ROOT / "backend" / "manga-image-translator",
            PACKAGE_ROOT / "manga-image-translator",
        ]
    )
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.expanduser().resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if (resolved / "manga_translator").is_dir():
            return resolved
    return None
