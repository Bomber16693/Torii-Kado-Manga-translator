from __future__ import annotations

from copy import deepcopy
from typing import Any


QUALITY_MODES = {"automatic", "advanced", "balanced", "stable"}


def resolve_quality_mode(settings: dict[str, Any], hardware_mode: str) -> str:
    """Resolve the user-facing quality preference into one concrete local profile."""

    requested = str(settings.get("translation_quality", "automatic") or "automatic").strip().casefold()
    if requested not in QUALITY_MODES:
        requested = "automatic"
    if requested != "automatic":
        return requested
    # Automatic keeps the balanced OCR/inpainting sizes on every machine. The
    # raw backend page is now always final, so no hidden second lettering pass is
    # selected based on the GPU.
    return "balanced"


def apply_quality_profile(settings: dict[str, Any], hardware_mode: str) -> tuple[dict[str, Any], str]:
    """Return an isolated settings copy without any automatic page rewrite.

    Profiles may change OCR/inpainting resolution and the single translation
    prompt, but every profile preserves the backend-rendered page byte-for-byte.
    """

    configured = deepcopy(settings)
    profile = resolve_quality_mode(configured, hardware_mode)
    configured["resolved_translation_quality"] = profile

    # Legacy v2.1 controls are deliberately forced off. They remain in saved
    # settings only so older installations migrate cleanly.
    configured["output_render_mode"] = "raw"
    configured["box_aware_repair"] = False
    configured["box_repair_retranslate"] = False
    configured["box_repair_force_retranslate"] = False
    configured["quality_force_box_rewrite"] = False
    configured["quality_auto_fix_attempts"] = 0

    if profile == "stable":
        configured["quality_editorial_pass"] = False
        configured["translation_consensus"] = False
        configured["localisation_attempts"] = 1
        return configured, profile

    # This only strengthens the one request sent to the selected backend model;
    # it does not trigger a separate normalisation/rewrite pass.
    configured["quality_editorial_pass"] = True

    if profile == "balanced":
        configured["translation_consensus"] = False
        configured["localisation_attempts"] = 1
        configured["detection_size"] = max(2048, int(configured.get("detection_size", 2048)))
        configured["inpainting_size"] = max(1536, int(configured.get("inpainting_size", 2048)))
        configured["text_threshold"] = min(0.45, float(configured.get("text_threshold", 0.45)))
        configured["box_threshold"] = min(0.60, float(configured.get("box_threshold", 0.60)))
        return configured, profile

    # Advanced improves only source detection/inpainting resolution. Its final
    # page is still the untouched backend render and therefore avoids the old
    # slow box-by-box retranslation path.
    configured["translation_consensus"] = bool(configured.get("translation_consensus", False))
    configured["localisation_attempts"] = 1
    configured["detection_size"] = max(2560, int(configured.get("detection_size", 2048)))
    configured["inpainting_size"] = max(2048, int(configured.get("inpainting_size", 2048)))
    configured["text_threshold"] = min(0.40, float(configured.get("text_threshold", 0.45)))
    configured["box_threshold"] = min(0.55, float(configured.get("box_threshold", 0.60)))
    configured["unclip_ratio"] = max(2.0, float(configured.get("unclip_ratio", 1.8)))
    configured["mask_dilation_offset"] = max(42, int(configured.get("mask_dilation_offset", 42)))
    return configured, profile


def quality_label(profile: str) -> str:
    return {
        "advanced": "Torii Advanced (raw render)",
        "balanced": "Torii Balanced (raw render)",
        "stable": "Torii Stable (raw render)",
    }.get(str(profile).casefold(), "Torii Automatic (raw render)")
