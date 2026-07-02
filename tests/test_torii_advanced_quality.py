from pathlib import Path
import json

from b93torii.quality_profile import apply_quality_profile, resolve_quality_mode
from b93torii.settings import _normalise_settings
from b93torii.translator import build_backend_config


def test_automatic_profile_is_balanced_on_all_hardware():
    assert resolve_quality_mode({"translation_quality": "automatic"}, "cuda") == "balanced"
    assert resolve_quality_mode({"translation_quality": "automatic"}, "low_vram") == "balanced"
    assert resolve_quality_mode({"translation_quality": "automatic"}, "cpu") == "balanced"


def test_advanced_profile_is_independent_and_high_quality(tmp_path: Path):
    settings, profile = apply_quality_profile({
        "translation_quality": "advanced",
        "detection_size": 2048,
        "inpainting_size": 1536,
        "text_threshold": 0.45,
        "box_threshold": 0.60,
        "unclip_ratio": 1.8,
    }, "cuda")
    assert profile == "advanced"
    assert settings["detection_size"] >= 2560
    assert settings["inpainting_size"] >= 2048
    assert settings["output_render_mode"] == "raw"
    assert settings["box_aware_repair"] is False
    assert settings["box_repair_force_retranslate"] is False
    assert settings["quality_auto_fix_attempts"] == 0
    path = build_backend_config(tmp_path, settings, "ENG", False, "")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["detector"]["detection_size"] >= 2560
    assert payload["translator"]["translator"] == "custom_openai"
    prompt = (tmp_path / "local-llm-config.yml").read_text(encoding="utf-8")
    assert "three silent stages" in prompt
    assert "connected narration boxes" in prompt


def test_unknown_legacy_integration_settings_are_removed():
    values = _normalise_settings({
        "translation_engine": "external",
        "external_runtime_url": "http://127.0.0.1:1",
        "translation_quality": "enhanced",
        "ollama_model": "local-model",
    })
    assert "translation_engine" not in values
    assert "external_runtime_url" not in values
    assert values["translation_quality"] == "automatic"
    assert values["ollama_model"] == "local-model"
