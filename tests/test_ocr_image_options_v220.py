from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication

from b93torii.settings import _normalise_settings, load_defaults
from b93torii.translator import build_backend_config
from b93torii.ui.main_window import SettingsPage


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_backend_config_exposes_supported_ocr_and_image_pipeline(tmp_path: Path) -> None:
    settings = load_defaults() | {
        "hardware_mode": "cpu",
        "renderer": "manga2eng_pillow",
        "detector": "ctd",
        "ocr": "mocr",
        "use_mocr_merge": True,
        "ocr_min_text_length": 2,
        "ocr_ignore_bubble": 7,
        "ocr_probability_threshold": 0.35,
        "det_rotate": True,
        "det_auto_rotate": True,
        "det_invert": True,
        "det_gamma_correct": True,
        "force_simple_sort": True,
        "upscaler": "esrgan",
        "upscale_ratio": 2,
        "revert_upscaling": True,
        "inpainter": "lama_mpe",
        "inpainting_precision": "auto",
        "colorizer": "mc2",
        "colorization_size": 768,
        "colorization_denoise_sigma": 42,
        "kernel_size": 7,
        "mask_dilation_offset": 48,
    }
    path = build_backend_config(tmp_path, settings, "ENG", False, "")
    config = json.loads(path.read_text(encoding="utf-8"))

    assert config["render"]["renderer"] == "manga2eng_pillow"
    assert config["detector"] == {
        "detector": "ctd",
        "detection_size": 2048,
        "text_threshold": 0.45,
        "box_threshold": 0.6,
        "unclip_ratio": 1.8,
        "det_rotate": True,
        "det_auto_rotate": True,
        "det_invert": True,
        "det_gamma_correct": True,
    }
    assert config["ocr"] == {
        "use_mocr_merge": True,
        "ocr": "mocr",
        "min_text_length": 2,
        "ignore_bubble": 7,
        "prob": 0.35,
    }
    assert config["upscale"] == {
        "upscaler": "esrgan",
        "revert_upscaling": True,
        "upscale_ratio": 2,
    }
    assert config["inpainter"]["inpainter"] == "lama_mpe"
    assert config["inpainter"]["inpainting_precision"] == "fp32"
    assert config["colorizer"] == {
        "colorizer": "mc2",
        "colorization_size": 768,
        "denoise_sigma": 42,
    }
    assert config["force_simple_sort"] is True
    assert config["kernel_size"] == 7
    assert config["mask_dilation_offset"] == 48


def test_processing_settings_are_validated_and_clamped() -> None:
    normalised = _normalise_settings({
        "renderer": "unknown",
        "detector": "bad",
        "ocr": "bad",
        "inpainter": "bad",
        "upscaler": "bad",
        "colorizer": "bad",
        "kernel_size": 10,
        "mask_dilation_offset": 999,
        "ocr_probability_threshold": 9,
        "colorization_size": 99999,
        "colorization_denoise_sigma": -20,
        "upscale_ratio": 3,
    })
    defaults = load_defaults()
    assert normalised["renderer"] == defaults["renderer"]
    assert normalised["detector"] == defaults["detector"]
    assert normalised["ocr"] == defaults["ocr"]
    assert normalised["inpainter"] == defaults["inpainter"]
    assert normalised["upscaler"] == defaults["upscaler"]
    assert normalised["colorizer"] == defaults["colorizer"]
    assert normalised["kernel_size"] == 11
    assert normalised["mask_dilation_offset"] == 128
    assert normalised["ocr_probability_threshold"] == 1.0
    assert normalised["colorization_size"] == 2048
    assert normalised["colorization_denoise_sigma"] == -1
    assert normalised["upscale_ratio"] == defaults["upscale_ratio"]


def test_settings_page_presets_and_custom_state() -> None:
    app = _app()
    page = SettingsPage(QThreadPool.globalInstance())

    page._set_combo_data(page.processing_preset, "manga_accuracy")
    page._apply_processing_preset()
    values = page.values()
    assert values["ocr_processing_preset"] == "manga_accuracy"
    assert values["detector"] == "ctd"
    assert values["ocr"] == "mocr"
    assert values["use_mocr_merge"] is True
    assert values["detection_size"] == 2560
    assert page.use_mocr_merge.isEnabled()

    page._set_combo_data(page.processing_preset, "difficult_scan")
    page._apply_processing_preset()
    values = page.values()
    assert values["upscale_ratio"] == 2
    assert values["upscaler"] == "esrgan"
    assert page.upscaler.isEnabled()
    assert page.revert_upscaling.isEnabled()

    page.text_threshold.setValue(0.55)
    app.processEvents()
    assert page.processing_preset.currentData() == "custom"

    page._set_combo_data(page.colorizer, "mc2")
    app.processEvents()
    assert page.colorization_size.isEnabled()
    assert page.colorization_denoise_sigma.isEnabled()
    page.close()
    app.processEvents()
