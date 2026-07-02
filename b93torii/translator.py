from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from PIL import Image

from .settings import find_backend
from .backend_guard import ensure_backend_compatibility
from .layout_repair import discover_comic_font
from .quality_profile import apply_quality_profile, quality_label
from .paths import PACKAGE_ROOT
from .windows_process import console_python_executable, hidden_subprocess_kwargs, prepend_pythonpath


class TranslationError(RuntimeError):
    pass


ProgressCallback = Callable[[int, str], None]


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_hardware_mode(settings: dict) -> str:
    mode = str(settings.get("hardware_mode", "") or "").casefold()
    if mode not in {"auto", "cuda", "low_vram", "cpu"}:
        mode = "auto" if bool(settings.get("gpu", True)) else "cpu"
    if mode == "auto":
        return "cuda" if _cuda_available() else "cpu"
    return mode


def resolve_inpainting_precision(settings: dict) -> str:
    """Return a backend-safe inpainting precision for the selected hardware."""

    requested = str(settings.get("inpainting_precision", "auto") or "auto").casefold()
    if requested in {"fp32", "fp16", "bf16"}:
        return requested
    # CPU kernels are most reliable in fp32. CUDA and limited-GPU modes use
    # fp16 by default because it materially lowers VRAM use without changing
    # the final page dimensions or triggering a second render pass.
    return "fp32" if resolve_hardware_mode(settings) == "cpu" else "fp16"


def build_backend_config(work_dir: Path, settings: dict, target_lang: str, clean_only: bool, prompt: str) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    combined_prompt = " ".join(part.strip() for part in [str(settings.get("custom_prompt", "")), prompt] if part.strip())
    old_guidance_fragments = (
        "Translate as fluent, professionally localised English rather than word-for-word Japanese.",
        "Translate as fluent, professionally localised English, not word-for-word Japanese.",
    )
    for fragment in old_guidance_fragments:
        combined_prompt = combined_prompt.replace(fragment, "")
    combined_prompt = " ".join(combined_prompt.split())
    language_name = str(settings.get("target_language_name", target_lang) or target_lang)
    localisation_rules = (
        f"You are translating a manga page for publication in natural {language_name}. Work as a human localisation editor, not a literal machine translator. "
        "Read every numbered region together as one scene before writing any line. Preserve the exact <|n|> markers and return one non-empty result for each marker in ascending order, "
        "but coordinate neighbouring regions so the combined dialogue or narration flows naturally. A marker may contain a grammatical fragment when its physical box continues into the next marker. "
        f"Reconstruct omitted Japanese subjects only when scene context supports them; use idiomatic {language_name}, natural contractions where appropriate, and character-appropriate voice. "
        f"Reorder clauses, add or omit pronouns/articles, and reshape sentence structure whenever that is required for natural {language_name}; preserve the intended meaning rather than Japanese grammar. "
        "Silently read every finished line as spoken dialogue. If it sounds translated, stiff, repetitive or grammatically foreign, rewrite it before returning the marker. "
        "Correct obvious OCR mistakes from context. A damaged sign phrase resembling 私月ル or 私月 followed by 立ち入り禁止 means 私有地 (private property). "
        f"Do not leave untranslated source-language fragments, romaji, dictionary definitions or bracketed explanations in the {language_name} output unless the story deliberately requires them. "
        "Never merge, repeat, omit or reorder markers. Keep each region concise enough for its physical manga area without flattening emotion or meaning. "
        "Preserve names, relationships, humour, profanity, mature dialogue, sound effects and meaningful honorifics. "
        "Do not explain, summarise, censor, sanitise, moralise, describe the image, or add warnings. /no_think"
    )
    if str(target_lang).upper() == "ENG":
        localisation_rules += (
            " Avoid stiff literal English phrases and calques such as 'there is said to be', 'it has been passed down', "
            "'however, indeed', 'as for', 'in order to', 'that being the case', and unnecessary repeated subjects. "
            "Use the wording a fluent English-speaking character or narrator would naturally choose in this exact scene, while keeping all facts unchanged."
        )
    if combined_prompt:
        localisation_rules += " Additional user guidance: " + combined_prompt.replace("\n", " ")
    profile = str(settings.get("resolved_translation_quality", settings.get("translation_quality", "balanced")) or "balanced").casefold()
    if bool(settings.get("quality_editorial_pass", profile in {"advanced", "balanced"})):
        localisation_rules += (
            " Work in three silent stages: first reconstruct the intended meaning from all OCR regions and story context; "
            "then localise character voice, pronouns, terminology and humour consistently; finally copy-edit every marker for "
            "natural dialogue, bubble length and lettering clarity. Return only the final marker list."
        )
    if profile == "advanced":
        localisation_rules += (
            " Treat connected narration boxes and split speech bubbles as one passage before dividing the final wording back "
            "across their original markers. Prefer concise spoken phrasing over literal syntax while preserving all facts."
        )
    temperature = 0.16 if profile == "advanced" else 0.18 if profile == "balanced" else 0.20
    gpt_config = work_dir / "local-llm-config.yml"
    gpt_config.write_text(
        f"temperature: {temperature:.2f}\n"
        "top_p: 0.90\n"
        "chat_system_template: >\n"
        f"  {localisation_rules}\n",
        encoding="utf-8",
    )
    config = {
        "render": {
            "renderer": "none" if clean_only else settings.get("renderer", "manga2eng"),
            "alignment": "center",
            "font_size_offset": int(settings.get("font_size_offset", 0)),
            "font_size_minimum": int(settings.get("font_size_minimum", -1)),
            "direction": "horizontal",
            "line_spacing": None,
            "no_hyphenation": True,
        },
        "translator": {
            "translator": "none" if clean_only else "custom_openai",
            "target_lang": target_lang,
            "no_text_lang_skip": False,
            "gpt_config": str(gpt_config),
        },
        "upscale": {
            "upscaler": settings.get("upscaler", "esrgan"),
            "revert_upscaling": bool(settings.get("revert_upscaling", True)),
            "upscale_ratio": None if int(settings.get("upscale_ratio", 1)) <= 1 else int(settings.get("upscale_ratio", 1)),
        },
        "detector": {
            "detector": settings.get("detector", "default"),
            "detection_size": int(settings.get("detection_size", 2048)),
            "text_threshold": float(settings.get("text_threshold", 0.45)),
            "box_threshold": float(settings.get("box_threshold", 0.60)),
            "unclip_ratio": float(settings.get("unclip_ratio", 1.8)),
            "det_rotate": bool(settings.get("det_rotate", False)),
            "det_auto_rotate": bool(settings.get("det_auto_rotate", True)),
            "det_invert": bool(settings.get("det_invert", False)),
            "det_gamma_correct": bool(settings.get("det_gamma_correct", True)),
        },
        "ocr": {
            "use_mocr_merge": bool(settings.get("use_mocr_merge", False)),
            "ocr": settings.get("ocr", "48px"),
            "min_text_length": int(settings.get("ocr_min_text_length", 0)),
            "ignore_bubble": max(
                2 if settings.get("bubbles_only") else 0,
                int(settings.get("ocr_ignore_bubble", 0)),
            ),
            "prob": None if float(settings.get("ocr_probability_threshold", 0.0)) <= 0 else float(settings.get("ocr_probability_threshold", 0.0)),
        },
        "inpainter": {
            "inpainter": settings.get("inpainter", "lama_large"),
            "inpainting_size": int(settings.get("inpainting_size", 2048)),
            "inpainting_precision": resolve_inpainting_precision(settings),
        },
        "colorizer": {
            "colorizer": settings.get("colorizer", "none"),
            "colorization_size": int(settings.get("colorization_size", 576)),
            "denoise_sigma": int(settings.get("colorization_denoise_sigma", 30)),
        },
        "force_simple_sort": bool(settings.get("force_simple_sort", False)),
        "kernel_size": int(settings.get("kernel_size", 5)),
        "mask_dilation_offset": int(settings.get("mask_dilation_offset", 40)),
    }
    config_path = work_dir / "backend-config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config_path



def progress_from_log(line: str, previous: int) -> int:
    lower = line.casefold()
    milestones = [
        (("load", "model"), 8),
        (("detect",), 22),
        (("ocr",), 42),
        (("translat",), 61),
        (("inpaint",), 78),
        (("render",), 90),
        (("save", "written", "output"), 94),
    ]
    result = previous
    for terms, value in milestones:
        if any(term in lower for term in terms):
            result = max(result, value)
    return result


def promote_raw_outputs(raw_output_dir: Path, final_output_dir: Path, expected_count: int | None = None) -> list[Path]:
    """Copy the backend-rendered pages byte-for-byte into Torii's stable output names.

    Torii Kado deliberately performs no automatic re-lettering, resizing, box
    reconstruction, image normalisation or second translation pass here. PNG
    pages are preserved exactly as produced by the manga translation backend.
    Non-PNG fallback images are converted only because project pages use PNG.
    """

    final_output_dir.mkdir(parents=True, exist_ok=True)
    raw_images = sorted(
        [
            candidate
            for candidate in raw_output_dir.rglob("*")
            if candidate.is_file() and candidate.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        ],
        key=lambda candidate: candidate.as_posix().casefold(),
    )
    final_root = final_output_dir.resolve()
    raw_images = [candidate for candidate in raw_images if final_root not in candidate.resolve().parents]
    if expected_count is not None:
        raw_images = raw_images[: max(0, int(expected_count))]

    outputs: list[Path] = []
    for index, source in enumerate(raw_images, 1):
        destination = final_output_dir / f"page-{index:05d}.png"
        try:
            if source.suffix.lower() == ".png":
                shutil.copy2(source, destination)
            else:
                # This compatibility branch is not used by the normal backend,
                # which writes PNG. It never resizes, reflows or re-renders text.
                with Image.open(source) as image:
                    image.save(destination, "PNG", compress_level=0)
            outputs.append(destination)
        except (OSError, ValueError):
            continue
    return outputs


def translation_preflight(settings: dict, *, clean_only: bool = False) -> list[str]:
    """Validate the complete local translation chain before page 1 starts.

    Older releases could discover a missing backend module separately on every
    page, leaving the user with an entire volume marked failed. This check fails
    once with a specific repair message and also verifies the configured Ollama
    model before any page or panel layout is disturbed.
    """

    messages: list[str] = []
    backend = find_backend(settings)
    if not backend:
        raise TranslationError("The manga OCR backend was not found. Run Torii Kado Setup again and choose Repair.")
    try:
        changes = ensure_backend_compatibility(backend)
        if changes:
            messages.append("Applied backend compatibility repair: " + ", ".join(changes))
    except Exception as exc:
        raise TranslationError(f"The OCR backend compatibility repair failed: {exc}") from exc

    code = (
        "import sys; "
        f"sys.path.insert(0, {str(backend)!r}); "
        "import torch, cv2, PIL, manga_translator; "
        "from manga_translator.detection import get_detector; "
        "from manga_translator.config import Detector; "
        "get_detector(Detector.default); "
        "print('Torii backend ready')"
    )
    try:
        result = subprocess.run(
            [console_python_executable(), "-c", code],
            cwd=backend,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
            **hidden_subprocess_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise TranslationError(f"The OCR backend could not be started: {exc}") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "Unknown backend import error").strip()
        raise TranslationError(
            "The OCR backend is incomplete or damaged. Run Torii Kado Setup and choose Repair.\n\n"
            + detail[-3000:]
        )
    messages.append("OCR, detector, image and PyTorch modules loaded successfully.")

    if clean_only:
        return messages

    try:
        import httpx

        base_url = str(settings.get("ollama_url", "http://127.0.0.1:11434") or "http://127.0.0.1:11434").rstrip("/")
        response = httpx.get(base_url + "/api/tags", timeout=6)
        response.raise_for_status()
        names = [str(item.get("name", "")).strip() for item in response.json().get("models", []) if item.get("name")]
    except Exception as exc:
        raise TranslationError(
            "Ollama is not reachable. Start Ollama, then use Settings → Refresh models before translating. "
            f"Connection detail: {exc}"
        ) from exc
    requested = str(settings.get("ollama_model", "") or "").strip()
    normalise = lambda value: value.casefold().removesuffix(":latest")
    if requested and not any(normalise(name) == normalise(requested) for name in names):
        raise TranslationError(
            f"The configured Ollama model '{requested}' is not installed. Open Settings, pull or select the model, then retry."
        )
    messages.append(f"Ollama is reachable with {len(names)} installed model(s).")
    if requested:
        messages.append(f"Configured model is available: {requested}")
    return messages


class TranslationProcess:
    def __init__(self) -> None:
        self.process: subprocess.Popen[str] | None = None
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True
        if self.process and self.process.poll() is None:
            try:
                self.process.terminate()
                self.process.wait(timeout=4)
            except Exception:
                try:
                    self.process.kill()
                except Exception:
                    pass

    def run(
        self,
        *,
        input_dir: Path,
        output_dir: Path,
        work_dir: Path,
        settings: dict,
        target_lang: str,
        clean_only: bool,
        prompt: str,
        context: str,
        on_progress: ProgressCallback | None = None,
    ) -> list[Path]:
        backend = find_backend(settings)
        if not backend:
            raise TranslationError("The manga-image-translator backend was not found. Run Repair from the Start Menu.")
        try:
            ensure_backend_compatibility(backend)
        except Exception as exc:
            raise TranslationError(f"The OCR backend compatibility repair failed: {exc}") from exc
        raw_output = work_dir / "raw-output"
        for stale_name in ("regions.json", "inpainted.png"):
            try:
                (work_dir / stale_name).unlink(missing_ok=True)
            except OSError:
                pass
        if raw_output.exists():
            shutil.rmtree(raw_output, ignore_errors=True)
        raw_output.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        config_settings = dict(settings)
        config_settings["bubbles_only"] = bool(settings.get("bubbles_only", False))
        requested_hardware_mode = str(settings.get("hardware_mode", "auto") or "auto").casefold()
        hardware_mode = resolve_hardware_mode(settings)
        config_settings, quality_profile = apply_quality_profile(config_settings, hardware_mode)
        if hardware_mode == "low_vram":
            cap = max(768, min(2048, int(settings.get("low_vram_max_resolution", 1280))))
            config_settings["detection_size"] = min(int(config_settings.get("detection_size", 2048)), cap)
            config_settings["inpainting_size"] = min(int(config_settings.get("inpainting_size", 2048)), cap)
        continuity = context.strip()
        effective_prompt = prompt.strip()
        if continuity:
            effective_prompt += (
                "\n\nPREVIOUS-PAGE CONTINUITY REFERENCE. Use it only to preserve established facts, names, relationships, pronouns and character voice. "
                "Never copy a previous line unless the current source genuinely repeats it, and never mention these notes in the translation.\n"
                + continuity
            )
        config_path = build_backend_config(work_dir, config_settings, target_lang, clean_only, effective_prompt)
        env = os.environ.copy()
        env.update(
            {
                "CUSTOM_OPENAI_API_KEY": "ollama",
                "CUSTOM_OPENAI_API_BASE": f"{str(settings.get('ollama_url', 'http://127.0.0.1:11434')).rstrip('/')}/v1",
                "CUSTOM_OPENAI_MODEL": str(settings.get("ollama_model", "huihui_ai/qwen3-abliterated:8b-v2-q4_K_M")),
                "CUSTOM_OPENAI_MODEL_CONF": str(settings.get("translation_model_config", "qwen2")),
                "B93_REGION_METADATA_PATH": str(work_dir / "regions.json"),
                "B93_INPAINTED_PATH": str(work_dir / "inpainted.png"),
                "PYTHONUTF8": "1",
            }
        )
        env = prepend_pythonpath(env, PACKAGE_ROOT)
        if hardware_mode == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        elif hardware_mode == "low_vram":
            env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"
            env["CUDA_MODULE_LOADING"] = "LAZY"
        command = [
            console_python_executable(),
            "-m",
            "b93torii.hidden_backend_runner",
            "manga_translator",
            "local",
            "-v",
            "-i",
            str(input_dir),
            "-o",
            str(raw_output),
            "--overwrite",
            "--config-file",
            str(config_path),
        ]
        if hardware_mode == "cuda":
            command.append("--use-gpu")
        elif hardware_mode == "low_vram":
            command.append("--use-gpu-limited")
        font_path = discover_comic_font(str(settings.get("font_path", "")).strip())
        if font_path and Path(font_path).exists():
            command.extend(["--font-path", font_path])

        log_path = work_dir / "translation.log"
        hidden_process_options = hidden_subprocess_kwargs()
        progress = 4
        if on_progress:
            profile_label = {
                "cuda": "NVIDIA CUDA",
                "low_vram": "Low VRAM hybrid",
                "cpu": "CPU only",
            }.get(hardware_mode, hardware_mode)
            on_progress(progress, f"Starting {quality_label(quality_profile)} local pipeline ({profile_label})…")

        def run_attempt(actual_command: list[str], actual_env: dict[str, str], file_mode: str) -> int:
            nonlocal progress
            with log_path.open(file_mode, encoding="utf-8", errors="replace") as log:
                self.process = subprocess.Popen(
                    actual_command,
                    cwd=backend,
                    env=actual_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    **hidden_process_options,
                )
                assert self.process.stdout is not None
                for line in self.process.stdout:
                    log.write(line)
                    log.flush()
                    if self.cancelled:
                        self.cancel()
                        raise TranslationError("Translation was cancelled.")
                    progress = progress_from_log(line, progress)
                    if on_progress:
                        on_progress(progress, line.strip()[-240:] or "Processing…")
                return self.process.wait()

        exit_code = run_attempt(command, env, "w")
        if self.cancelled:
            raise TranslationError("Translation was cancelled.")

        if exit_code != 0 and hardware_mode == "low_vram" and bool(settings.get("low_vram_cpu_retry", True)):
            tail_text = log_path.read_text(encoding="utf-8", errors="replace")[-12000:].casefold()
            memory_failure = any(term in tail_text for term in (
                "cuda out of memory", "outofmemoryerror", "cublas_status_alloc_failed", "not enough memory",
            ))
            if memory_failure:
                if on_progress:
                    on_progress(max(progress, 12), "GPU memory was exhausted. Retrying this page on CPU/system RAM…")
                with log_path.open("a", encoding="utf-8", errors="replace") as log:
                    log.write("\n[Torii Kado] Low-VRAM GPU attempt exhausted VRAM; retrying with CPU/system RAM.\n")
                shutil.rmtree(raw_output, ignore_errors=True)
                raw_output.mkdir(parents=True, exist_ok=True)
                cpu_command = [item for item in command if item not in {"--use-gpu", "--use-gpu-limited"}]
                cpu_env = dict(env)
                cpu_env["CUDA_VISIBLE_DEVICES"] = ""
                exit_code = run_attempt(cpu_command, cpu_env, "a")
                hardware_mode = "cpu"

        if exit_code != 0:
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-35:])
            raise TranslationError(f"The translation backend exited with code {exit_code}.\n\n{tail}")
        expected_count = len(list(input_dir.glob("page-*.png")))
        outputs = promote_raw_outputs(raw_output, output_dir, expected_count=expected_count)
        if not outputs:
            fallback = sorted((backend / "result").glob("final.*")) if (backend / "result").exists() else []
            for index, source in enumerate(fallback, 1):
                destination = output_dir / f"page-{index:05d}.png"
                with Image.open(source) as image:
                    image.convert("RGBA").save(destination, "PNG")
                outputs.append(destination)
        if not outputs:
            raise TranslationError("The backend finished but did not produce translated pages. Open Diagnostics to view the log.")

        try:
            (work_dir / "translation-engine.json").write_text(
                json.dumps({
                    "engine": "torii-local",
                    "quality": quality_profile,
                    "hardware": hardware_mode,
                    "external_runtime": False,
                    "render_source": "raw-backend",
                    "automatic_post_render_rewrite": False,
                }, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

        # The backend render is the final automatic page. Quality checks remain
        # non-destructive; only an explicit user action in the correction editor
        # may alter this image.

        if on_progress:
            on_progress(96, f"Saved {len(outputs)} raw backend page(s). Finalising project…")
        return outputs
