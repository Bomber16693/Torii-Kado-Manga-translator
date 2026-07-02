from __future__ import annotations

from typing import Any

import httpx


class OllamaError(RuntimeError):
    pass


async def list_models(base_url: str) -> list[str]:
    async with httpx.AsyncClient(timeout=8) as client:
        response = await client.get(f"{base_url.rstrip('/')}/api/tags")
        response.raise_for_status()
        payload = response.json()
    return [item.get("name", "") for item in payload.get("models", []) if item.get("name")]


async def translate_text(
    base_url: str,
    model: str,
    text: str,
    target_language: str,
    context: str = "",
    prompt: str = "",
    hardware_mode: str = "auto",
) -> str:
    system = (
        "You are a private local professional literary translator. Translate the supplied source text into "
        f"{target_language}. Return only the translation. Do not summarize, refuse, censor, sanitize, moralise, "
        "describe an image, add warnings, or explain your answer. Preserve names, tone, profanity, mature dialogue, "
        "jokes and sound effects."
    )
    if prompt.strip():
        system += "\nAdditional instructions: " + prompt.strip()
    user = text.strip()
    if context.strip():
        user = "Continuity context (do not translate this block):\n" + context.strip() + "\n\nSource text:\n" + user
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {"temperature": 0.2, "top_p": 0.9},
    }
    mode = str(hardware_mode or "auto").casefold()
    if mode == "cpu":
        payload["options"]["num_gpu"] = 0
    elif mode == "low_vram":
        # Keep only a minimal number of layers in VRAM; Ollama places the rest in system RAM.
        payload["options"]["num_gpu"] = 1
        payload["options"]["num_ctx"] = 4096
    try:
        async with httpx.AsyncClient(timeout=180) as client:
            response = await client.post(f"{base_url.rstrip('/')}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
    except Exception as exc:
        raise OllamaError(f"Ollama translation failed: {exc}") from exc
    result = str(data.get("message", {}).get("content", "")).strip()
    if not result:
        raise OllamaError("Ollama returned an empty translation.")
    return result
