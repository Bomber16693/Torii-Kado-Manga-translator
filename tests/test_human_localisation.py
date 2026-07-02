from __future__ import annotations

from typing import Any

from b93torii import layout_repair
from b93torii.localisation_engine import LocalisationOutcome


def main() -> None:
    calls: list[dict[str, Any]] = []
    original = layout_repair.localise_text

    def fake_localise(source: str, **kwargs: Any) -> LocalisationOutcome:
        calls.append({"source": source, **kwargs})
        return LocalisationOutcome(
            text="An eerie shrine has stood here since ancient times.",
            model=str(kwargs.get("primary_model", "")),
            score=98,
        )

    layout_repair.localise_text = fake_localise
    try:
        result = layout_repair._request_ollama_translation(
            "古来より伝わる怪しげな様相の祠があるという",
            url="http://127.0.0.1:11434",
            model="huihui_ai/qwen3-abliterated:8b-v2-q4_K_M",
            max_words=12,
            context="Page 5: The characters have entered an abandoned mountain shrine.",
            draft="It has been passed down since ancient times. There is said to be a shrine.",
            timeout=2.0,
        )
    finally:
        layout_repair.localise_text = original

    assert result == "An eerie shrine has stood here since ancient times.", result
    assert len(calls) == 1
    call = calls[0]
    assert call["base_url"] == "http://127.0.0.1:11434"
    assert call["primary_model"] == "huihui_ai/qwen3-abliterated:8b-v2-q4_K_M"
    assert call["max_words"] == 12
    assert "abandoned mountain shrine" in call["context"]
    assert "passed down" in call["draft"]

    # Manual FIX/localisation must never accept private OCR/context instructions
    # as visible lettering.
    leak_issues = layout_repair._translation_quality_issues(
        "Japanese OCR in Reading Order: fake text Story Continuity Reference: secret notes",
        "原文",
        12,
    )
    assert "contains leaked OCR/context prompt instructions" in leak_issues

    bad = layout_repair._translation_quality_issues(
        "However, indeed, there is said to be a shrine (literally hokora).",
        "怪しげな様相の祠があるという",
        12,
    )
    assert "sounds mechanically literal" in bad
    assert "contains a dictionary-style explanation" in bad
    print("human-localisation manual correction tests: PASS")


if __name__ == "__main__":
    main()
