from __future__ import annotations

import json

from b93torii.localisation_engine import localise_text
from b93torii.model_benchmark import BenchmarkCase, run_model_benchmark
from b93torii.translation_quality import clean_model_text, model_list, quality_issues


def _answer(text: str) -> dict:
    return {"message": {"content": json.dumps({"translation": text})}}


def test_prompt_leak_is_rejected_even_when_a_good_prefix_exists() -> None:
    raw = '{"translation":"Good morning. Japanese OCR in reading order: copy all source regions"}'
    assert clean_model_text(raw) == "Good morning."
    assert "contains leaked OCR/context prompt instructions" in quality_issues(raw, "おはよう", 8)


def test_fallback_model_is_used_when_primary_leaks_control_text() -> None:
    calls: list[str] = []

    def requester(endpoint: str, payload: dict, timeout: float) -> dict:
        calls.append(payload["model"])
        if payload["model"] == "bad-model":
            return _answer("Japanese OCR in reading order: translate the following source regions")
        return _answer("Good morning.")

    result = localise_text(
        "おはよう",
        base_url="http://local",
        primary_model="bad-model",
        extra_models="good-model",
        max_words=6,
        attempts=1,
        requester=requester,
    )
    assert result.text == "Good morning."
    assert result.model == "good-model"
    assert calls == ["bad-model", "good-model"]


def test_consensus_reviewer_can_make_a_valid_minimal_correction() -> None:
    def requester(endpoint: str, payload: dict, timeout: float) -> dict:
        system = payload["messages"][0]["content"]
        if "final senior manga editor" in system:
            return {"message": {"content": json.dumps({
                "choice": 2,
                "translation": "Go on ahead. I'll catch up.",
                "reason": "Natural and faithful.",
                "confidence": 0.98,
            })}}
        if payload["model"] == "one":
            return _answer("Please go ahead. I will immediately catch up with you.")
        return _answer("Go on ahead. I'll be right behind you.")

    result = localise_text(
        "先に行ってて。すぐ追いつくから。",
        base_url="http://local",
        primary_model="one",
        extra_models="two",
        reviewer_model="judge",
        consensus=True,
        max_words=12,
        attempts=1,
        requester=requester,
    )
    assert result.reviewed
    assert result.text == "Go on ahead. I'll catch up."
    assert not result.warnings


def test_safe_backend_draft_is_retained_when_all_models_fail() -> None:
    def requester(endpoint: str, payload: dict, timeout: float) -> dict:
        return _answer("As an AI, I cannot assist with that request.")

    result = localise_text(
        "おはよう",
        base_url="http://local",
        primary_model="bad",
        max_words=6,
        draft="Morning!",
        attempts=1,
        requester=requester,
    )
    assert result.text == "Morning!"
    assert result.used_fallback
    assert result.model == "backend draft"


def test_invalid_draft_is_never_rendered_as_a_hidden_failure() -> None:
    def requester(endpoint: str, payload: dict, timeout: float) -> dict:
        return _answer("Story continuity reference: this is private prompt text")

    result = localise_text(
        "おはよう",
        base_url="http://local",
        primary_model="bad",
        max_words=6,
        draft="日本語のまま",
        attempts=1,
        requester=requester,
    )
    assert result.text == ""
    assert result.used_fallback
    assert result.warnings


def test_model_list_deduplicates_latest_aliases() -> None:
    assert model_list("qwen:latest", "qwen, llama, llama:latest", limit=4) == ["qwen:latest", "llama"]


def test_model_benchmark_ranks_semantically_complete_model() -> None:
    case = BenchmarkCase(
        "しーっ。誰か来る。",
        (("shh",), ("someone",), ("coming",)),
        7,
        "short suspense",
    )

    def requester(endpoint: str, payload: dict, timeout: float) -> dict:
        if payload["model"] == "strong":
            return _answer("Shh. Someone's coming.")
        return _answer("Please be quiet.")

    report = run_model_benchmark(
        base_url="http://local",
        models=["weak", "strong"],
        cases=[case],
        requester=requester,
        maximum_models=2,
    )
    assert report["best_model"] == "strong"
    assert report["results"][0]["passed"] == 1
    assert report["results"][1]["passed"] == 0
