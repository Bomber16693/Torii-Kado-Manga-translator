from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx

from .translation_quality import (
    Candidate,
    candidate_from_raw,
    clean_model_text,
    model_list,
    quality_score,
    select_best_candidate,
    target_allows_cjk,
)


@dataclass(slots=True)
class LocalisationOutcome:
    text: str
    model: str = ""
    score: int = 0
    candidates: list[Candidate] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    reviewed: bool = False
    used_fallback: bool = False

    @property
    def safe(self) -> bool:
        return bool(self.text.strip()) and self.score >= 70 and not self.warnings


RequestFunction = Callable[[str, dict[str, Any], float], dict[str, Any]]


def _default_request(endpoint: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    response = httpx.post(endpoint, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    return data if isinstance(data, dict) else {}


def _hardware_options(hardware_mode: str, *, temperature: float, context_size: int) -> dict[str, Any]:
    options: dict[str, Any] = {
        "temperature": max(0.0, min(1.0, float(temperature))),
        "top_p": 0.90,
        "repeat_penalty": 1.08,
        "num_ctx": max(2048, int(context_size)),
    }
    mode = str(hardware_mode or "auto").casefold()
    if mode == "cpu":
        options["num_gpu"] = 0
    elif mode == "low_vram":
        options["num_gpu"] = 1
        options["num_ctx"] = min(options["num_ctx"], 4096)
    return options


def _candidate_prompt(
    *,
    source: str,
    draft: str,
    context: str,
    target_language: str,
    max_words: int,
    attempt: int,
) -> tuple[str, str]:
    system = (
        f"You are a senior manga localisation editor writing natural {target_language}. "
        "Translate meaning and character voice, not Japanese word order. Correct only obvious OCR corruption supported by context. "
        "Do not invent plot facts, speakers, names, relationships or unseen dialogue. Preserve emotion, humour, profanity and subtext. "
        f"The finished lettering must fit the original area and use no more than {max_words} words unless grammar absolutely requires one extra word. "
        "Return strict JSON only with one string field named translation. Do not include notes, labels, source text, reasoning or markdown. /no_think"
    )
    blocks = [f"<source>{source.strip()}</source>"]
    if draft.strip():
        blocks.append(f"<draft_reference>{draft.strip()}</draft_reference>")
    if context.strip():
        blocks.append(f"<continuity_reference>{context.strip()}</continuity_reference>")
    if attempt > 1:
        blocks.append(
            "<correction>Previous output failed a safety, language or length check. Produce a fresh concise translation only.</correction>"
        )
    user = "\n".join(blocks)
    return system, user


def _read_content(payload: dict[str, Any]) -> str:
    message = payload.get("message", {})
    if isinstance(message, dict):
        return str(message.get("content", "") or "")
    return str(payload.get("response", "") or "")


def _request_candidate(
    *,
    endpoint: str,
    model: str,
    source: str,
    draft: str,
    context: str,
    target_language: str,
    target_code: str,
    max_words: int,
    hardware_mode: str,
    timeout: float,
    attempt: int,
    requester: RequestFunction,
) -> Candidate:
    system, user = _candidate_prompt(
        source=source,
        draft=draft,
        context=context,
        target_language=target_language,
        max_words=max_words,
        attempt=attempt,
    )
    temperature = 0.12 if attempt == 1 else min(0.34, 0.18 + attempt * 0.05)
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "think": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": _hardware_options(hardware_mode, temperature=temperature, context_size=8192),
        "keep_alive": "10m",
    }
    started = time.perf_counter()
    result = requester(endpoint, payload, timeout)
    latency_ms = int(round((time.perf_counter() - started) * 1000))
    raw = _read_content(result)
    return candidate_from_raw(
        model=model,
        raw=raw,
        source=source,
        max_words=max_words,
        allow_cjk=target_allows_cjk(target_language, target_code),
        target_language=target_language,
        latency_ms=latency_ms,
        attempt=attempt,
    )


def _review_prompt(
    *,
    source: str,
    candidates: list[Candidate],
    context: str,
    target_language: str,
    max_words: int,
) -> tuple[str, str]:
    system = (
        f"You are the final senior manga editor for {target_language}. Compare candidate lettering with the Japanese source. "
        "Choose the candidate that best preserves meaning, speaker intent, tone and continuity while sounding naturally written by a human. "
        "Reject hallucinations, missing facts, prompt text, explanations, Japanese leftovers and wording that will not fit. "
        f"You may make a minimal correction. The final text must be at most {max_words} words. "
        "Return strict JSON only: {\"choice\":1,\"translation\":\"...\",\"reason\":\"brief\",\"confidence\":0.0}. /no_think"
    )
    rows = [f"SOURCE: {source.strip()}"]
    for index, candidate in enumerate(candidates, 1):
        rows.append(f"CANDIDATE {index}: {candidate.text}")
    if context.strip():
        rows.append("CONTEXT REFERENCE (never copy this text): " + context.strip())
    return system, "\n".join(rows)


def _parse_review(content: str) -> dict[str, Any]:
    value = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(content or "").strip(), flags=re.I | re.S)
    try:
        payload = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _review_candidates(
    *,
    endpoint: str,
    reviewer_model: str,
    source: str,
    candidates: list[Candidate],
    context: str,
    target_language: str,
    target_code: str,
    max_words: int,
    hardware_mode: str,
    timeout: float,
    requester: RequestFunction,
) -> tuple[Candidate | None, str]:
    if not candidates:
        return None, ""
    system, user = _review_prompt(
        source=source,
        candidates=candidates,
        context=context,
        target_language=target_language,
        max_words=max_words,
    )
    payload: dict[str, Any] = {
        "model": reviewer_model,
        "stream": False,
        "think": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": _hardware_options(hardware_mode, temperature=0.05, context_size=8192),
        "keep_alive": "10m",
    }
    result = requester(endpoint, payload, timeout)
    review = _parse_review(_read_content(result))
    try:
        choice = int(review.get("choice", 0))
    except (TypeError, ValueError):
        choice = 0
    reason = re.sub(r"\s+", " ", str(review.get("reason", "") or "")).strip()
    corrected = clean_model_text(str(review.get("translation", "") or ""))
    if corrected:
        scored = quality_score(
            corrected,
            source,
            max_words,
            allow_cjk=target_allows_cjk(target_language, target_code),
            target_language=target_language,
        )
        if not scored.issues:
            selected_model = reviewer_model
            if 1 <= choice <= len(candidates):
                selected_model = candidates[choice - 1].model + f" + review:{reviewer_model}"
            return Candidate(
                model=selected_model,
                text=scored.cleaned,
                raw=corrected,
                issues=[],
                score=max(scored.score, 96),
                reviewer_note=reason,
            ), reason
    if 1 <= choice <= len(candidates):
        selected = candidates[choice - 1]
        if selected.safe:
            selected.reviewer_note = reason
            selected.score = min(100, selected.score + 2)
            return selected, reason
    return None, reason


def localise_text(
    source: str,
    *,
    base_url: str,
    primary_model: str,
    max_words: int,
    target_language: str = "English",
    target_code: str = "ENG",
    context: str = "",
    draft: str = "",
    extra_models: str | list[str] | None = None,
    reviewer_model: str = "",
    consensus: bool = False,
    attempts: int = 3,
    model_limit: int = 3,
    context_limit: int = 3600,
    timeout: float = 150.0,
    hardware_mode: str = "auto",
    requester: RequestFunction | None = None,
) -> LocalisationOutcome:
    """Generate, validate and optionally review publication-ready box lettering.

    Static validation always runs. Additional models are tried only when the
    primary model fails or consensus is enabled, so normal use does not multiply
    inference time unnecessarily.
    """

    source = str(source or "").strip()
    draft = clean_model_text(str(draft or ""))
    context = str(context or "").strip()
    if len(context) > max(0, int(context_limit)):
        context = context[-max(0, int(context_limit)):]
    if not source:
        return LocalisationOutcome("", warnings=["empty source text"], used_fallback=True)

    requester = requester or _default_request
    endpoint = str(base_url or "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
    models = model_list(primary_model, extra_models, limit=max(1, int(model_limit)))
    if not models:
        fallback = quality_score(
            draft,
            source,
            max_words,
            allow_cjk=target_allows_cjk(target_language, target_code),
            target_language=target_language,
        )
        return LocalisationOutcome(
            fallback.cleaned if not fallback.issues else "",
            score=fallback.score,
            warnings=fallback.issues or ["no Ollama model configured"],
            used_fallback=True,
        )

    all_candidates: list[Candidate] = []
    attempts = max(1, min(5, int(attempts)))
    primary_failed = False
    for model_index, model in enumerate(models):
        # Extra models are fallbacks unless explicit consensus was requested.
        if model_index > 0 and not consensus and not primary_failed:
            break
        model_best: Candidate | None = None
        for attempt in range(1, attempts + 1):
            try:
                candidate = _request_candidate(
                    endpoint=endpoint,
                    model=model,
                    source=source,
                    draft=draft,
                    context=context,
                    target_language=target_language,
                    target_code=target_code,
                    max_words=max_words,
                    hardware_mode=hardware_mode,
                    timeout=timeout,
                    attempt=attempt,
                    requester=requester,
                )
            except Exception as exc:
                candidate = Candidate(
                    model=model,
                    text="",
                    raw="",
                    issues=[f"model request failed: {exc}"],
                    score=0,
                    attempt=attempt,
                )
            all_candidates.append(candidate)
            if model_best is None or candidate.score > model_best.score:
                model_best = candidate
            if candidate.safe and candidate.score >= 95:
                break
        primary_failed = model_best is None or not model_best.safe

    safe_candidates = [candidate for candidate in all_candidates if candidate.safe]
    selected = select_best_candidate(all_candidates)
    reviewed = False
    review_note = ""
    reviewer = str(reviewer_model or "").strip()
    should_review = bool(safe_candidates) and (consensus or len(safe_candidates) > 1 or (selected and selected.score < 96))
    if should_review:
        reviewer = reviewer or models[0]
        try:
            reviewed_candidate, review_note = _review_candidates(
                endpoint=endpoint,
                reviewer_model=reviewer,
                source=source,
                candidates=safe_candidates[:4],
                context=context,
                target_language=target_language,
                target_code=target_code,
                max_words=max_words,
                hardware_mode=hardware_mode,
                timeout=timeout,
                requester=requester,
            )
            if reviewed_candidate is not None:
                selected = reviewed_candidate
                reviewed = True
        except Exception as exc:
            review_note = f"review failed: {exc}"

    if selected and selected.safe:
        warnings: list[str] = []
        if review_note and review_note.startswith("review failed"):
            warnings.append(review_note)
        return LocalisationOutcome(
            text=selected.text,
            model=selected.model,
            score=selected.score,
            candidates=all_candidates,
            warnings=warnings,
            reviewed=reviewed,
        )

    # A valid backend draft is safer than a hallucinated model retry. An invalid
    # draft is deliberately not rendered; the page audit will mark the region for
    # review instead of hiding a failure inside apparently finished output.
    fallback = quality_score(
        draft,
        source,
        max_words,
        allow_cjk=target_allows_cjk(target_language, target_code),
        target_language=target_language,
    )
    if fallback.cleaned and not fallback.issues:
        return LocalisationOutcome(
            fallback.cleaned,
            model="backend draft",
            score=fallback.score,
            candidates=all_candidates,
            warnings=["all model rewrites failed validation; retained the safe backend draft"],
            used_fallback=True,
        )
    issue_text: list[str] = []
    for candidate in all_candidates:
        issue_text.extend(candidate.issues)
    issue_text.extend(fallback.issues)
    unique: list[str] = []
    seen: set[str] = set()
    for issue in issue_text:
        key = issue.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(issue)
    return LocalisationOutcome(
        "",
        candidates=all_candidates,
        warnings=unique or ["no safe translation candidate was produced"],
        used_fallback=True,
    )
