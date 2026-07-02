from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import httpx

from .translation_quality import (
    clean_model_text,
    model_list,
    quality_score,
    target_allows_cjk,
)

RequestFunction = Callable[[str, dict[str, Any], float], dict[str, Any]]
_WORD_RE = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I | re.S)


@dataclass(slots=True)
class PageGroup:
    id: str
    source: str
    draft: str
    max_words: int
    max_word_chars: int
    role: str = "dialogue"


@dataclass(slots=True)
class PageLocalisationOutcome:
    translations: dict[str, str] = field(default_factory=dict)
    model_by_group: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    request_count: int = 0
    elapsed_ms: int = 0


def _default_request(endpoint: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    response = httpx.post(endpoint, json=payload, timeout=timeout)
    response.raise_for_status()
    result = response.json()
    return result if isinstance(result, dict) else {}


def _read_content(payload: dict[str, Any]) -> str:
    message = payload.get("message", {})
    if isinstance(message, dict):
        return str(message.get("content", "") or "")
    return str(payload.get("response", "") or "")


def _parse_payload(content: str) -> dict[str, str]:
    value = _CODE_FENCE_RE.sub("", str(content or "").strip())
    try:
        payload = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    rows = payload.get("translations", payload.get("regions", payload.get("items", [])))
    result: dict[str, str] = {}
    if isinstance(rows, dict):
        for key, text in rows.items():
            if isinstance(text, str):
                result[str(key)] = text
        return result
    if not isinstance(rows, list):
        return result
    for row in rows:
        if not isinstance(row, dict):
            continue
        identifier = row.get("id", row.get("index", row.get("region")))
        text = row.get("translation", row.get("text", row.get("output")))
        if identifier is None or not isinstance(text, str):
            continue
        result[str(identifier)] = text
    return result


def _long_word_issue(text: str, maximum: int) -> str:
    if maximum <= 0:
        return ""
    offenders = [word for word in _WORD_RE.findall(text) if len(word.replace("'", "").replace("’", "").replace("-", "")) > maximum]
    if not offenders:
        return ""
    longest = max(offenders, key=len)
    return f"contains a word too wide for this narrow region ({longest})"


def _validate(group: PageGroup, text: str, target_language: str, target_code: str) -> tuple[str, list[str], int]:
    cleaned = clean_model_text(text, preserve_newlines=True)
    scored = quality_score(
        cleaned,
        group.source,
        group.max_words,
        allow_cjk=target_allows_cjk(target_language, target_code),
        target_language=target_language,
    )
    issues = list(scored.issues)
    word_issue = _long_word_issue(cleaned, group.max_word_chars)
    if word_issue:
        issues.append(word_issue)
    return cleaned, list(dict.fromkeys(issues)), scored.score


def _options(hardware_mode: str, *, temperature: float, context_size: int) -> dict[str, Any]:
    result: dict[str, Any] = {
        "temperature": max(0.0, min(0.45, float(temperature))),
        "top_p": 0.90,
        "repeat_penalty": 1.07,
        "num_ctx": max(2048, int(context_size)),
    }
    mode = str(hardware_mode or "auto").casefold()
    if mode == "cpu":
        result["num_gpu"] = 0
    elif mode == "low_vram":
        result["num_gpu"] = 1
        result["num_ctx"] = min(result["num_ctx"], 4096)
    return result


def _prompt(
    groups: Iterable[PageGroup],
    *,
    target_language: str,
    context: str,
    correction_notes: dict[str, list[str]] | None = None,
) -> tuple[str, str]:
    system = (
        f"You are the lead human manga localiser and copy editor writing publication-ready {target_language}. "
        "The input is one manga page already divided into physical lettering regions in reading order. Read every region together as one scene before writing any line. "
        "Translate intent, character voice and subtext rather than Japanese word order. Rebuild each sentence in natural target-language grammar, freely reordering clauses and adding or omitting pronouns and articles when the meaning requires it. "
        "Use natural contractions and concise spoken English when appropriate. Silently read each finished line aloud; if it sounds stiff, literal or machine-translated, rewrite it before returning JSON. "
        "Coordinate split narration and connected dialogue so adjacent regions flow naturally, but return separate lettering for every region ID. "
        "Preserve all plot facts, relationships, humour, profanity and emotion. Do not invent dialogue, speakers, warnings or story details. "
        "Treat machine drafts only as fallible references and correct OCR mistakes when the source and page context support the correction. "
        "Romanise personal names conservatively and consistently; never replace a Japanese name with an unrelated English reading. "
        "Obey each region's word and longest-word limits. Prefer a shorter natural synonym in narrow boxes and never split an ordinary English word across lines. "
        "Return strict JSON only in this exact shape: {\"translations\":[{\"id\":\"1\",\"translation\":\"...\"}]}. "
        "Return every supplied ID exactly once. Do not include notes, reasoning, source text, labels or markdown. /no_think"
    )
    rows: list[str] = []
    for group in groups:
        rows.append(
            "\n".join(
                [
                    f"REGION {group.id} | role={group.role} | max_words={group.max_words} | longest_word_chars={group.max_word_chars}",
                    f"SOURCE: {group.source.strip()}",
                    f"MACHINE DRAFT: {group.draft.strip() or '[none]'}",
                    (
                        "CORRECTION REQUIRED: " + "; ".join(correction_notes.get(group.id, []))
                        if correction_notes and correction_notes.get(group.id)
                        else ""
                    ),
                ]
            ).strip()
        )
    if context.strip():
        rows.append("STORY CONTINUITY REFERENCE — never copy this wording:\n" + context.strip())
    return system, "\n\n".join(rows)


def _request_batch(
    endpoint: str,
    model: str,
    groups: list[PageGroup],
    *,
    target_language: str,
    context: str,
    correction_notes: dict[str, list[str]] | None,
    hardware_mode: str,
    timeout: float,
    requester: RequestFunction,
    retry: bool,
) -> dict[str, str]:
    system, user = _prompt(
        groups,
        target_language=target_language,
        context=context,
        correction_notes=correction_notes,
    )
    payload = {
        "model": model,
        "stream": False,
        "think": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": _options(hardware_mode, temperature=0.16 if not retry else 0.22, context_size=8192),
        "keep_alive": "10m",
    }
    return _parse_payload(_read_content(requester(endpoint, payload, timeout)))


def localise_page_groups(
    groups: Iterable[PageGroup],
    *,
    base_url: str,
    primary_model: str,
    target_language: str = "English",
    target_code: str = "ENG",
    context: str = "",
    extra_models: str | list[str] | None = None,
    attempts: int = 2,
    consensus: bool = False,
    timeout: float = 150.0,
    hardware_mode: str = "auto",
    requester: RequestFunction | None = None,
) -> PageLocalisationOutcome:
    """Localise all physical text regions with one page-level model call.

    Version 2.1 previously called the LLM again for every speech bubble. That was
    slow and removed the surrounding scene context. This routine edits the whole
    page in one request, validates every returned region independently, and only
    retries the small set that genuinely failed.
    """

    values = [group for group in groups if group.source.strip()]
    outcome = PageLocalisationOutcome()
    if not values:
        return outcome
    started = time.perf_counter()
    requester = requester or _default_request
    endpoint = str(base_url or "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
    models = model_list(primary_model, extra_models, limit=2 if consensus else 3)
    if not models:
        models = [primary_model] if str(primary_model).strip() else []
    if not models:
        outcome.warnings.append("No local model was configured for the page editorial pass.")
        return outcome

    context = str(context or "").strip()
    if len(context) > 7200:
        context = context[-7200:]
    attempts = max(1, min(2, int(attempts)))

    remaining = {group.id: group for group in values}
    issues_by_id: dict[str, list[str]] = {}
    best: dict[str, tuple[str, int, str]] = {}

    # Primary model edits the whole page once. Fallback models are used only for
    # regions that failed validation, unless the user explicitly enabled consensus.
    for model_index, model in enumerate(models):
        if not remaining and not consensus:
            break
        request_groups = values if consensus else list(remaining.values())
        if not request_groups:
            break
        try:
            raw_map = _request_batch(
                endpoint,
                model,
                request_groups,
                target_language=target_language,
                context=context,
                correction_notes=issues_by_id if model_index > 0 else None,
                hardware_mode=hardware_mode,
                timeout=timeout,
                requester=requester,
                retry=model_index > 0,
            )
            outcome.request_count += 1
        except Exception as exc:
            outcome.warnings.append(f"Page localisation request failed for {model}: {exc}")
            continue
        for group in request_groups:
            raw = raw_map.get(group.id, "")
            cleaned, issues, score = _validate(group, raw, target_language, target_code)
            if cleaned and not issues:
                previous = best.get(group.id)
                if previous is None or score > previous[1] or (score == previous[1] and len(cleaned) < len(previous[0])):
                    best[group.id] = (cleaned, score, model)
                remaining.pop(group.id, None)
            else:
                issues_by_id[group.id] = issues or ["missing translation in page JSON response"]

    # One targeted correction call is enough for the rare regions that failed the
    # primary page response. It is still dramatically faster than N calls per box.
    if remaining and attempts > 1:
        retry_model = models[0]
        retry_groups = list(remaining.values())
        try:
            raw_map = _request_batch(
                endpoint,
                retry_model,
                retry_groups,
                target_language=target_language,
                context=context,
                correction_notes=issues_by_id,
                hardware_mode=hardware_mode,
                timeout=timeout,
                requester=requester,
                retry=True,
            )
            outcome.request_count += 1
        except Exception as exc:
            outcome.warnings.append(f"Targeted page localisation retry failed: {exc}")
            raw_map = {}
        for group in retry_groups:
            cleaned, issues, score = _validate(group, raw_map.get(group.id, ""), target_language, target_code)
            if cleaned and not issues:
                best[group.id] = (cleaned, score, retry_model)
                remaining.pop(group.id, None)
            else:
                issues_by_id[group.id] = issues or ["missing translation in retry response"]

    for group in values:
        selected = best.get(group.id)
        if selected is not None:
            outcome.translations[group.id] = selected[0]
            outcome.model_by_group[group.id] = selected[2]
            continue
        # Keep a safe backend draft rather than issuing more hidden model calls.
        cleaned, issues, _ = _validate(group, group.draft, target_language, target_code)
        if cleaned and not issues:
            outcome.translations[group.id] = cleaned
            outcome.model_by_group[group.id] = "backend draft"
            outcome.warnings.append(f"Region {group.id}: page rewrite failed validation; retained the safe backend draft.")
        else:
            detail = "; ".join(issues_by_id.get(group.id, issues or ["no safe translation"]))
            outcome.warnings.append(f"Region {group.id}: no safe page translation ({detail}).")

    outcome.elapsed_ms = int(round((time.perf_counter() - started) * 1000))
    return outcome
