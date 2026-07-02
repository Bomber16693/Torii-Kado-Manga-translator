from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
PROMPT_LEAK_RE = re.compile(
    r"\b(?:japanese ocr in reading order|story continuity reference|rough machine draft(?: to improve)?|"
    r"full page context|quality correction|user[- ]supplied story notes|recent english continuity|"
    r"established names and terms|additional user guidance|continuity reference only|"
    r"source region\s*<\|?\d+\|?>|system prompt|assistant response|translation instructions|"
    r"return exactly\s+\d+\s+non[- ]empty numbered lines|do not translate this block|"
    r"publication[- ]quality manga english|private control text)\b",
    re.I,
)
META_RE = re.compile(
    r"\b(?:translation|translated|literally|romanized|romanised|transliteration|means|meaning|"
    r"the phrase|this sentence|dictionary definition|source text|target language)\b",
    re.I,
)
REFUSAL_RE = re.compile(
    r"\b(?:i(?:'m| am) sorry|i can(?:not|'t) assist|i can(?:not|'t) comply|as an ai|"
    r"content policy|safety policy|unable to translate|cannot provide)\b",
    re.I,
)
LITERAL_RE = re.compile(
    r"\b(?:there is said to be|it has been passed down|however,? indeed|for the simple reason of|"
    r"in order not to|as for|it is associated with|according to the private moon|"
    r"it would seem that|the fact that it is)\b",
    re.I,
)
ROLE_PREFIX_RE = re.compile(
    r"^\s*(?:translation|translated text|final translation|answer|output|assistant|english|"
    r"localised text|localized text)\s*[:\-—]\s*",
    re.I,
)
MARKER_RE = re.compile(r"<\s*\|?\s*\d+\s*\|?\s*>")
THINK_RE = re.compile(r"<think>.*?</think>", re.I | re.S)
CODE_FENCE_RE = re.compile(r"^```(?:json|text|markdown)?\s*|\s*```$", re.I | re.S)
REPEATED_WORD_RE = re.compile(r"\b([A-Za-z][A-Za-z'’\-]{1,})\s+\1\b", re.I)
REPEATED_PHRASE_RE = re.compile(r"\b(.{12,80}?)\s+\1\b", re.I | re.S)
SPACE_PUNCT_RE = re.compile(r"\s+[,.!?;:]")


@dataclass(slots=True)
class QualityResult:
    raw: str
    cleaned: str
    issues: list[str] = field(default_factory=list)
    score: int = 0
    word_count: int = 0
    max_words: int = 0

    @property
    def safe(self) -> bool:
        return not self.issues and bool(self.cleaned)


@dataclass(slots=True)
class Candidate:
    model: str
    text: str
    raw: str = ""
    issues: list[str] = field(default_factory=list)
    score: int = 0
    latency_ms: int = 0
    attempt: int = 1
    reviewer_note: str = ""

    @property
    def safe(self) -> bool:
        return bool(self.text.strip()) and not self.issues


def target_allows_cjk(target_language: str = "", target_code: str = "") -> bool:
    code = str(target_code or "").strip().upper()
    name = str(target_language or "").strip().casefold()
    return code in {"JPN", "KOR", "CHS", "CHT", "ZHO"} or name in {
        "japanese", "korean", "simplified chinese", "traditional chinese", "chinese"
    }


def _extract_json_text(value: str) -> str:
    stripped = CODE_FENCE_RE.sub("", value.strip())
    if not stripped.startswith("{"):
        return value
    try:
        payload = json.loads(stripped)
    except (json.JSONDecodeError, TypeError):
        return value
    if not isinstance(payload, dict):
        return value
    for key in ("translation", "corrected", "text", "output", "answer", "result"):
        candidate = payload.get(key)
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    return value


def clean_model_text(text: str, *, preserve_newlines: bool = False) -> str:
    """Remove model-control artefacts without trying to invent missing wording."""

    value = THINK_RE.sub("", text or "")
    value = _extract_json_text(value)
    value = CODE_FENCE_RE.sub("", value.strip())
    value = MARKER_RE.sub("", value)
    value = ROLE_PREFIX_RE.sub("", value)

    # Anything after a leaked private prompt heading is never manga lettering.
    leak = PROMPT_LEAK_RE.search(value)
    if leak:
        prefix = value[: leak.start()].strip(" \t\r\n:-—")
        value = prefix if len(re.sub(r"\W+", "", prefix, flags=re.UNICODE)) >= 2 else ""

    value = value.replace("\u0000", "")
    if preserve_newlines:
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in value.splitlines()]
        value = "\n".join(line for line in lines if line)
    else:
        value = re.sub(r"\s+", " ", value).strip()
    return value.strip('"“”')


def word_budget(source: str, physical_budget: int) -> int:
    source_units = len(re.sub(r"[\s\W_]+", "", source or "", flags=re.UNICODE))
    punctuation = len(re.findall(r"[。！？!?…「」『』（）()]", source or ""))
    semantic_budget = max(4, int(source_units * 0.82) + 5 + min(6, punctuation))
    return max(3, min(max(3, int(physical_budget)), semantic_budget + 8))


def _normalised_repeat_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.casefold())


def quality_issues(
    text: str,
    source: str,
    max_words: int,
    *,
    allow_cjk: bool = False,
    target_language: str = "English",
) -> list[str]:
    raw = text or ""
    value = clean_model_text(raw)
    issues: list[str] = []
    if PROMPT_LEAK_RE.search(raw):
        issues.append("contains leaked OCR/context prompt instructions")
    if REFUSAL_RE.search(raw):
        issues.append("contains a refusal or policy message")
    # Inspect the raw model response as well as the cleaned candidate. Prompt
    # leakage can be trimmed to an empty prefix, but any CJK left in the original
    # response is still unsafe for a non-CJK target and must remain auditable.
    if (CJK_RE.search(raw) or CJK_RE.search(value)) and not allow_cjk:
        issues.append("contains Japanese/CJK text")
    if not value:
        issues.append("empty translation")
        return issues
    if META_RE.search(value):
        issues.append("contains a dictionary-style explanation")
    if LITERAL_RE.search(value):
        issues.append("sounds mechanically literal")
    if REPEATED_WORD_RE.search(value):
        issues.append("contains a repeated word")
    if REPEATED_PHRASE_RE.search(value):
        issues.append("contains a repeated phrase")
    if SPACE_PUNCT_RE.search(value):
        issues.append("has incorrect spacing before punctuation")
    if value.count('"') % 2:
        issues.append("has an unmatched quotation mark")
    if value.count("(") != value.count(")"):
        issues.append("has unmatched parentheses")

    words = re.findall(r"[\w]+(?:['’\-][\w]+)?", value, flags=re.UNICODE)
    budget = word_budget(source, max_words)
    if len(words) > budget:
        issues.append(f"too long ({len(words)} words for a {budget}-word space)")

    source_compact = re.sub(r"\s+", "", source or "")
    translated_compact = re.sub(r"\s+", "", value)
    if source_compact and translated_compact and source_compact == translated_compact and not allow_cjk:
        issues.append("copies the source text instead of translating it")

    # A suspiciously long response compared with a tiny source is usually an
    # explanation or hallucinated scene description even when no trigger phrase
    # is present.
    source_units = max(1, len(re.sub(r"[\s\W_]+", "", source or "", flags=re.UNICODE)))
    if len(value) > max(120, source_units * 8 + 60):
        issues.append("is implausibly long for the source text")

    # Duplicate sentence openings are a common symptom of translating split OCR
    # fragments independently rather than as one coherent box.
    starters = re.findall(r"(?:^|[.!?]\s+)(it is|there is|it has|this is|however|and then)", value, re.I)
    if len(starters) >= 2:
        issues.append("repeats generic sentence openings")

    # Deduplicate while preserving order.
    unique: list[str] = []
    seen: set[str] = set()
    for issue in issues:
        key = issue.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(issue)
    return unique


def quality_score(
    text: str,
    source: str,
    max_words: int,
    *,
    allow_cjk: bool = False,
    target_language: str = "English",
) -> QualityResult:
    cleaned = clean_model_text(text)
    issues = quality_issues(
        text,
        source,
        max_words,
        allow_cjk=allow_cjk,
        target_language=target_language,
    )
    words = re.findall(r"[\w]+(?:['’\-][\w]+)?", cleaned, flags=re.UNICODE)
    budget = word_budget(source, max_words)
    score = 100
    weights = {
        "contains leaked OCR/context prompt instructions": 100,
        "contains a refusal or policy message": 100,
        "empty translation": 100,
        "contains Japanese/CJK text": 65,
        "copies the source text instead of translating it": 75,
        "contains a dictionary-style explanation": 45,
        "sounds mechanically literal": 22,
        "contains a repeated word": 18,
        "contains a repeated phrase": 35,
        "has incorrect spacing before punctuation": 8,
        "has an unmatched quotation mark": 8,
        "has unmatched parentheses": 8,
        "repeats generic sentence openings": 16,
        "is implausibly long for the source text": 55,
    }
    for issue in issues:
        if issue.startswith("too long"):
            score -= 24
        else:
            score -= weights.get(issue, 12)
    if cleaned and not issues:
        # Prefer concise wording that uses the available area without becoming a
        # terse fragment. This is only a tie-breaker, not semantic judgement.
        ratio = len(words) / max(1, budget)
        score += int(round(4 - abs(0.55 - ratio) * 5))
    score = max(0, min(100, score))
    return QualityResult(text or "", cleaned, issues, score, len(words), budget)


def select_best_candidate(candidates: Iterable[Candidate]) -> Candidate | None:
    values = [item for item in candidates if item.text.strip()]
    if not values:
        return None
    safe = [item for item in values if not item.issues]
    pool = safe or values
    return max(
        pool,
        key=lambda item: (
            item.score,
            -len(item.issues),
            -item.latency_ms,
            -len(item.text),
        ),
    )


def candidate_from_raw(
    *,
    model: str,
    raw: str,
    source: str,
    max_words: int,
    allow_cjk: bool,
    target_language: str,
    latency_ms: int = 0,
    attempt: int = 1,
) -> Candidate:
    result = quality_score(
        raw,
        source,
        max_words,
        allow_cjk=allow_cjk,
        target_language=target_language,
    )
    return Candidate(
        model=model,
        text=result.cleaned,
        raw=raw,
        issues=result.issues,
        score=result.score,
        latency_ms=max(0, int(latency_ms)),
        attempt=max(1, int(attempt)),
    )


def model_list(primary: str, extras: str | Iterable[str] | None, *, limit: int = 4) -> list[str]:
    values: list[str] = []
    if primary and primary.strip():
        values.append(primary.strip())
    if isinstance(extras, str):
        raw_values = re.split(r"[,;\n]+", extras)
    elif extras is None:
        raw_values = []
    else:
        raw_values = list(extras)
    for raw in raw_values:
        value = str(raw or "").strip()
        if value:
            values.append(value)
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = value.casefold().removesuffix(":latest")
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
        if len(result) >= max(1, int(limit)):
            break
    return result
